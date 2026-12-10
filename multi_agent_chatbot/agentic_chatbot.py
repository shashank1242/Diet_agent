"""
Chainlit UI for the multi-agent Nutrition Chatbot.

Run locally (from this folder):   chainlit run agentic_chatbot.py
Render start command:             cd multi_agent_chatbot && chainlit run agentic_chatbot.py --port 10000 --host 0.0.0.0

Features
  * Username/password login
  * Starter prompts and a welcome screen
  * Settings panel (⚙️): diet type and goal, applied to every answer
  * Token streaming, plus collapsible steps for every tool call and handoff
  * Per-reply monitoring footer: latency, tokens, agents and tools used
  * Per-user conversation memory (SQLiteSession)
  * Optional MLflow tracing (set MLFLOW_TRACKING_URI and pip install -r requirements-mlflow.txt)
"""

import asyncio
import json
import os
import time

import chainlit as cl
from chainlit.input_widget import Select
from openai.types.responses import ResponseTextDeltaEvent

from agents import InputGuardrailTripwireTriggered, Runner, SQLiteSession
from nutrition_agent import MODEL, build_nutrition_agent, create_exa_server, warm_up_rag

warm_up_rag()  # load ChromaDB + embedding model in the background at startup

# ---------------------------------------------------------------------------
# Optional monitoring with MLflow (brownie points!): traces every agent run, tool call and handoff.
# ---------------------------------------------------------------------------
if os.getenv("MLFLOW_TRACKING_URI"):
    try:
        import mlflow

        mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "nutrition-chatbot"))
        mlflow.openai.autolog()
        print("[info] MLflow tracing enabled ->", os.getenv("MLFLOW_TRACKING_URI"))
    except Exception as exc:  # never let monitoring break the app
        print(f"[warn] MLflow tracing disabled: {exc!r}")

GUARDRAIL_MESSAGE = (
    "🥗 I'm a nutrition assistant, so I can only help with **food, calories, meal plans and food prices**.\n\n"
    "Try: *\"Plan 3 high-protein veg breakfasts under 400 calories\"*"
)

DIET_OPTIONS = ["Any", "Vegetarian", "Vegan", "Eggetarian", "Non-vegetarian"]
GOAL_OPTIONS = ["Balanced", "High protein", "Weight loss", "Muscle gain", "Diabetic friendly", "Quick (under 10 min)"]


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------
@cl.password_auth_callback
def auth_callback(username: str, password: str):
    expected_user = os.getenv("CHAINLIT_USERNAME")
    expected_pass = os.getenv("CHAINLIT_PASSWORD")
    if not expected_user or not expected_pass:
        print("[warn] CHAINLIT_USERNAME / CHAINLIT_PASSWORD are not set; refusing all logins.")
        return None
    if (username, password) == (expected_user, expected_pass):
        return cl.User(identifier=username, metadata={"role": "student", "provider": "credentials"})
    return None


# ---------------------------------------------------------------------------
# Starter prompts shown on the empty chat screen
# ---------------------------------------------------------------------------
@cl.set_starters
async def set_starters(user=None, language=None):
    return [
        cl.Starter(
            label="🥚 High-protein veg breakfasts",
            message="Plan 3 quick high-protein vegetarian breakfasts with calories for each.",
        ),
        cl.Starter(
            label="🫓 Calories in aloo paratha",
            message="How many calories are in one aloo paratha? Break it down by ingredient.",
        ),
        cl.Starter(
            label="💰 Budget breakfast in ₹",
            message="Suggest 2 healthy breakfasts for a student and tell me what they cost in INR.",
        ),
        cl.Starter(
            label="🍌 Compare fruits",
            message="Compare the calories in banana, apple, mango and papaya per 100 g.",
        ),
    ]


# ---------------------------------------------------------------------------
# Chat lifecycle
# ---------------------------------------------------------------------------
@cl.on_chat_start
async def on_chat_start():
    # Short-term memory: a separate in-memory SQLite session per chat (no mixing between users).
    cl.user_session.set("session", SQLiteSession(cl.context.session.id))
    cl.user_session.set("profile", {"diet": "Any", "goal": "Balanced"})

    # Settings panel (⚙️ next to the input box).
    await cl.ChatSettings(
        [
            Select(id="diet", label="🥦 Diet type", values=DIET_OPTIONS, initial_index=0),
            Select(id="goal", label="🎯 Goal", values=GOAL_OPTIONS, initial_index=0),
        ]
    ).send()

    # Connect to the Exa MCP server for web search; keep going without it if it is unreachable.
    exa_server = create_exa_server()
    try:
        await asyncio.wait_for(exa_server.connect(), timeout=20)
    except Exception as exc:  # includes TimeoutError
        print(f"[warn] Could not connect to Exa MCP: {exc!r}")
        exa_server = None
    cl.user_session.set("exa_server", exa_server)
    cl.user_session.set("agent", build_nutrition_agent(exa_server))


@cl.on_settings_update
async def on_settings_update(settings: dict):
    profile = {"diet": settings.get("diet", "Any"), "goal": settings.get("goal", "Balanced")}
    cl.user_session.set("profile", profile)
    await cl.Message(
        content=f"✅ Got it! I'll tailor answers for **{profile['diet']}** · **{profile['goal']}**."
    ).send()


@cl.on_chat_end
async def on_chat_end():
    exa_server = cl.user_session.get("exa_server")
    if exa_server is not None:
        try:
            await exa_server.cleanup()
        except Exception:
            pass


def _with_profile(text: str, profile: dict) -> str:
    """Prefix the user's message with their dietary profile (skipped when nothing is set)."""
    parts = []
    if profile.get("diet", "Any") != "Any":
        parts.append(f"diet: {profile['diet']}")
    if profile.get("goal", "Balanced") != "Balanced":
        parts.append(f"goal: {profile['goal']}")
    return f"[My food profile -> {', '.join(parts)}]\n{text}" if parts else text


@cl.on_message
async def on_message(message: cl.Message):
    agent = cl.user_session.get("agent")
    session = cl.user_session.get("session")
    profile = cl.user_session.get("profile") or {}
    if agent is None or session is None:
        await cl.Message(content="⏳ Still starting up, please send your message again in a few seconds.").send()
        return

    reply = cl.Message(content="")
    steps: dict[str, cl.Step] = {}
    tools_used: list[str] = []
    agents_used: list[str] = [agent.name]
    started = time.perf_counter()
    result = None

    try:
        result = Runner.run_streamed(
            agent, _with_profile(message.content, profile), session=session, max_turns=25
        )

        async for event in result.stream_events():
            # Stream the answer token by token.
            if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
                await reply.stream_token(event.data.delta)

            # A handoff happened (e.g. Breakfast Advisor -> Price Checker).
            elif event.type == "agent_updated_stream_event":
                name = event.new_agent.name
                if name not in agents_used:
                    agents_used.append(name)
                    async with cl.Step(name=f"🤝 Handoff → {name}", type="run") as step:
                        step.output = f"**{name}** is taking over."

            # Tool calls: agents-as-tools, RAG lookup, Exa web search.
            elif event.type == "run_item_stream_event":
                item = event.item
                if item.type == "tool_call_item":
                    raw = item.raw_item
                    name = getattr(raw, "name", None) or getattr(raw, "type", "tool")
                    call_id = getattr(raw, "call_id", None) or getattr(raw, "id", None) or name
                    tools_used.append(name)
                    step = cl.Step(name=f"🔧 {name}", type="tool", language="json")
                    args = getattr(raw, "arguments", "") or ""
                    try:
                        step.input = json.dumps(json.loads(args), indent=2, ensure_ascii=False)
                    except (TypeError, ValueError):
                        step.input = str(args)
                    await step.send()
                    steps[call_id] = step
                elif item.type == "tool_call_output_item":
                    raw = item.raw_item
                    call_id = raw.get("call_id") if isinstance(raw, dict) else getattr(raw, "call_id", None)
                    step = steps.pop(call_id, None)
                    if step is not None:
                        step.language = "markdown"
                        step.output = str(item.output)[:4000]
                        await step.update()

        if not reply.content:
            reply.content = str(result.final_output or "")

    except InputGuardrailTripwireTriggered:
        reply.content = GUARDRAIL_MESSAGE
        agents_used.append("🛡️ guardrail blocked")
    except Exception as exc:
        warning = f"⚠️ Sorry, something went wrong: `{type(exc).__name__}`. Please try again."
        reply.content = f"{reply.content}\n\n{warning}" if reply.content else warning
        print(f"[error] {exc!r}")
    finally:
        for step in steps.values():  # close any tool step that never got an output
            step.output = step.output or "(no output)"
            await step.update()

    # Monitoring footer: latency, tokens, agents and tools used.
    elapsed = time.perf_counter() - started
    footer = [f"⏱️ {elapsed:.1f}s", f"🧠 {MODEL}"]
    if result is not None:
        try:
            usage = result.context_wrapper.usage
            if usage.total_tokens:
                footer.append(f"🔢 {usage.total_tokens:,} tokens (orchestrator)")
        except Exception:
            pass
    footer.append("🤖 " + " → ".join(agents_used))
    if tools_used:
        footer.append("🔧 " + ", ".join(dict.fromkeys(tools_used)))
    reply.content += "\n\n---\n*" + " · ".join(footer) + "*"

    await reply.send()
