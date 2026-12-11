# 🥗 Nutrition Helper: Multi-Agent AI Chatbot

A multi-agent nutrition assistant built with the **OpenAI Agents SDK** and **Chainlit**, with **RAG** (ChromaDB), **MCP** (Exa web search), **guardrails**, **memory** and **authentication**, deployed on **Render**.
It's based on the course repo [`harshit1177/Ai-Agent-course`](https://github.com/harshit1177/Ai-Agent-course) (`multi_agent_chatbot/`).

## Architecture

Full diagrams (agent graph, a timed request, MLflow monitoring): [`docs/architecture.html`](docs/architecture.html), also served by the app at `/public/architecture.html` and linked from its header.

```
User ─▶ 🛡️ food_topic_guardrail ─▶ 🧭 Breakfast Advisor (orchestrator / entry agent)
                                    ├─ 🔧 breakfast-planner   = 🍳 Breakfast Planner Assistant   (agent as tool)
                                    ├─ 🔧 calorie-calculator  = 🔢 Nutrition Assistant           (agent as tool)
                                    │        ├─ calorie_lookup_tool → RAG: ChromaDB "nutrition_db", 2,225 foods
                                    │        └─ web_search_exa      → MCP: Exa search (https://mcp.exa.ai)
                                    └─ 🤝 handoff ─▶ 💰 Breakfast Price Checker Assistant (INR, uses Exa)
Memory: SQLiteSession per chat · UI: Chainlit (login, starters, settings, steps, streaming)
```

| Concept (viva) | Where in the code |
|---|---|
| Agent = instructions + model + tools | `Agent(...)` in `multi_agent_chatbot/nutrition_agent.py` |
| Tool calling | `@function_tool calorie_lookup_tool` |
| **RAG** | `data/calories.csv` → `rag_setup/create_chroma_db.py` → `chroma/` (ChromaDB, OpenAI text-embedding-3-small embeddings) → semantic search in `calorie_lookup_tool` |
| MCP | `MCPServerStreamableHttp` → Exa (`create_exa_server`), limited to search/fetch tools |
| Multi-agent: agents as tools | `.as_tool("calorie-calculator")`, `.as_tool("breakfast-planner")` |
| Multi-agent: handoff | `handoffs=[breakfast_price_checker_agent]` |
| Guardrails | `@input_guardrail food_topic_guardrail` (classifier agent with a Pydantic `output_type`) |
| Short-term memory | `SQLiteSession(<chat id>)` passed to `Runner.run_streamed` |
| Streaming | `Runner.run_streamed` + `ResponseTextDeltaEvent` → `msg.stream_token` |
| Authentication | `@cl.password_auth_callback` + `CHAINLIT_AUTH_SECRET` |
| Monitoring (MLOps) | per-reply footer (latency, tokens, agents, tools) + optional **MLflow tracing** |

### Extra features beyond the class version
- **Neo-brutalist UI:** thick black borders, hard offset shadows, square corners, loud flat colours and Archivo Black / Space Grotesk / Space Mono type, plus a custom login poster, logo and favicon (`multi_agent_chatbot/public/`: `theme.json` + `brutalist.css`)
- **Starter buttons**, a custom welcome screen, the class logo and a light theme
- **⚙️ Food profile:** diet type (Veg / Vegan / Eggetarian / Non-veg) and goal (high protein, weight loss…) applied to every answer
- **Visible reasoning:** every tool call, RAG lookup, web search and handoff appears as a collapsible step
- **Monitoring footer** under each reply: ⏱️ latency · 🧠 model · 🔢 tokens · 🤖 agents · 🔧 tools
- **MLflow tracing** of every agent run, tool call and handoff (local, optional)

### Fixes compared with the class code
- The chatbot runs the **full guarded Breakfast Advisor**. The class file exported only the calorie agent (`nutrition_agent = calorie_agent_with_search_guarded`), so planner, price checker and handoff were never used.
- **Per-user memory:** the class used one shared `SQLiteSession("conversation_history")`, so every user on the deployed site shared one chat history.
- The **Exa key is actually sent** (`?exaApiKey=<key>`; the class URL left out the parameter name).
- RAG lookups run off the event loop and the embedding model is pre-warmed, so one slow first query doesn't freeze the server for everyone.
- Off-topic questions get a friendly message instead of a crash, and the Exa connect has a 20 s timeout.

## Run locally

```bash
python -m venv .venv && .venv\Scripts\activate          # Python 3.13
pip install -r requirements.txt
copy .env.example .env                                    # fill in OPENAI_API_KEY, EXA_API_KEY, username/password
cd multi_agent_chatbot
chainlit create-secret                                    # paste it into CHAINLIT_AUTH_SECRET in .env
chainlit run agentic_chatbot.py                           # http://localhost:8000
```
To rebuild the vector store: `python rag_setup/create_chroma_db.py` (from the repo root).

**MLflow demo (optional, local):**
```bash
pip install -r requirements-mlflow.txt
# terminal 1 (start this first: the app connects to it once, at startup)
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db
# add MLFLOW_TRACKING_URI=http://127.0.0.1:5000 to .env, then in terminal 2:
cd multi_agent_chatbot && chainlit run agentic_chatbot.py --port 8000
# chat at http://localhost:8000, then open http://127.0.0.1:5000 → nutrition-chatbot → Traces
```
`mlflow.openai.autolog()` records each message as one trace, with a nested span for every agent, tool call, handoff, guardrail and LLM call (latency and tokens included).

## Deploy on Render (free tier)

1. Push this repo to GitHub as a **public** repo (`.env` is git-ignored and never uploaded).
2. Go to <https://dashboard.render.com/web/new> → **Public Git Repository** → paste the repo URL → **Connect**.
3. Fill in the settings:
   - **Name:** `ai-agent-course-<yourname>` · **Language:** Python 3 · **Branch:** main · **Root directory:** leave empty
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `cd multi_agent_chatbot && chainlit run agentic_chatbot.py --port 10000 --host 0.0.0.0`
   - **Instance type:** Free
4. **Environment variables:** use *Add from .env* to paste your `.env`, then add `PYTHON_VERSION` = `3.13.5`.
   The variables are `OPENAI_API_KEY`, `DEFAULT_MODEL` (gpt-5-nano), `EXA_API_KEY`, `CHAINLIT_AUTH_SECRET`, `CHAINLIT_USERNAME`, `CHAINLIT_PASSWORD` and `PYTHON_VERSION`.
5. **Deploy Web Service** → wait for "Your service is live" → open the `.onrender.com` URL and log in.

The free tier sleeps after about 15 minutes idle, and the first visit after that takes 30–60 seconds. `render.yaml` is included if you prefer **New → Blueprint**.

## Try these
- *Plan 3 quick high-protein vegetarian breakfasts with calories for each* (planner + calorie agent)
- *How many calories are in one aloo paratha?* (no exact RAG match, so Exa finds the recipe, then RAG gives the per-ingredient calories)
- *How much would those cost in INR?* (handoff to the price checker, with memory remembering "those")
- *Write me a Python program* (🛡️ blocked by the guardrail)

Data: [Calories in Food Items per 100 grams](https://www.kaggle.com/datasets/kkhandekar/calories-in-food-items-per-100-grams) (CC0).
