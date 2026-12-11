# 🥗 Nutrition Helper: a multi-agent AI nutritionist

Ask about **calories**, get **healthy breakfast plans**, and see **what they cost in ₹**.
Set your **diet type and goal** with the ⚙️ button next to the message box.

### 🤖 The team of agents behind each answer
| Agent | Job |
|---|---|
| 🧭 **Breakfast Advisor** | Orchestrator: decides which specialist to use |
| 🍳 **Breakfast Planner** | Designs healthy, quick breakfasts *(agent used as a tool)* |
| 🔢 **Nutrition Assistant** | Calories via **RAG** over 2,225 foods in ChromaDB, with **Exa web search (MCP)** as a fallback *(agent used as a tool)* |
| 💰 **Price Checker** | Prices in INR *(reached by a handoff)* |
| 🛡️ **Guardrail** | Blocks questions that aren't about food |

Click a 🔧 step to see each tool call, and check the footer under every reply for time taken, tokens and the agents that were used.

📐 **[See the full architecture diagrams](/public/architecture.html)**: agent graph, a timed request and MLflow monitoring.
