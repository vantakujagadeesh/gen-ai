"""
SROP Root Orchestrator — Google ADK agent.

Routes every user turn to KnowledgeAgent or AccountAgent via ADK's AgentTool.
This means the LLM decides which tool to call — you do not parse its output.

Intent → sub-agent:
  knowledge:  "how do I X", "what is X", docs questions
  account:    "show my builds", "my account status", usage questions
  smalltalk:  greetings, thanks — root agent handles inline (no tool call)

See docs/google-adk-guide.md for AgentTool pattern and event extraction.
"""
from google.adk.agents import LlmAgent
from google.adk.tools.agent_tool import AgentTool

from app.agents.account import account_agent
from app.agents.knowledge import knowledge_agent
from app.settings import settings


def get_root_instruction(state) -> str:
    """Get root instruction with user context injected."""
    return f"""
You are the Helix Support Concierge — a routing agent.
Call the correct specialist tool based on the user's intent.

Intent → tool:
- HOW to do something, WHAT something is, docs/feature questions → knowledge_agent
- Their account, builds, status, usage → account_agent
- Greetings or off-topic → respond directly, no tool call

Always call a tool when intent matches. Never answer knowledge or account questions yourself.

Current user context:
- user_id: {state.user_id}
- plan_tier: {state.plan_tier}
- last_agent: {state.last_agent}
- turn_count: {state.turn_count}
"""


knowledge_tool = AgentTool(agent=knowledge_agent)
account_tool = AgentTool(agent=account_agent)


def create_root_agent(state):
    """Create a root agent with the current state in the instruction."""
    return LlmAgent(
        name="srop_root",
        model=settings.adk_model,
        instruction=get_root_instruction(state),
        tools=[knowledge_tool, account_tool],
    )
