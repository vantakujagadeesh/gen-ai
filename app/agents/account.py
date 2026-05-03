"""
Account Agent — handles user account and build queries.
"""
from google.adk.agents import LlmAgent

from app.agents.tools.account_tools import get_account_status, get_recent_builds
from app.settings import settings

ACCOUNT_INSTRUCTION = """
You are a Helix account agent.
Answer questions about the user's account, builds, and usage using the available tools.
Always use the user_id from the context when calling tools.
"""


account_agent = LlmAgent(
    name="account",
    model=settings.adk_model,
    instruction=ACCOUNT_INSTRUCTION,
    tools=[get_recent_builds, get_account_status],
)
