"""
SROP entrypoint — called by the message route.

This is the core of the assignment. It ties together:
  - Loading session state from DB
  - Running the ADK orchestrator with that state as context
  - Extracting routing decision and tool calls from ADK events
  - Recording the trace
  - Persisting updated session state to DB

The route calls: result = await pipeline.run(session_id, user_message, db)
It receives: PipelineResult(content, routed_to, trace_id)
"""
import asyncio
import time
import uuid
from dataclasses import dataclass

from google.adk.runners import InMemoryRunner
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.orchestrator import create_root_agent
from app.api.errors import SessionNotFoundError, UpstreamTimeoutError
from app.db.models import AgentTrace, Message, Session
from app.settings import settings
from app.srop.state import SessionState


@dataclass
class PipelineResult:
    content: str
    routed_to: str
    trace_id: str


async def run(session_id: str, user_message: str, db: AsyncSession) -> PipelineResult:
    trace_id = str(uuid.uuid4())
    start_time = time.time()

    result = await db.execute(select(Session).where(Session.session_id == session_id))
    db_session = result.scalar_one_or_none()
    if not db_session:
        raise SessionNotFoundError(f"Session {session_id} not found")

    state = SessionState.from_db_dict(db_session.state)

    root_agent = create_root_agent(state)
    runner = InMemoryRunner(agent=root_agent)

    final_text = ""
    routed_to = "smalltalk"
    tool_calls = []
    retrieved_chunk_ids = []

    try:
        response = await asyncio.wait_for(
            runner.run_async(
                user_id=state.user_id,
                session_id=session_id,
                new_message={"role": "user", "parts": [{"text": user_message}]},
            ),
            timeout=settings.llm_timeout_seconds,
        )

        async for event in response:
            if event.type == "tool_call":
                tool_calls.append({
                    "tool_name": event.tool_name,
                    "args": event.tool_args,
                    "result": None,
                })
            elif event.type == "tool_result":
                for tc in tool_calls:
                    if tc["tool_name"] == event.tool_name and tc["result"] is None:
                        tc["result"] = str(event.content) if event.content else None
                        break
            elif event.is_final_response():
                final_text = event.content.parts[0].text
                routed_to = event.author if event.author in ["knowledge", "account"] else "smalltalk"

    except TimeoutError:
        raise UpstreamTimeoutError(f"LLM did not respond within {settings.llm_timeout_seconds}s")

    state.turn_count += 1
    state.last_agent = routed_to

    db_session.state = state.to_db_dict()

    user_msg = Message(
        message_id=str(uuid.uuid4()),
        session_id=session_id,
        role="user",
        content=user_message,
        trace_id=trace_id,
    )
    db.add(user_msg)

    assistant_msg = Message(
        message_id=str(uuid.uuid4()),
        session_id=session_id,
        role="assistant",
        content=final_text,
        trace_id=trace_id,
    )
    db.add(assistant_msg)

    latency_ms = int((time.time() - start_time) * 1000)
    agent_trace = AgentTrace(
        trace_id=trace_id,
        session_id=session_id,
        routed_to=routed_to,
        tool_calls=tool_calls,
        retrieved_chunk_ids=retrieved_chunk_ids,
        latency_ms=latency_ms,
    )
    db.add(agent_trace)

    await db.commit()

    return PipelineResult(content=final_text, routed_to=routed_to, trace_id=trace_id)
