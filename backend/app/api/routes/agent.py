"""LangGraph agent endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import AgentServiceDep
from app.llm.types import ConversationTurn
from app.schemas import AgentRunRequest, AgentRunResponse
from app.schemas.mappers import agent_run_response

router = APIRouter(tags=["agent"], prefix="/agent")


@router.post("/run", response_model=AgentRunResponse)
async def run(payload: AgentRunRequest, service: AgentServiceDep) -> AgentRunResponse:
    history = [
        ConversationTurn(role=turn.role, content=turn.content)
        for turn in payload.history
    ]
    result = await service.run(
        payload.question,
        system=payload.system,
        history=history,
        use_tools=payload.use_tools,
        max_steps=payload.max_steps,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
    )
    return agent_run_response(result)
