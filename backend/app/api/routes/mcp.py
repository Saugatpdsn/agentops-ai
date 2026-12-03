"""MCP server discovery and tool invocation endpoints."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Query

from app.api.deps import MCPServiceDep
from app.schemas import (
    MCPServerListResponse,
    MCPToolCallRequest,
    MCPToolCallResponse,
    MCPToolListResponse,
)
from app.schemas.mappers import (
    mcp_server_list_response,
    mcp_tool_call_response,
    mcp_tool_list_response,
)

router = APIRouter(tags=["mcp"], prefix="/mcp")


@router.get("/servers", response_model=MCPServerListResponse)
async def list_servers(
    service: MCPServiceDep,
    refresh: bool = Query(default=False, description="Bypass the tool-discovery cache"),
) -> MCPServerListResponse:
    listing = await service.list_tools(refresh=refresh)
    return mcp_server_list_response(listing.servers, enabled=service.enabled)


@router.get("/tools", response_model=MCPToolListResponse)
async def list_tools(
    service: MCPServiceDep,
    refresh: bool = Query(default=False, description="Bypass the tool-discovery cache"),
) -> MCPToolListResponse:
    listing, bindability = await asyncio.gather(
        service.list_tools(refresh=refresh),
        service.bindability(),
    )
    return mcp_tool_list_response(listing, bindability, enabled=service.enabled)


@router.post("/tools/call", response_model=MCPToolCallResponse)
async def call_tool(
    payload: MCPToolCallRequest,
    service: MCPServiceDep,
) -> MCPToolCallResponse:
    result = await service.call_tool(
        payload.tool,
        payload.arguments,
        server=payload.server,
    )
    return mcp_tool_call_response(result)
