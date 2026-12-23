"""Local and remote MCP backends behind the same call_tool contract."""

from __future__ import annotations

from typing import Any

import httpx

from app.core.exceptions import ToolExecutionError

LOCAL_CATALOG: list[dict[str, str]] = [
    {
        "name": "mcp_library_hours",
        "description": (
            "查询图书馆开放时间与借阅细则。"
            "何时用：图书馆几点开门、周末开放吗、借阅期限。"
            "何时不用：校园巴士时刻用 mcp_shuttle_schedule；校园卡充值用 search_knowledge。"
            "优先：图书馆开放/借阅 → 本工具；校园巴士 → mcp_shuttle_schedule。"
            "无需必填参数，payload 可空。"
            "返回 weekday、weekend（如 08:00-22:00）与 loan_period（天）；以各校区实际公告为准。"
        ),
        "transport": "local",
    },
    {
        "name": "mcp_shuttle_schedule",
        "description": (
            "查询校园巴士时刻与途经站点。"
            "何时用：几点有车、末班车几点、东校区到西校区怎么坐。"
            "何时不用：宿舍报修用 get_repair_ticket；空教室用 check_classroom。"
            "优先：巴士时刻 → 本工具；空教室 → check_classroom。"
            "无需必填参数，payload 可空。"
            "返回首班车、末班车、发车间隔（分钟）与主要站点列表。"
        ),
        "transport": "local",
    },
]

_LOCAL_HANDLERS: dict[str, dict[str, Any]] = {
    "mcp_library_hours": {
        "weekday": "08:00-22:00",
        "weekend": "09:00-21:00",
        "loan_period_days": 30,
        "source": "mcp_local",
    },
    "mcp_shuttle_schedule": {
        "first": "07:00",
        "last": "22:30",
        "interval_minutes": 15,
        "source": "mcp_local",
    },
}


async def call_mcp_tool(
    *,
    name: str,
    arguments: dict[str, Any],
    transport: str,
    endpoint: str = "",
) -> dict[str, Any]:
    if transport == "local":
        if name not in _LOCAL_HANDLERS:
            raise ToolExecutionError(f"unknown local MCP tool: {name}")
        return {**_LOCAL_HANDLERS[name], "arguments": arguments}
    if not endpoint:
        raise ToolExecutionError(f"remote MCP tool {name} has no endpoint")
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(
                endpoint,
                json={"name": name, "arguments": arguments},
                headers={"content-type": "application/json"},
            )
    except httpx.HTTPError as exc:
        raise ToolExecutionError(f"remote MCP transport error: {name}") from exc
    if response.status_code >= 400:
        raise ToolExecutionError(f"remote MCP HTTP {response.status_code}")
    body = response.json()
    if not isinstance(body, dict):
        raise ToolExecutionError("remote MCP returned non-object JSON")
    return body
