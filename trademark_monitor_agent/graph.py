"""商标公告到法务签认和内部交付的 LangGraph 编排。

本地 Python 入口为 graph。首次运行及 Command 恢复均调用 ainvoke，
为同一案卷版本传入同一个 thread_id，并通过 context 注入 NodeServices。
需要跨进程恢复时，在 open_sqlite_graph 中打开同一个 SQLite 文件。
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from trademark_monitor_agent.nodes import (
    NodeServices,
    archive_case,
    calculate_deadline,
    confirm_triage,
    create_approval_card,
    deep_analysis,
    echo,
    generate_monitoring_report,
    generate_opposition_draft,
    human_approval,
    ingest_announcement,
    record_triage_disposition,
    route_after_approval,
    route_after_triage,
    triage_announcement,
)
from trademark_monitor_agent.state import CaseWorkflowInput, CaseWorkflowState, TrademarkAgentState


def route_after_deadline(state: CaseWorkflowState) -> Literal["create_approval_card", "__end__"]:
    """临期或期限待核时先建预警卡，分类和深查继续按自己的分支执行。"""
    deadline = state.get("time_deadline_info") or {}
    return "create_approval_card" if deadline.get("needs_attention") else END


def route_after_disposition(state: CaseWorkflowState) -> Literal["create_approval_card", "__end__"]:
    """普通忽略或监控到此结束。需审批的案件携当前材料直接送审。"""
    case = state["case_context"]
    if case.get("request_approval") or route_after_deadline(state) == "create_approval_card":
        return "create_approval_card"
    return END


def route_after_card(state: CaseWorkflowState) -> Literal["human_approval", "__end__"]:
    """深查完成或已登记忽略、监控后才发起签认。预警卡可先独立呈现。"""
    card = state["approval_card"]
    decision = state.get("human_decision") or {}
    signed = decision.get("signed_card", {})
    if (signed.get("case_id"), signed.get("version")) == (card["case_id"], card["version"]):
        if decision.get("action") == "approve" or decision.get("disposition") == "archive":
            return END
    if card.get("analysis_report") or state.get("triage_disposition"):
        return "human_approval"
    return END


builder = StateGraph(CaseWorkflowState, context_schema=NodeServices, input_schema=CaseWorkflowInput)
builder.add_node("ingest_announcement", ingest_announcement)
builder.add_node("triage_announcement", triage_announcement)
builder.add_node("confirm_triage", confirm_triage)
builder.add_node("record_triage_disposition", record_triage_disposition)
builder.add_node("calculate_deadline", calculate_deadline)
builder.add_node("deep_analysis", deep_analysis)
builder.add_node("create_approval_card", create_approval_card)
builder.add_node("human_approval", human_approval)
builder.add_node("generate_opposition_draft", generate_opposition_draft)
builder.add_node("generate_monitoring_report", generate_monitoring_report)
builder.add_node("archive_case", archive_case)

builder.add_edge(START, "ingest_announcement")
builder.add_edge("ingest_announcement", "triage_announcement")
builder.add_edge("ingest_announcement", "calculate_deadline")
builder.add_conditional_edges("triage_announcement", route_after_triage)
builder.add_conditional_edges("confirm_triage", route_after_triage, ["record_triage_disposition", "deep_analysis"])
builder.add_conditional_edges("calculate_deadline", route_after_deadline)
builder.add_conditional_edges("record_triage_disposition", route_after_disposition)
builder.add_edge("deep_analysis", "create_approval_card")
builder.add_conditional_edges("create_approval_card", route_after_card)
builder.add_conditional_edges("human_approval", route_after_approval, [
    "generate_opposition_draft", "generate_monitoring_report", "archive_case",
    "create_approval_card", "deep_analysis",
])
builder.add_edge("generate_opposition_draft", END)
builder.add_edge("generate_monitoring_report", END)
builder.add_edge("archive_case", END)

# 本地 Python 调用使用一个内存检查点。每个案件版本使用独立 thread_id。
graph = builder.compile(checkpointer=MemorySaver())


@asynccontextmanager
async def open_sqlite_graph(database_path: str | Path) -> AsyncIterator[CompiledStateGraph]:
    """使用业务专属的 SQLite 文件编译同一张图，退出时关闭数据库连接。"""
    path = Path(database_path).resolve()
    async with AsyncSqliteSaver.from_conn_string(str(path)) as checkpointer:
        async with checkpointer.conn.execute("PRAGMA table_info(checkpoints)") as columns:
            if any(column[1] == "run_id" for column in await columns.fetchall()):
                raise ValueError("该 SQLite 文件由 LangGraph API 管理，请另选业务检查点文件")
        yield builder.compile(checkpointer=checkpointer)


# 阶段 0 只用于检查图和契约的连通性。
echo_builder = StateGraph(TrademarkAgentState)
echo_builder.add_node("echo", echo)
echo_builder.add_edge(START, "echo")
echo_builder.add_edge("echo", END)
echo_graph = echo_builder.compile()
