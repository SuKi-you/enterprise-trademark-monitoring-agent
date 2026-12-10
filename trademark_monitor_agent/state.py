"""主图的共享状态和写入约束。节点可以只返回本次更新的字段。"""

from collections.abc import Sequence
from copy import deepcopy
from typing import Annotated, Literal

from langgraph.channels import LastValue
from pydantic import JsonValue
from typing_extensions import NotRequired, TypedDict

from .contracts import (
    AnalysisFields,
    AnalysisReport,
    TriageCategory,
    TriageFields,
    TriageResult,
)


class _ContractValue(LastValue):
    """每次写入都校验契约，并保留 LastValue 的单步单写语义。"""

    @property
    def UpdateType(self):
        # State 允许用 None 表示尚无结果；一个实际结果必须通过模型校验。
        return self.typ | None

    def update(self, values: Sequence) -> bool:
        if len(values) == 1 and values[0] is not None:
            values = [self.typ.model_validate(values[0]).root]
        return super().update(values)


class FeedbackEntry(TypedDict):
    """法务对某一版本报告的批注，供下一轮分析读取。"""

    report_version: str
    approval_round: int
    comment: str


class HumanDecision(TypedDict):
    """法务对案件的审批动作、业务去向和理由。"""

    action: Literal["approve", "edit", "reject"]
    disposition: NotRequired[str]
    reason: NotRequired[str]
    approval_round: NotRequired[int]
    signed_card: NotRequired[dict[str, JsonValue]]
    reviewer: NotRequired[str]
    edits: NotRequired[str]
    signed_at: NotRequired[str]
    deadline_review: NotRequired[str]


class CaseContext(TypedDict):
    case_id: str
    version: str
    monitoring_context: NotRequired[dict[str, JsonValue]]
    search_context: NotRequired[dict[str, JsonValue]]
    owner: NotRequired[str]
    review_on: NotRequired[str]
    request_approval: NotRequired[bool]


class CaseWorkflowInput(TypedDict):
    """启动传案卷配置和公告查询条件，其他字段由节点及审批恢复写入。"""

    case_context: CaseContext
    trademark_data: dict[str, JsonValue]


def merge_approval_card(current: dict, update: dict) -> dict:
    """同一案卷只保留一张工作卡。独立分支分别补入时限、报告，审批签认另存快照。"""
    if not update:
        return deepcopy(current)
    if not current or (current["case_id"], current["version"]) != (update["case_id"], update["version"]):
        return deepcopy(update)
    # 迟到的旧轮次不能覆盖退回补查后的卡片。
    if update["approval_round"] != current["approval_round"]:
        return deepcopy(max((current, update), key=lambda card: card["approval_round"]))
    merged = {**current, **update}
    if current.get("time_deadline_info", {}).get("status") == "verified" and not update.get(
        "time_deadline_info", {}
    ).get("legal_deadline"):
        merged["time_deadline_info"] = current["time_deadline_info"]
    return deepcopy(merged)


class TrademarkAgentState(TypedDict, total=False):
    """一份案卷的主图状态，各步骤尚未产生的结果可以省略。"""

    trademark_data: dict[str, JsonValue]
    # 原始分类和人工改判分别留存，便于复核分流依据。
    triage_result: Annotated[TriageFields | None, _ContractValue(TriageResult)]
    is_manual_confirmed: bool
    manual_override: TriageCategory | None
    # 深度分析只交回最终报告。法务反馈在退回补查时随案带入下一轮。
    analysis_report: Annotated[AnalysisFields | None, _ContractValue(AnalysisReport)]
    feedback_history: list[FeedbackEntry]
    human_decision: HumanDecision | None
    time_deadline_info: dict[str, JsonValue] | None


class CaseWorkflowState(TrademarkAgentState, total=False):
    """正式业务图沿用阶段 0 契约并补充案卷、工作卡及交付物。每个案件只有一份图 State。"""

    case_context: CaseContext
    triage_confirmation: dict[str, JsonValue]
    approval_card: Annotated[dict, merge_approval_card]
    triage_disposition: dict[str, JsonValue]
    delivery: dict[str, JsonValue]
