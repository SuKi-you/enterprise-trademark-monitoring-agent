"""单案工作流节点。State 保存业务数据，Runtime 提供本次运行的依赖。

包含异步节点的图通过 ainvoke() 或 astream() 运行。人工恢复使用同一
thread_id，并通过异步入口传入 Command(resume=...)。
"""

import json
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date, datetime
from hashlib import sha256
from typing import Literal, get_args
from zoneinfo import ZoneInfo

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.runtime import Runtime
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from .contracts import AnalysisReport, TriageAssessment, TriageCategory, TriageFields, TriageResult
from .deadline import DeadlinePolicy, compute_deadline
from .mock_db import DAILY_ANNOUNCEMENTS
from .pi_runtime import PiAnalysisError, analyze_with_pi
from .prompts import build_deep_analysis_prompt, build_triage_prompt
from .state import CaseWorkflowState, TrademarkAgentState
from .tools import create_local_tools


def _beijing_now() -> datetime:
    return datetime.now(ZoneInfo("Asia/Shanghai"))


@dataclass(kw_only=True)
class NodeServices:
    """运行依赖。实例中不保存案卷数据、上轮会话或人工意见。"""

    announcements: Sequence[dict[str, JsonValue]] = field(default_factory=lambda: DAILY_ANNOUNCEMENTS)
    triage_model: BaseChatModel | None = None
    triage_output_method: Literal["function_calling"] | None = None
    confidence_threshold: float | None = None
    confidence_thresholds: Mapping[TriageCategory, float] | None = None
    pi_provider: str | None = None
    pi_model: str | None = None
    pi_max_iterations: int = 8
    faux_turns: Sequence[dict] | None = None
    analysis_tools: Mapping[str, BaseTool] | None = None
    deadline_policy: DeadlinePolicy | None = None
    now: Callable[[], datetime] = _beijing_now
    reviewer: str = ""  # 上游验证的当前操作者身份，不能由 resume 数据自报。

    def __post_init__(self) -> None:
        if self.confidence_threshold is not None and not 0 <= self.confidence_threshold <= 1:
            raise ValueError("分类置信度门槛须在 0 至 1 之间")
        if self.confidence_thresholds is not None:
            for category, threshold in self.confidence_thresholds.items():
                if category not in get_args(TriageCategory):
                    raise ValueError(f"未知的初筛分类门槛 {category!r}")
                if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
                    raise ValueError(f"{category} 的置信度门槛须在 0 至 1 之间")


def echo(state: TrademarkAgentState) -> dict:
    """返回固定的分类结果，供阶段 0 检验主图连通性。"""
    return {"triage_result": {"category": "ignore", "confidence": 1.0}}


def ingest_announcement(state: CaseWorkflowState, runtime: Runtime[NodeServices]) -> CaseWorkflowState:
    """从本轮已入库批次定位一条公告，以来源记录覆盖输入中的检索线索。"""
    selector = state.get("trademark_data", {})
    keys = [key for key in ("application_number", "issue", "name") if selector.get(key)]
    if not {"name", "application_number"}.intersection(keys):
        raise ValueError("单案入库需要商标名或申请号")
    matches = [row for row in runtime.context.announcements if all(row.get(k) == selector[k] for k in keys)]
    if len(matches) != 1:
        raise ValueError("公告未能唯一定位，请核对来源、申请号和期号")
    row = matches[0]
    if not row.get("application_number") or not row.get("name"):
        raise ValueError("公告缺少申请号或商标名，请补采")
    return {"trademark_data": deepcopy(row), "feedback_history": list(state.get("feedback_history", []))}


def _brand_hits(state: CaseWorkflowState) -> list[dict]:
    """监测配置使用 brands 列表，每项可提供 name、aliases 和 classes。"""
    mark = state.get("trademark_data", {}).get("name")
    if not isinstance(mark, str):
        return []
    hits = []
    for brand in state.get("case_context", {}).get("monitoring_context", {}).get("brands", []):
        names = [brand["name"], *brand.get("aliases", [])]
        if any(name and name.casefold() in mark.casefold() for name in names):
            hits.append(brand)
    return hits


def derive_triage_result(assessment: TriageAssessment) -> TriageFields:
    """按标识近似程度、商品服务关系和材料歧义确定分流结果。"""
    ambiguous = assessment.has_ambiguity_or_conflict
    if assessment.mark_similarity == "full_pinyin_or_homophone":
        return {"category": "deep_analysis", "confidence": 0.70 if ambiguous else 0.95}
    if assessment.mark_similarity in ("single_char_coincidence", "unrelated"):
        return {"category": "ignore", "confidence": 0.65 if ambiguous else 0.95}

    if assessment.goods_relation in ("same_or_similar", "cross_class_related"):
        return {"category": "deep_analysis", "confidence": 0.70 if ambiguous else 0.92}
    if assessment.goods_relation == "cross_class_unrelated":
        return {"category": "monitor", "confidence": 0.65 if ambiguous else 0.90}
    return {"category": "deep_analysis", "confidence": 0.60}


async def triage_announcement(state: CaseWorkflowState, runtime: Runtime[NodeServices]) -> CaseWorkflowState:
    """品牌及类别同时命中时直接深查，其余按模型比对结果映射分类。"""
    ctx = runtime.context
    hits = _brand_hits(state)
    nice_class = state.get("trademark_data", {}).get("nice_class")
    if any(nice_class in brand.get("classes", []) for brand in hits):
        result = TriageResult.model_validate({"category": "deep_analysis", "confidence": 1.0})
        return {"triage_result": result.root}
    if ctx.triage_model is None:
        return {"triage_result": None}
    monitoring = state["case_context"].get("monitoring_context", {})
    prompt = build_triage_prompt(state, monitoring_context={**monitoring, "rule_hits": hits})
    messages = [SystemMessage(content=prompt.system), HumanMessage(content=prompt.user)]
    try:
        output_options = {"method": ctx.triage_output_method} if ctx.triage_output_method else {}
        structured_model = ctx.triage_model.with_structured_output(TriageAssessment, **output_options)
        # 缺少工具调用时解析器可能返回 None；将校验纳入重试，才能重新请求模型。
        classifier = (structured_model | TriageAssessment.model_validate).with_retry(
            retry_if_exception_type=(TimeoutError, ConnectionError, ValidationError, OutputParserException),
            stop_after_attempt=3,  # 首次请求加最多两次重试
            wait_exponential_jitter=False,
        )
        assessment = await classifier.ainvoke(messages)
        result = TriageResult.model_validate(derive_triage_result(assessment))
    except (ValidationError, OutputParserException, TimeoutError, ConnectionError) as error:
        # 工具解析异常可能携带整段模型输出，仅记录首行诊断。
        detail = str(error).partition("\n")[0][:160]
        print(f"初筛结构化解析失败: {type(error).__name__}: {detail}", flush=True)
        return {"triage_result": None}
    return {"triage_result": result.root}


def _triage_threshold(ctx: NodeServices, category: TriageCategory) -> float | None:
    """分类门槛缺项时交人工确认。旧配置只在未提供分类门槛时使用。"""
    if ctx.confidence_thresholds is not None:
        return ctx.confidence_thresholds.get(category)
    return ctx.confidence_threshold


def route_after_triage(
    state: CaseWorkflowState, runtime: Runtime[NodeServices],
) -> Literal["confirm_triage", "record_triage_disposition", "deep_analysis"]:
    """分类和人工快审复用此条件边。人工改判优先于原始分类。"""
    category = state.get("manual_override")
    if category is None:
        result = state.get("triage_result")
        if not result:
            return "confirm_triage"
        category = result["category"]
        threshold = _triage_threshold(runtime.context, category)
        if threshold is None or result["confidence"] < threshold:
            return "confirm_triage"
        if category == "ignore" and _brand_hits(state):
            return "confirm_triage"
    return "deep_analysis" if category == "deep_analysis" else "record_triage_disposition"


class _TriageChoice(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    case_id: str
    version: str
    category: TriageCategory
    reason: str = ""


def confirm_triage(state: CaseWorkflowState, runtime: Runtime[NodeServices]) -> CaseWorkflowState:
    """暂停并保存法务选定的分类；恢复后的条件边使用 route_after_triage。"""
    case = state["case_context"]
    payload = {"case_id": case["case_id"], "version": case["version"], "type": "confirm_triage",
               "announcement": state.get("trademark_data"), "triage_result": state.get("triage_result"),
               "choices": ["ignore", "monitor", "deep_analysis"]}
    choice = _TriageChoice.model_validate(interrupt(payload))
    services = runtime.context
    if (choice.case_id, choice.version) != (case["case_id"], case["version"]):
        raise ValueError("分类确认与当前案件或版本不符")
    reviewer = services.reviewer.strip()
    if not reviewer:
        raise ValueError("缺少经验证的分类确认人身份")
    return {
        "is_manual_confirmed": True,
        "manual_override": choice.category,
        "triage_confirmation": {
            "reviewer": reviewer,
            "reason": choice.reason,
            "confirmed_at": services.now().astimezone(ZoneInfo("Asia/Shanghai")).isoformat(),
        },
    }


def calculate_deadline(state: TrademarkAgentState, runtime: Runtime[NodeServices]) -> TrademarkAgentState:
    ctx = runtime.context
    info = compute_deadline(state.get("trademark_data", {}), now=ctx.now(), policy=ctx.deadline_policy)
    return {"time_deadline_info": info}


async def _local_announcement_source(
    announcement: dict[str, JsonValue], search_tool: BaseTool,
) -> tuple[str, str] | None:
    """预取当前已入库公告，核对完整记录后使用工具返回的引用坐标。"""
    number = str(announcement.get("application_number") or "").strip()
    if not 1 <= len(number) <= 256:
        return None
    rows = await search_tool.ainvoke({"application_number": number})
    citation_fields = {"source_id", "locator"}
    target = {key: value for key, value in announcement.items() if key not in citation_fields}
    matches = [
        row for row in rows
        if {key: value for key, value in row.items() if key not in citation_fields} == target
    ]
    if len(matches) != 1:
        return None
    return matches[0]["source_id"], matches[0]["locator"]


async def deep_analysis(state: CaseWorkflowState, runtime: Runtime[NodeServices]) -> CaseWorkflowState:
    """调用隔离的 Pi 分析函数。主图只接收通过 AnalysisReport 校验的最终报告。"""
    ctx = runtime.context
    case = state["case_context"]
    if ctx.pi_provider and ctx.pi_model:
        try:
            search_context = {
                **case.get("search_context", {}), "case_id": case["case_id"], "version": case["version"],
            }
            search_context.pop("target_announcement_source", None)
            tools = ctx.analysis_tools
            initial_sources = ()
            if tools is None:
                tools = create_local_tools(ctx.announcements)
                source = await _local_announcement_source(
                    state.get("trademark_data", {}), tools["get_daily_announcement"],
                )
                if source is not None:
                    source_id, locator = source
                    search_context["target_announcement_source"] = {"source_id": source_id, "locator": locator}
                    initial_sources = (source,)
            prompt = build_deep_analysis_prompt(state, search_context=search_context)
            raw = await analyze_with_pi(
                system_prompt=prompt.system, user_prompt=prompt.user,
                tools=tools, provider=ctx.pi_provider, model=ctx.pi_model, initial_sources=initial_sources,
                faux_turns=ctx.faux_turns, max_iterations=ctx.pi_max_iterations,
            )
            return {"analysis_report": AnalysisReport.model_validate(raw).root}
        except PiAnalysisError as error:
            print(f"Pi 分析崩溃: {error}", flush=True)
            if error.__cause__ is not None:
                print(f"Pi 底层异常: {type(error.__cause__).__name__}: {error.__cause__}", flush=True)
            gap = f"本轮分析待复核：{error}"
        except Exception as error:
            print(f"Pi 分析崩溃: {type(error).__name__}: {error}", flush=True)
            gap = "本轮深度分析未能产出可核验的报告，需复核数据来源或重新分析。"
    else:
        gap = "本轮未配置 Pi 分析模型，待完成证据比较。"
    pending_feedback = ["待复核的法务意见：" + entry["comment"] for entry in state.get("feedback_history", [])]
    report = AnalysisReport.model_validate({
        "conclusion": "本轮分析不可用，交法务复核。",
        "supporting_factors": [],
        "adverse_factors": [],
        "evidence_gaps": [gap, *pending_feedback],
    })
    return {"analysis_report": report.root}


def record_triage_disposition(state: CaseWorkflowState) -> CaseWorkflowState:
    """保留分流依据；监控项需有经办人及有效的回看日期。"""
    case = state["case_context"]
    result = state.get("triage_result") or {}
    category = state.get("manual_override") or result.get("category")
    if category not in ("monitor", "ignore"):
        raise ValueError("仅可登记已选定的监控或忽略处置")
    entry = {"category": category, "triage_result": result, "manual_override": state.get("manual_override")}
    if category == "monitor":
        if not case.get("owner") or not case.get("review_on"):
            raise ValueError("监控项需要负责人和回看日期")
        entry.update(owner=case["owner"], review_on=date.fromisoformat(case["review_on"]).isoformat())
    return {"triage_disposition": entry}


def create_approval_card(state: CaseWorkflowState) -> CaseWorkflowState:
    """按案件号、版本号 upsert；graph 的字段合并函数也处理同一步的并发局部更新。"""
    case = state["case_context"]
    key = {"case_id": case["case_id"], "version": case["version"]}
    current = state.get("approval_card", {})
    decision = state.get("human_decision") or {}
    prior = decision.get("signed_card", {})
    same_version = all(prior.get(k) == v for k, v in key.items())
    round_no = decision.get("approval_round", 1) if same_version else 1
    if same_version and decision.get("disposition") in ("reanalyze", "revise"):
        round_no += 1
    patch = {**key, "approval_round": round_no,
             "time_deadline_info": state.get("time_deadline_info") or {
                 "status": "pending", "needs_attention": True, "reason": "期限待核，请优先核对"},
             "owner": case.get("owner"), "review_on": case.get("review_on")}
    if state.get("analysis_report"):
        patch["analysis_report"] = AnalysisReport.model_validate(state["analysis_report"]).root
    if same_version and decision.get("edits"):
        patch["edits"] = decision["edits"]
    # 始终携带公告作为办案附件，卡片展示内容按是否有报告生成。
    patch["announcement"] = state.get("trademark_data", {})
    identity = ("case_id", "version", "approval_round")
    if all(current.get(k) == patch[k] for k in identity):
        # 避免时限分支将自己读到的旧报告写回，覆盖同一轮刚完成的新报告。
        patch = {k: v for k, v in patch.items() if k in identity or v != current.get(k)}
    return {"approval_card": patch}


def _card_revision(card: dict) -> str:
    content = json.dumps(card, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(content.encode()).hexdigest()


class _ApprovalChoice(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    case_id: str
    version: str
    approval_round: int
    revision: str
    action: Literal["approve", "edit", "reject"]
    disposition: Literal["opposition_draft", "monitoring_report", "archive", "revise", "reanalyze"]
    reason: str
    edits: str = ""
    deadline_review: str = ""


OUTPUT_NODES = {
    "opposition_draft": "generate_opposition_draft",
    "monitoring_report": "generate_monitoring_report",
    "archive": "archive_case",
}


def human_approval(state: CaseWorkflowState, runtime: Runtime[NodeServices]) -> CaseWorkflowState:
    """按卡片的具体内容签认，意见和签认快照随本次 State 更新一起提交。"""
    card = state["approval_card"]
    case = state["case_context"]
    if (card["case_id"], card["version"]) != (case["case_id"], case["version"]):
        raise ValueError("审批卡已不属于当前案卷")
    revision = _card_revision(card)
    prior = state.get("human_decision") or {}
    if prior.get("signed_card") == card:
        return {}
    reply = _ApprovalChoice.model_validate(interrupt({
        "type": "human_approval", "card": deepcopy(card), "revision": revision,
        "actions": ["approve", "edit", "reject"],
    }))
    if (reply.case_id, reply.version, reply.approval_round, reply.revision) != (
        card["case_id"], card["version"], card["approval_round"], revision
    ):
        raise ValueError("签认版本与当前卡片不符，请重新核对")
    actions = {"approve": OUTPUT_NODES.keys(), "edit": ("revise", "reanalyze"), "reject": ("archive", "reanalyze")}
    if reply.disposition not in actions[reply.action] or not reply.reason:
        raise ValueError("审批动作需要有效的处置去向及理由")
    if reply.disposition == "revise" and not reply.edits:
        raise ValueError("修改后重审需要修订内容")
    now = runtime.context.now().astimezone(ZoneInfo("Asia/Shanghai"))
    deadline = card["time_deadline_info"].get("legal_deadline")
    if reply.disposition == "opposition_draft" and deadline and now.date() > date.fromisoformat(deadline):
        if not reply.deadline_review:
            raise ValueError("法定期限已过，出具草案前需法务说明核实结果")
    if reply.disposition == "monitoring_report":
        if not card.get("owner") or not card.get("review_on"):
            raise ValueError("监控报告需要在签认前指定负责人和回看日期")
        date.fromisoformat(card["review_on"])
    reviewer = runtime.context.reviewer.strip()
    if not reviewer:
        raise ValueError("缺少经验证的审批人身份")
    update: CaseWorkflowState = {"human_decision": {
        "action": reply.action, "disposition": reply.disposition, "reason": reply.reason,
        "reviewer": reviewer, "approval_round": reply.approval_round, "signed_card": deepcopy(card),
        "edits": reply.edits, "signed_at": now.isoformat(), "deadline_review": reply.deadline_review,
    }}
    if reply.disposition == "reanalyze":
        history = list(state.get("feedback_history", []))
        entry = {"report_version": reply.version, "approval_round": reply.approval_round, "comment": reply.reason}
        if not any(
            old["report_version"] == reply.version and old["approval_round"] == reply.approval_round
            for old in history
        ):
            history.append(entry)
        update.update(feedback_history=history, analysis_report=None)
    return update


def route_after_approval(state: CaseWorkflowState) -> str:
    decision = state.get("human_decision") or {}
    action, destination = decision.get("action"), decision.get("disposition")
    if action == "approve" and destination in OUTPUT_NODES:
        return OUTPUT_NODES[destination]
    if action == "reject" and destination == "archive":
        return "archive_case"
    if action in ("edit", "reject") and destination == "reanalyze":
        return "deep_analysis"
    if action == "edit" and destination == "revise":
        return "create_approval_card"
    raise ValueError("缺少已签认的有效去向")


def _handoff(state: CaseWorkflowState, kind: str) -> CaseWorkflowState:
    if route_after_approval(state) != OUTPUT_NODES[kind]:
        raise ValueError("生成材料的类型与法务签认的去向不符")
    decision = state["human_decision"]
    card = decision["signed_card"]
    case = state["case_context"]
    if (card["case_id"], card["version"]) != (case["case_id"], case["version"]):
        raise ValueError("签认属于其他案卷版本")
    report = card.get("analysis_report") or {}
    common = {"case_id": card["case_id"], "version": card["version"], "approval_round": card["approval_round"],
              "kind": kind, "announcement": card["announcement"], "reviewer": decision["reviewer"],
              "reason": decision["reason"], "edits": card.get("edits", ""), "time_deadline_info": card["time_deadline_info"]}
    if kind == "opposition_draft":
        grounds = report.get("supporting_factors", [])
        adverse = report.get("adverse_factors", [])
        references = {
            (ref["source_id"], ref["locator"]): ref
            for factor in grounds + adverse for ref in factor["references"]
        }
        common.update(
            title="商标异议申请书（内部草案）",
            recipient=decision["reviewer"],
            status="待人工审定与签收",
            grounds=grounds,
            adverse_factors=adverse,
            evidence_directory=list(references.values()),
            evidence_gaps=report.get("evidence_gaps", ["尚无分析报告，需核对主张与证据。"]),
        )
    elif kind == "monitoring_report":
        if not card.get("owner") or not card.get("review_on"):
            raise ValueError("监控报告需要已签认的负责人和回看日期")
        common.update(title="商标监控报告", recipient=card["owner"], review_on=card["review_on"],
                      analysis=report, status="待签收")
    else:
        common.update(title="案件归档记录", recipient=decision["reviewer"], status="已生成本地归档记录",
                      signed_revision=_card_revision(card))
    return {"delivery": common}


def generate_opposition_draft(state: CaseWorkflowState) -> CaseWorkflowState:
    return _handoff(state, "opposition_draft")


def generate_monitoring_report(state: CaseWorkflowState) -> CaseWorkflowState:
    return _handoff(state, "monitoring_report")


def archive_case(state: CaseWorkflowState) -> CaseWorkflowState:
    return _handoff(state, "archive")
