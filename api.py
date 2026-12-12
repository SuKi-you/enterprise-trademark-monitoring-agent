"""本地商标监测演示 API。运行 python api.py 启动服务。"""
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
import asyncio
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import date, time, timedelta
from pathlib import Path
from random import choice
from typing import Literal
from uuid import uuid4

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot
from openai import OpenAIError
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from run_real import CHECKPOINT_FILE, ENV_FILE, build_services
from trademark_monitor_agent.contracts import AnalysisFields, TriageCategory, TriageFields
from trademark_monitor_agent.deadline import CHINA_TIME, CalendarDay, DeadlinePolicy, DeadlineRule
from trademark_monitor_agent.graph import open_sqlite_graph
from trademark_monitor_agent.mock_db import EXTERNAL_HISTORY, INTERNAL_EVIDENCE, INTERNAL_RIGHTS
from trademark_monitor_agent.nodes import OUTPUT_NODES, NodeServices
from trademark_monitor_agent.state import CaseWorkflowInput, HumanDecision


API_DATABASE = CHECKPOINT_FILE.with_name("api.sqlite")
DEMO_REVIEWER = "本地演示法务"
LOGGER = logging.getLogger("uvicorn.error")
MODEL_ERROR = "模型服务请求失败，请核对 DeepSeek 配置后重试"
WORKFLOW_ERROR = "工作流执行失败，请查看服务日志"
STOPPED_ERROR = "工作流在完成前停止，请重新发起模拟"
TaskStatus = Literal["pending", "running", "completed", "failed"]
RISK_LEVEL = {"ignore": "low", "monitor": "medium", "deep_analysis": "high"}
APPROVAL_DESTINATIONS = {
    "approve": frozenset(OUTPUT_NODES),
    "reject": {"archive", "reanalyze"},
    "edit": {"revise", "reanalyze"},
}


class ReviewInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    reason: str = ""


class TriageConfirmation(ReviewInput):
    category: TriageCategory


class Approval(ReviewInput):
    action: Literal["approve", "reject", "edit"]
    disposition: Literal["opposition_draft", "monitoring_report", "archive", "reanalyze", "revise"]
    revision: str | None = None
    edits: str = ""
    deadline_review: str = ""


class SimulateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    application_number: str | None = Field(default=None, min_length=1, max_length=256)
    trademark_data: dict[str, JsonValue] | None = None

    @model_validator(mode="after")
    def validate_selection(self):
        if self.trademark_data is None:
            return self
        if self.application_number is not None:
            raise ValueError("申请号和自定义公告只能指定一种")
        for field in ("application_number", "name"):
            value = self.trademark_data.get(field)
            if not isinstance(value, str) or not 1 <= len(value.strip()) <= 256:
                raise ValueError(f"自定义公告的 {field} 须为 1 至 256 个字符的字符串")
            self.trademark_data[field] = value.strip()
        nice_class = self.trademark_data.get("nice_class")
        if type(nice_class) is not int or not 1 <= nice_class <= 45:
            raise ValueError("自定义公告的 nice_class 须为 1 至 45 的整数")
        for field in ("issue", "published_on", "procedure"):
            value = self.trademark_data.get(field)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"自定义公告的 {field} 须为字符串")
        return self


class AnnouncementOption(BaseModel):
    application_number: str = Field(coerce_numbers_to_str=True)
    name: str
    nice_class: int | None = None
    issue: str | None = Field(default=None, coerce_numbers_to_str=True)
    published_on: str | None = None


class EvidenceDetail(BaseModel):
    source_id: str
    locator: str
    category: Literal["announcement", "prior_right", "registry", "case_evidence"]
    record: dict[str, JsonValue]


class PendingTask(BaseModel):
    thread_id: str
    announcement_name: str | None
    triage_category: TriageCategory | None
    risk_level: Literal["low", "medium", "high"] | None
    interrupt_type: Literal["confirm_triage", "human_approval"] | None
    status: TaskStatus = "pending"
    application_number: str | None = Field(default=None, coerce_numbers_to_str=True)
    nice_class: int | None = None
    approval_round: int | None = None
    remaining_days: int | None = None
    needs_attention: bool = False
    deadline_status: str | None = None


class TaskDetail(PendingTask):
    trademark_data: dict[str, JsonValue]
    triage_result: TriageFields | None
    manual_override: TriageCategory | None
    analysis_report: AnalysisFields | None
    time_deadline_info: dict[str, JsonValue] | None
    human_decision: HumanDecision | None
    delivery: dict[str, JsonValue] | None
    interrupt: dict[str, JsonValue] | None
    next_nodes: list[str] = Field(default_factory=list)
    approval_card: dict[str, JsonValue] | None = None
    triage_disposition: dict[str, JsonValue] | None = None
    triage_confirmation: dict[str, JsonValue] | None = None
    feedback_history: list[dict[str, JsonValue]] = Field(default_factory=list)
    error_message: str | None = None


def _select_announcement(services: NodeServices, request: SimulateRequest | None = None) -> dict[str, JsonValue]:
    if request is not None:
        if request.trademark_data is not None:
            return request.trademark_data
        if request.application_number is not None:
            matches = [
                row for row in services.announcements
                if str(row.get("application_number", "")).strip() == request.application_number
            ]
            if not matches:
                raise HTTPException(404, "未找到申请号对应的本地公告")
            if len(matches) != 1:
                raise HTTPException(409, "该申请号对应多条公告，请指定一条完整公告")
            return matches[0]
    if not services.announcements:
        raise HTTPException(503, "当前没有可模拟的公告")
    return choice(services.announcements)


def _simulation_input(
    thread_id: str, services: NodeServices, announcement: dict[str, JsonValue] | None = None,
) -> CaseWorkflowInput:
    if announcement is None:
        announcement = _select_announcement(services)
    selector = {key: announcement[key] for key in ("application_number", "name", "issue") if key in announcement}
    brand_classes: dict[str, set[int]] = {}
    for right in INTERNAL_RIGHTS:
        brand_classes.setdefault(right["name"], set()).add(right["nice_class"])
    brands = [{"name": name, "classes": sorted(classes)} for name, classes in brand_classes.items()]
    review_on = services.now().astimezone(CHINA_TIME).date() + timedelta(days=7)
    return {
        "trademark_data": selector,
        "case_context": {
            "case_id": thread_id,
            "version": "v1",
            "owner": "本地演示品牌团队",
            "review_on": review_on.isoformat(),
            "monitoring_context": {"brands": brands},
            "search_context": {"monitored_brands": brands},
        },
    }


def _task_detail(
    thread_id: str, snapshot: StateSnapshot | None, *, initial: dict[str, JsonValue] | None = None,
    running: bool = False, error_message: str | None = None,
) -> TaskDetail:
    state = snapshot.values if snapshot else {}
    announcement = {**(initial or {}), **state.get("trademark_data", {})}
    category = state.get("manual_override") or (state.get("triage_result") or {}).get("category")
    card = state.get("approval_card") or None
    human_decision = state.get("human_decision")
    deadline = state.get("time_deadline_info")
    next_nodes = list(snapshot.next) if snapshot else []
    interrupt = None
    if running:
        status = "running"
    elif error_message or (snapshot and any(task.error for task in snapshot.tasks)):
        status = "failed"
        error_message = error_message or WORKFLOW_ERROR
    elif snapshot and snapshot.interrupts:
        current = snapshot.interrupts[0]
        interrupt = {"id": current.id, "type": current.value["type"], "value": current.value}
        status = "pending"
    elif next_nodes:
        status = "failed"
        error_message = STOPPED_ERROR
    else:
        status = "completed"
    return TaskDetail(
        thread_id=thread_id,
        announcement_name=announcement.get("name"),
        triage_category=category,
        risk_level=RISK_LEVEL.get(category),
        interrupt_type=interrupt["type"] if interrupt else None,
        status=status,
        application_number=announcement.get("application_number"),
        nice_class=announcement.get("nice_class"),
        approval_round=(card or {}).get("approval_round") or (human_decision or {}).get("approval_round"),
        remaining_days=(deadline or {}).get("remaining_days"),
        needs_attention=(deadline or {}).get("needs_attention", False),
        deadline_status=(deadline or {}).get("status"),
        trademark_data=announcement,
        triage_result=state.get("triage_result"),
        manual_override=state.get("manual_override"),
        analysis_report=state.get("analysis_report"),
        time_deadline_info=deadline,
        human_decision=human_decision,
        delivery=state.get("delivery"),
        interrupt=interrupt,
        next_nodes=next_nodes,
        approval_card=card,
        triage_disposition=state.get("triage_disposition"),
        triage_confirmation=state.get("triage_confirmation"),
        feedback_history=state.get("feedback_history", []),
        error_message=error_message,
    )


def _task_priority(task: PendingTask) -> int:
    if task.status == "running" or (task.status == "pending" and task.needs_attention):
        return 0
    return 1 if task.status == "pending" else 2


def _demo_deadline_policy(today: date) -> DeadlinePolicy:
    """模拟初审公告期限，日历只区分周一至周五与周末。"""
    change = date(2027, 1, 1)
    rules = tuple(
        rule
        for procedure in ("preliminary", "preliminary_approval", "初步审定公告", "初审公告")
        for rule in (
            DeadlineRule(
                procedure, date(2019, 11, 1), change - timedelta(days=1), 3,
                "演示估算，按公告日模拟 2019 年商标法第三十三条（含跨年公告）",
                cross_boundary_confirmed=True,
            ),
            DeadlineRule(procedure, change, date.max, 2, "演示估算，2026 年修订商标法第三十六条"),
        )
    )
    weekday = CalendarDay(True, ((time(9), time(12)), (time(13), time(18))))
    weekend = CalendarDay(False, ())
    calendar = {}
    for offset in range(-370, 126):
        day = today + timedelta(days=offset)
        calendar[day] = weekday if day.weekday() < 5 else weekend
    return DeadlinePolicy(rules, "演示日历（仅区分平日与周末）", calendar, preparation_workdays=3, alert_days=7)


def _find_evidence(source_id: str, announcement: dict[str, JsonValue]) -> EvidenceDetail:
    number = announcement.get("application_number")
    if number and source_id == f"ANN-{str(number).strip()}":
        issue = announcement.get("issue")
        locator = f"初审公告记录（{issue}）" if issue else "初审公告记录"
        return EvidenceDetail(source_id=source_id, locator=locator, category="announcement", record=announcement)

    for rows, prefix, category, locator in (
        (INTERNAL_RIGHTS, "PRIOR", "prior_right", "企业自有权利台账"),
        (EXTERNAL_HISTORY, "REG", "registry", "外部商标注册库记录"),
    ):
        for record in rows:
            if source_id == f"{prefix}-{record['name']}-{record['nice_class']}":
                return EvidenceDetail(source_id=source_id, locator=locator, category=category, record=record)
    for record in INTERNAL_EVIDENCE:
        if source_id == record["file_id"]:
            return EvidenceDetail(
                source_id=source_id, locator="企业内部案卷摘录", category="case_evidence", record=record,
            )
    raise HTTPException(404, "未找到该引用来源")


def _resume_payload(pending: dict, decision: TriageConfirmation | Approval, services: NodeServices) -> dict:
    if pending["type"] == "confirm_triage" and isinstance(decision, TriageConfirmation):
        return {"case_id": pending["case_id"], "version": pending["version"], **decision.model_dump()}
    if pending["type"] != "human_approval" or not isinstance(decision, Approval):
        raise HTTPException(409, "提交内容与当前待办类型不符")

    card = pending["card"]
    revision = pending["revision"]
    if decision.revision is not None and decision.revision != revision:
        raise HTTPException(409, "审批卡已更新，请重新打开待办")
    if card["approval_round"] > 1 and not decision.revision:
        raise HTTPException(409, "再次审批时请提交当前卡片的 revision")

    # 在调用 Command 前拦下可纠正的输入错误，保留原暂停点。
    if decision.disposition not in APPROVAL_DESTINATIONS[decision.action]:
        raise HTTPException(422, "审批动作与处置去向不符")
    if decision.disposition == "reanalyze" and not decision.reason:
        raise HTTPException(422, "退回重新分析需要填写待补查事项")
    if decision.disposition == "revise" and not decision.edits:
        raise HTTPException(422, "修改后重审需要填写修订内容")
    if decision.disposition == "monitoring_report":
        try:
            date.fromisoformat(card.get("review_on") or "")
        except ValueError as error:
            raise HTTPException(422, "监控报告需要有效的回看日期") from error
        if not card.get("owner"):
            raise HTTPException(422, "监控报告需要负责人")
    if decision.disposition == "opposition_draft":
        deadline = card["time_deadline_info"].get("legal_deadline")
        if deadline and services.now().astimezone(CHINA_TIME).date() > date.fromisoformat(deadline):
            if not decision.deadline_review:
                raise HTTPException(422, "法定期限已过，请填写核实说明")

    return {
        **decision.model_dump(exclude={"revision"}),
        "case_id": card["case_id"],
        "version": card["version"],
        "approval_round": card["approval_round"],
        "revision": revision,
        "reason": decision.reason or "本地演示中已确认所选审批动作及处置去向。",
    }


def create_app(database_path: Path = API_DATABASE, *, services: NodeServices | None = None) -> FastAPI:
    """复用项目业务图。测试可注入本地服务和独立的检查点文件。"""
    database_path = Path(database_path)
    active_requests: set[str] = set()
    running_tasks: dict[str, asyncio.Task[None]] = {}
    in_flight_meta: dict[str, dict[str, JsonValue]] = {}
    task_errors: dict[str, str] = {}

    @asynccontextmanager
    async def lifespan(server: FastAPI):
        runtime = services
        if runtime is None:
            load_dotenv(ENV_FILE, override=False)
            if os.getenv("DEEPSEEK_API_KEY", "").strip():
                runtime = build_services()
            else:
                LOGGER.warning("未配置 DEEPSEEK_API_KEY，使用离线演示模式，模型分析由法务人工复核。")
                runtime = NodeServices()
            if runtime.deadline_policy is None:
                runtime = replace(runtime, deadline_policy=_demo_deadline_policy(runtime.now().astimezone(CHINA_TIME).date()))
        server.state.services = replace(runtime, reviewer=runtime.reviewer.strip() or DEMO_REVIEWER)
        database_path.parent.mkdir(parents=True, exist_ok=True)
        async with open_sqlite_graph(database_path) as graph:
            server.state.graph = graph
            try:
                yield
            finally:
                jobs = tuple(running_tasks.values())
                for job in jobs:
                    job.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)
                running_tasks.clear()
                in_flight_meta.clear()
                task_errors.clear()
                active_requests.clear()

    server = FastAPI(title="中国商标公告监测与异议准备 Agent", lifespan=lifespan)
    server.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"https?://(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]+)?",
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    async def invoke(thread_id: str, graph_input: CaseWorkflowInput | Command, runtime: NodeServices) -> None:
        graph: CompiledStateGraph = server.state.graph
        config = {"configurable": {"thread_id": thread_id}}
        try:
            await graph.ainvoke(graph_input, config, context=runtime, durability="sync")
        except OpenAIError as error:
            raise HTTPException(502, MODEL_ERROR) from error

    async def run_background(thread_id: str, graph_input: CaseWorkflowInput | Command, runtime: NodeServices) -> None:
        try:
            await invoke(thread_id, graph_input, runtime)
        except Exception as error:
            message = MODEL_ERROR if isinstance(error, HTTPException) and error.status_code == 502 else WORKFLOW_ERROR
            task_errors[thread_id] = message
            LOGGER.warning("后台案卷 %s 执行失败（%s）", thread_id, type(error.__cause__ or error).__name__)
        else:
            in_flight_meta.pop(thread_id, None)
        finally:
            running_tasks.pop(thread_id, None)

    async def read_snapshot(thread_id: str) -> StateSnapshot:
        return await server.state.graph.aget_state({"configurable": {"thread_id": thread_id}})

    async def snapshot_for(thread_id: str) -> StateSnapshot:
        snapshot = await read_snapshot(thread_id)
        if not snapshot.values:
            raise HTTPException(404, "案件不存在")
        return snapshot

    async def read_task(thread_id: str) -> TaskDetail | None:
        was_running = thread_id in running_tasks or thread_id in active_requests
        snapshot = await read_snapshot(thread_id)
        running = thread_id in running_tasks or thread_id in active_requests
        if was_running and not running:
            # 第一次读可能拿到刚完成工作流的中间检查点。
            snapshot = await read_snapshot(thread_id)
            running = thread_id in running_tasks or thread_id in active_requests
        initial = in_flight_meta.get(thread_id)
        error_message = task_errors.get(thread_id)
        if not (snapshot.values or initial or running or error_message):
            return None
        return _task_detail(thread_id, snapshot, initial=initial, running=running, error_message=error_message)

    @server.post("/api/simulate", status_code=201, responses={202: {"model": TaskDetail}})
    async def simulate(response: Response, request: SimulateRequest | None = None, async_run: bool = False) -> TaskDetail:
        """抽取或指定公告。异步模式返回初始状态，后续通过详情接口轮询。"""
        thread_id = uuid4().hex
        runtime = server.state.services
        announcement = _select_announcement(runtime, request)
        if request is not None and request.trademark_data is not None:
            runtime = replace(runtime, announcements=(announcement,))
        graph_input = _simulation_input(thread_id, runtime, announcement)
        if async_run:
            in_flight_meta[thread_id] = announcement
            running_tasks[thread_id] = asyncio.create_task(run_background(thread_id, graph_input, runtime))
            response.status_code = 202
            return _task_detail(thread_id, None, initial=announcement, running=True)
        active_requests.add(thread_id)
        try:
            await invoke(thread_id, graph_input, runtime)
            return _task_detail(thread_id, await snapshot_for(thread_id))
        finally:
            active_requests.remove(thread_id)

    async def saved_thread_ids() -> dict[str, None]:
        graph: CompiledStateGraph = server.state.graph
        checkpointer = graph.checkpointer
        assert checkpointer is not None
        thread_ids: dict[str, None] = {}
        async for saved in checkpointer.alist(None):
            config = saved.config["configurable"]
            if not config.get("checkpoint_ns"):
                thread_ids.setdefault(config["thread_id"], None)
        return thread_ids

    @server.get("/api/pending_tasks")
    async def pending_tasks() -> list[PendingTask]:
        """仅列出各线程当前的待办，每个线程最多出现一次。"""
        # SQLite 在迭代 alist 时持有连接锁，读取 State 必须等迭代结束。
        tasks = []
        for thread_id in await saved_thread_ids():
            task = await read_task(thread_id)
            if task and task.status == "pending":
                tasks.append(task)
        return tasks

    @server.get("/api/tasks")
    async def list_tasks(status: Literal["all", "pending", "running", "completed", "failed"] = "all") -> list[PendingTask]:
        """查询所有案卷，优先展示后台运行及需要关注的待办。"""
        saved = await saved_thread_ids()
        thread_ids = dict.fromkeys((*reversed(in_flight_meta), *saved, *task_errors))
        tasks = []
        for thread_id in thread_ids:
            task = await read_task(thread_id)
            if task and (status == "all" or task.status == status):
                tasks.append(task)
        return sorted(tasks, key=_task_priority)

    @server.get("/api/announcements")
    async def announcements() -> list[AnnouncementOption]:
        """列出可选的本地公告，供模拟入口选择。"""
        return [AnnouncementOption.model_validate(row) for row in server.state.services.announcements]

    @server.get("/api/task/{thread_id}")
    async def task_detail(thread_id: str) -> TaskDetail:
        """读取当前的报告、流程进度及法务复核记录。"""
        task = await read_task(thread_id)
        if task is None:
            raise HTTPException(404, "案件不存在")
        return task

    @server.get("/api/task/{thread_id}/evidence/{source_id:path}")
    async def task_evidence(thread_id: str, source_id: str) -> EvidenceDetail:
        """按报告引用坐标回查当前案卷公告或本地证据记录。"""
        task = await task_detail(thread_id)
        return _find_evidence(source_id, task.trademark_data)

    @server.post("/api/approve/{thread_id}", responses={202: {"model": TaskDetail}})
    async def approve(
        thread_id: str, decision: TriageConfirmation | Approval, response: Response, async_run: bool = False,
    ) -> TaskDetail:
        """按当前暂停点提交初筛确认或法务审批。"""
        if thread_id in active_requests or thread_id in running_tasks:
            raise HTTPException(409, "该待办正在恢复，请稍后刷新")
        active_requests.add(thread_id)
        try:
            snapshot = await snapshot_for(thread_id)
            if len(snapshot.interrupts) != 1:
                raise HTTPException(409, "案件没有可处理的单一待办")
            interrupt = snapshot.interrupts[0]
            runtime = server.state.services
            payload = _resume_payload(interrupt.value, decision, runtime)
            announcement = snapshot.values.get("trademark_data")
            if announcement and announcement not in runtime.announcements:
                # 自定义公告从检查点恢复，也继续提供给本案的取证工具。
                runtime = replace(runtime, announcements=(announcement,))
            command = Command(resume={interrupt.id: payload})
            task_errors.pop(thread_id, None)
            if async_run:
                running_tasks[thread_id] = asyncio.create_task(run_background(thread_id, command, runtime))
                response.status_code = 202
                return _task_detail(thread_id, snapshot, running=True)
            await invoke(thread_id, command, runtime)
            return _task_detail(thread_id, await snapshot_for(thread_id))
        finally:
            active_requests.remove(thread_id)
    web_index = Path(__file__).resolve().parent / "web" / "index.html"

    @server.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        if not web_index.exists():
            raise HTTPException(404, "未找到前端文件 web/index.html")
        return FileResponse(web_index)
    return server


app = create_app()

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, workers=1)
