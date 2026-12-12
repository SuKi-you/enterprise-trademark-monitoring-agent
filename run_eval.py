"""直接调用 LangGraph 评估本地数据集，分类和深查沿用项目的模型配置。"""

import asyncio
import json
import os
import re
import unicodedata
from collections import Counter
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from statistics import mean
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.types import Command

from run_real import ENV_FILE, build_services
from trademark_monitor_agent.graph import graph
from trademark_monitor_agent.mock_db import INTERNAL_RIGHTS
from trademark_monitor_agent.nodes import NodeServices
from trademark_monitor_agent.state import CaseWorkflowInput


DATASET_PATH = Path(__file__).with_name("eval_dataset.json")
TRIAGE_CATEGORIES = ("ignore", "monitor", "deep_analysis")
REPORT_SECTIONS = (
    {"supporting_factors", "支持异议", "支持异议的因素", "支持因素", "有利因素", "有利于异议的因素"},
    {"adverse_factors", "不利因素", "不利于异议的因素", "不利于异议", "反对异议的因素"},
    {"evidence_gaps", "证据缺口", "证据缺失", "证据不足", "待补证据", "待补充的证据"},
)
# 匹配独占一行或后接冒号的小标题，也支持 “## 二、不利因素” 和 “【证据缺口】”。
TEXT_HEADING = re.compile(
    r"(?:^|(?<=[\s;。]))[#>*+\- \t]*"
    r"(?:\(?[\d一二三四五六七八九十]+[、.)][ \t]*)?"
    r"[*_【\[]*(\w+?)[*_]*(?=[ \t]*(?:[:】\]]|$))",
    re.MULTILINE,
)
JUDGE_SYSTEM_PROMPT = (
    "你是一个极其严苛的法务审查专家。请阅读【生成的报告】和【标准要求】，逐条判断报告是否在语义上满足了标准要求"
    "（同义词或意思相近即可判定通过，但漏掉核心逻辑绝对不行）。 请返回严格的 JSON 格式："
    '{"coverage_score": 0.8, "reason": "简要说明原因"} coverage_score 是 0 到 1 之间的浮点数，表示命中比例。'
)
ANNOUNCEMENT_FIELDS = (
    "name", "nice_class", "application_number", "applicant", "issue", "published_on", "procedure", "goods_services",
)


def load_dataset(path: Path) -> list[dict]:
    cases = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("评估数据集应为非空 JSON 数组")
    for number, case in enumerate(cases, start=1):
        if not isinstance(case, dict):
            raise ValueError(f"第 {number} 项用例应为 JSON 对象")
        case_id = case.get("case_id")
        input_data = case.get("input_data")
        expected = case.get("expected_behavior")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"第 {number} 项用例缺少 case_id")
        if not isinstance(input_data, dict) or not isinstance(input_data.get("trademark_data"), dict):
            raise ValueError(f"{case_id} 缺少 input_data.trademark_data")
        if not isinstance(expected, dict) or expected.get("triage_category") not in TRIAGE_CATEGORIES:
            raise ValueError(f"{case_id} 的预期分类无效")
        factors = expected.get("report_must_include_factors")
        if not isinstance(factors, list) or not all(isinstance(factor, str) and factor.strip() for factor in factors):
            raise ValueError(f"{case_id} 的预期报告要点应为字符串列表")
    return cases


def check_hard_rules(actual_category: str | None, expected_category: str, report_text: str | dict | None) -> bool:
    """核对原始分类，并检查深度分析报告的三个板块。"""
    if actual_category != expected_category:
        return False
    if expected_category in ("ignore", "monitor"):
        return True
    if expected_category != "deep_analysis" or not report_text:
        return False
    if isinstance(report_text, dict):
        headings = report_text.keys()
    elif report_text.lstrip().startswith("{"):
        try:
            headings = json.loads(report_text).keys()
        except json.JSONDecodeError:
            return False
    else:
        headings = TEXT_HEADING.findall(unicodedata.normalize("NFKC", report_text))
    return all(not aliases.isdisjoint(headings) for aliases in REPORT_SECTIONS)


def build_judge_model() -> ChatOpenAI:
    """使用固定模型和生成参数对报告评分。"""
    load_dotenv(ENV_FILE, override=False)
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise ValueError(f"请在 {ENV_FILE} 的 DEEPSEEK_API_KEY= 后填写 API Key")
    return ChatOpenAI(
        model="deepseek-flash",
        base_url="https://api.deepseek.com",
        api_key=key,
        use_responses_api=False,
        extra_body={"thinking": {"type": "disabled"}, "max_tokens": 1024},
        temperature=0,
        timeout=60,
        max_retries=1,
    )


async def judge_with_llm(
    report_text: str, expected_factors: list[str], *, model: BaseChatModel | None = None,
) -> float:
    """单独向裁判提交报告和标准。打印原始回复，调用或解析失败时打印异常并计零分。"""
    if not expected_factors:
        return 0.0
    if model is None:
        model = build_judge_model()
    materials = {"生成的报告": report_text, "标准要求": expected_factors}
    try:
        reply = await model.ainvoke([
            SystemMessage(content=JUDGE_SYSTEM_PROMPT),
            HumanMessage(content=json.dumps(materials, ensure_ascii=False)),
        ])
    except Exception as exc:
        print(f"裁判模型出错: {exc}", flush=True)
        return 0.0
    text = reply.text
    print(f"裁判模型原始文本: {text}", flush=True)
    try:
        try:
            verdict = json.loads(text)
        except json.JSONDecodeError:
            block = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
            if not block:
                raise
            verdict = json.loads(block.group(1))
        score = verdict["coverage_score"]
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError("coverage_score 必须是 0 至 1 之间的数值")
        return float(score)
    except (KeyError, TypeError, ValueError) as exc:
        print(f"裁判模型出错: {exc}", flush=True)
        return 0.0


def prepare_case(input_data: dict, thread_id: str, services: NodeServices) -> tuple[CaseWorkflowInput, NodeServices]:
    """只接收题面。将公告注入本案数据源，并从本地台账配好监测范围。"""
    source = input_data["trademark_data"]
    announcement = {field: source[field] for field in ANNOUNCEMENT_FIELDS if field in source}
    monitored_brands: dict[str, set[int]] = {}
    for right in INTERNAL_RIGHTS:
        monitored_brands.setdefault(right["name"], set()).add(right["nice_class"])
    brands = [{"name": name, "classes": sorted(classes)} for name, classes in monitored_brands.items()]
    case_state: CaseWorkflowInput = {
        "case_context": {
            "case_id": thread_id,
            "version": "v1",
            "owner": "评估用品牌团队",
            "review_on": (services.now().date() + timedelta(days=7)).isoformat(),
            "monitoring_context": {"brands": brands},
            "search_context": {"monitored_brands": brands},
        },
        "trademark_data": announcement,
    }
    return case_state, replace(services, announcements=(announcement,), reviewer="Eval模拟法务")


def simulated_legal_reply(request: dict, expected_category: str) -> dict:
    """分类快审按标签改判。正式审批只签认当前中断给出的卡片版本。"""
    if request["type"] == "confirm_triage":
        return {
            "case_id": request["case_id"], "version": request["version"],
            "category": expected_category, "reason": "Eval自动确认",
        }
    if request["type"] == "human_approval":
        card = request["card"]
        return {
            "case_id": card["case_id"], "version": card["version"],
            "approval_round": card["approval_round"], "revision": request["revision"],
            "action": "approve", "disposition": "opposition_draft", "reason": "Eval自动审批",
            "deadline_review": "Eval模拟签认，仅用于测试内部草案生成。",
        }
    raise ValueError(f"无法模拟的中断类型 {request['type']!r}")


async def run_evaluation(cases: list[dict], services: NodeServices) -> None:
    """逐案运行流程，并按原始分类和最终报告评分。"""
    run_id = uuid4().hex
    correct = 0
    hard_rule_passes = 0
    judged_scores: list[float] = []
    judge_model = None
    interrupt_counts: Counter[str] = Counter()
    print(f"{'CASE ID':<12}  {'EXPECTED':<14}  {'ACTUAL':<14}  分类  硬规则  语义覆盖  人工干预次数  状态", flush=True)
    print("-" * 98, flush=True)
    for index, case in enumerate(cases, start=1):
        thread_id = f"eval-{run_id}-{index}"
        config = {"configurable": {"thread_id": thread_id}}
        expected = case["expected_behavior"]
        expected_category = expected["triage_category"]
        state = {}
        actual_category = None
        interventions = 0
        status = "完成"
        try:
            case_input, context = prepare_case(case["input_data"], thread_id, services)
            state = await graph.ainvoke(case_input, config, context=context)
            # 在模拟法务介入前固定原始分类，人工改判仅影响后续路由。
            actual_category = (state.get("triage_result") or {}).get("category")
            while pending := state.get("__interrupt__"):
                interventions += len(pending)
                interrupt_counts.update(item.value["type"] for item in pending)
                if len(pending) == 1:
                    resume = simulated_legal_reply(pending[0].value, expected_category)
                else:
                    resume = {item.id: simulated_legal_reply(item.value, expected_category) for item in pending}
                state = await graph.ainvoke(Command(resume=resume), config, context=context)
        except Exception as exc:
            status = f"执行错误 {type(exc).__name__}"

        category_passed = actual_category == expected_category
        correct += category_passed
        report = state.get("analysis_report")
        hard_rules_passed = check_hard_rules(actual_category, expected_category, report)
        hard_rule_passes += hard_rules_passed

        factors = expected["report_must_include_factors"]
        score = "-" if hard_rules_passed else "0.0%"
        if hard_rules_passed and factors:
            if judge_model is None:
                judge_model = build_judge_model()
            report_text = json.dumps(report, ensure_ascii=False) if isinstance(report, dict) else report or ""
            coverage = await judge_with_llm(report_text, factors, model=judge_model)
            judged_scores.append(coverage)
            score = f"{coverage:.1%}"

        print(
            f"{case['case_id']:<12}  {expected_category:<14}  {actual_category or '-':<14}  "
            f"{'PASS' if category_passed else 'FAIL':<4}  {'PASS' if hard_rules_passed else 'FAIL':<6}  "
            f"{score:>8}  {interventions:>12}  {status}",
            flush=True,
        )
    print(
        f"人工干预次数 {interrupt_counts.total()}（分类确认 {interrupt_counts['confirm_triage']}，"
        f"法务审批 {interrupt_counts['human_approval']}）"
    )
    print("ACTUAL 取首次分流结果。硬规则通过且有预期要点的用例进入裁判。'-' 表示无要点评分。")
    average = f"{mean(judged_scores):.1%}" if judged_scores else "N/A"
    total = len(cases)
    print(
        f"总共跑了 {total} 个用例，分类准确率 {correct / total:.1%}（{correct}/{total}），"
        f"硬规则通过率 {hard_rule_passes / total:.1%}（{hard_rule_passes}/{total}），"
        f"语义覆盖平均分 {average}（{len(judged_scores)} 个用例进入裁判）"
    )


def main() -> None:
    try:
        cases = load_dataset(DATASET_PATH)
        services = build_services()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
    asyncio.run(run_evaluation(cases, services))


if __name__ == "__main__":
    main()
