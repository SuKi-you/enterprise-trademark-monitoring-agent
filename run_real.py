"""用 DeepSeek V4.1 Flash 运行本地案例并保存审批检查点。"""

import argparse
import asyncio
import json
import os
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from types import MappingProxyType

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.types import Command
from openai import OpenAIError

from trademark_monitor_agent.contracts import TriageCategory
from trademark_monitor_agent.deadline import CHINA_TIME
from trademark_monitor_agent.graph import open_sqlite_graph
from trademark_monitor_agent.mock_db import DAILY_ANNOUNCEMENTS
from trademark_monitor_agent.nodes import NodeServices


ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"
CHECKPOINT_FILE = ROOT / ".trademark_agent" / "core.sqlite"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-flash"
DEFAULT_TRIAGE_THRESHOLDS: Mapping[TriageCategory, float] = MappingProxyType(
    {"ignore": 0.90, "monitor": 0.80, "deep_analysis": 0.55}
)


def build_services(
    *,
    reviewer: str = "",
    max_iterations: int = 8,
    confidence_thresholds: Mapping[TriageCategory, float] | None = DEFAULT_TRIAGE_THRESHOLDS,
) -> NodeServices:
    """给 LangChain 和 Pi 配置同一模型。传入 None 可使用原有的统一初筛门槛。"""
    load_dotenv(ENV_FILE, override=False)
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise ValueError(f"请在 {ENV_FILE} 的 DEEPSEEK_API_KEY= 后填写 API Key")
    # Pi 子进程从环境读取同一密钥。密钥不进入案卷 State 或工具协议。
    os.environ["DEEPSEEK_API_KEY"] = key
    return NodeServices(
        triage_model=ChatOpenAI(
            model=DEEPSEEK_MODEL,
            base_url=DEEPSEEK_BASE_URL,
            api_key=key,
            use_responses_api=False,
            # 初筛只需一次结构化比对。API 使用标准工具调用及 DeepSeek 的 max_tokens。
            disabled_params={"parallel_tool_calls": None},
            extra_body={"thinking": {"type": "enabled"}, "max_tokens": 8192},
            timeout=60,
            max_retries=1,
        ),
        triage_output_method="function_calling",
        confidence_threshold=0.8,
        confidence_thresholds=confidence_thresholds,
        pi_provider="deepseek",
        pi_model=DEEPSEEK_MODEL,
        pi_max_iterations=max_iterations,
        reviewer=reviewer,
    )


def _demo_input(thread_id: str, application_number: str) -> dict:
    review_on = datetime.now(CHINA_TIME).date() + timedelta(days=7)
    return {
        "case_context": {
            "case_id": thread_id,
            "version": "v1",
            "owner": "本地演示品牌团队",
            "review_on": review_on.isoformat(),
            "monitoring_context": {"brands": [{"name": "栖川云", "classes": [9]}]},
        },
        "trademark_data": {"application_number": application_number},
    }


async def run_case(args: argparse.Namespace, services: NodeServices) -> dict:
    config = {"configurable": {"thread_id": args.thread_id}}
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    async with open_sqlite_graph(CHECKPOINT_FILE) as graph:
        saved = await graph.aget_state(config)
        if args.resume is not None:
            if not saved.interrupts:
                raise ValueError(f"线程 {args.thread_id} 没有等待确认的暂停点")
            if not services.reviewer.strip():
                raise ValueError("恢复时请用 --reviewer 填写本次作出决定的法务人员")
            reply = json.loads(args.resume.read_text(encoding="utf-8-sig"))
            if not isinstance(reply, dict):
                raise ValueError("恢复文件必须包含一个 JSON 对象")
            return await graph.ainvoke(Command(resume=reply), config, context=services, durability="sync")
        if saved.values:
            return {**saved.values, "__interrupt__": saved.interrupts}
        initial = _demo_input(args.thread_id, args.application_number)
        return await graph.ainvoke(initial, config, context=services, durability="sync")


def main() -> int:
    parser = argparse.ArgumentParser(description="以 DeepSeek V4.1 Flash 和本地演示数据运行商标监测工作流。")
    parser.add_argument("--thread-id", default="deepseek_demo_001", help="案卷线程。恢复时使用同一个值。")
    parser.add_argument(
        "--application-number", default=DAILY_ANNOUNCEMENTS[0]["application_number"],
        help="本地演示公告申请号。",
    )
    parser.add_argument("--max-iterations", default=8, type=int, help="每轮深度分析最多调用模型的次数。")
    parser.add_argument("--resume", type=Path, help="包含人工决定的 JSON 文件路径。")
    parser.add_argument("--reviewer", default="", help="本次作出决定的法务人员。")
    args = parser.parse_args()
    if args.max_iterations < 1:
        parser.error("--max-iterations 必须为正整数")
    try:
        services = build_services(reviewer=args.reviewer, max_iterations=args.max_iterations)
        result = asyncio.run(run_case(args, services))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    except OpenAIError as error:
        status = getattr(error, "status_code", None)
        detail = f"HTTP {status}" if status else type(error).__name__
        parser.exit(1, f"DeepSeek 分类请求失败（{detail}）。请检查配置后重试。\n")
    pending = result.pop("__interrupt__", ())
    if pending:
        result["__interrupt__"] = [{"id": item.id, "value": item.value} for item in pending]
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
