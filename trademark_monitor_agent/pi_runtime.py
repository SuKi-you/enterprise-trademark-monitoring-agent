"""Run one Pi Agent in a local Node process. Its tools stay bound to the Python case context."""

import asyncio
import json
import os
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from langchain_core.tools import BaseTool
from pydantic import ValidationError

from .contracts import AnalysisFields, AnalysisReport

WORKER = Path(__file__).with_name("pi") / "worker.mjs"
MAX_FRAME_BYTES = 2 * 1024 * 1024


class PiAnalysisError(RuntimeError):
    """A failed bounded analysis. The caller can produce a report identifying the evidence gap."""


def _references(value: object):
    """Collect the actual citation coordinates returned by successful evidence tools."""
    if isinstance(value, dict):
        source, locator = value.get("source_id"), value.get("locator")
        if isinstance(source, str) and isinstance(locator, str):
            yield (source, locator)
        for child in value.values():
            yield from _references(child)
    elif isinstance(value, list):
        for child in value:
            yield from _references(child)


def _checked_report(value: object, observed: set[tuple[str, str]]) -> AnalysisFields:
    try:
        report = AnalysisReport.model_validate(value).root
    except ValidationError as error:
        raise PiAnalysisError("分析结果不符合 AnalysisReport 契约") from error
    for factor in report["supporting_factors"] + report["adverse_factors"]:
        for ref in factor["references"]:
            if (ref["source_id"], ref["locator"]) not in observed:
                raise PiAnalysisError("报告含本轮取证未返回的引用位置")
    return report


def _send(pipe, message: dict) -> None:
    try:
        encoded = json.dumps(message, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
    except (TypeError, ValueError) as error:
        raise PiAnalysisError("Pi 输入或工具结果不能编码为 JSON") from error
    if len(encoded) > MAX_FRAME_BYTES:
        raise PiAnalysisError("本轮输入或工具结果超过大小预算")
    pipe.write(encoded)
    pipe.flush()


async def analyze_with_pi(
    *,
    system_prompt: str,
    user_prompt: str,
    tools: Mapping[str, BaseTool],
    provider: str,
    model: str,
    faux_turns: Sequence[dict] | None = None,
    max_iterations: int = 8,
    max_tool_calls: int = 12,
    timeout_seconds: float = 60,
) -> AnalysisFields:
    """Send two strings to Pi and service only the supplied tools over private stdio.

    A trusted caller selects the model. For offline verification, supply provider="faux"
    and a sequence of {"tool": name, "arguments": {...}} or {"text": json_text} turns.
    """
    if type(max_iterations) is not int or max_iterations < 1 or max_tool_calls < 0 or timeout_seconds <= 0:
        raise ValueError("Pi 分析预算无效")
    if (provider == "faux") != (faux_turns is not None):
        raise ValueError("faux_turns 仅用于 faux 模型且必须显式提供")
    if provider == "deepseek" and not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        raise PiAnalysisError("请在项目 .env 中配置 DEEPSEEK_API_KEY")
    node = shutil.which("node")
    if not node:
        raise PiAnalysisError("本机未安装 Node.js")
    declarations = []
    for name, tool in tools.items():
        if tool.name != name:
            raise ValueError("工具注册名与绑定实例不一致")
        schema = tool.args_schema
        parameters = schema if isinstance(schema, dict) else tool.get_input_schema().model_json_schema()
        declarations.append({"name": name, "description": tool.description, "parameters": parameters})
    request = {
        "systemPrompt": system_prompt, "userPrompt": user_prompt,
        "provider": provider, "model": model, "fauxTurns": faux_turns,
        "maxIterations": max_iterations, "tools": declarations,
    }
    # Popen works on Windows with either the selector or proactor event loop.
    try:
        proc = subprocess.Popen(
            [node, str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
    except OSError as error:
        raise PiAnalysisError("本地 Pi 进程未能启动") from error
    observed: set[tuple[str, str]] = set()
    calls = 0
    try:
        async with asyncio.timeout(timeout_seconds):
            await asyncio.to_thread(_send, proc.stdin, request)
            while True:
                line = await asyncio.to_thread(proc.stdout.readline, MAX_FRAME_BYTES + 1)
                if not line:
                    raise PiAnalysisError("本地 Pi 进程提前退出，请检查 Node 与项目 npm 依赖")
                if len(line) > MAX_FRAME_BYTES:
                    raise PiAnalysisError("Pi 响应超过大小预算")
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise PiAnalysisError("本地 Pi 返回的消息不是对象")
                if event["type"] == "report":
                    return _checked_report(event["report"], observed)
                if event["type"] == "tool_error":
                    print(f"Pi 工具调用出错 [{event['name']}]: {event['detail']}", flush=True)
                    continue
                if event["type"] == "error":
                    if event["code"] == "iteration_limit":
                        raise PiAnalysisError(f"已达到 {max_iterations} 轮模型调用上限，分析报告待补")
                    raise PiAnalysisError("Pi 未返回完整报告：" + event["code"]) from RuntimeError(event["detail"])
                if event["type"] != "tool" or event["name"] not in tools:
                    raise PiAnalysisError("Pi 请求了未授权的工具")
                calls += 1
                if calls > max_tool_calls:
                    raise PiAnalysisError("本轮取证已用完工具调用预算")
                reply = {"id": event["id"]}
                try:
                    result = await tools[event["name"]].ainvoke(event["args"])
                except ValidationError as error:
                    details = error.errors(include_input=False, include_context=False, include_url=False)
                    print(f"Pi 工具参数校验失败 [{event['name']}]: {details}", flush=True)
                    reply["error"] = True
                except Exception as error:
                    print(f"Pi 工具执行失败 [{event['name']}]: {type(error).__name__}: {error}", flush=True)
                    reply["error"] = True
                else:
                    if isinstance(result, dict) and result.get("isError"):
                        reply["error"] = True
                    else:
                        reply["result"] = result
                        observed.update(_references(result))
                await asyncio.to_thread(_send, proc.stdin, reply)
    except TimeoutError as error:
        raise PiAnalysisError("Pi 分析超过本案的时间预算") from error
    except (OSError, KeyError, UnicodeError, json.JSONDecodeError) as error:
        raise PiAnalysisError("本地 Pi 通信中断或消息格式错误") from error
    finally:
        if proc.poll() is None:
            proc.kill()
        await asyncio.to_thread(proc.wait)
        proc.stdin.close()
        proc.stdout.close()
