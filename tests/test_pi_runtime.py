import asyncio
import json
from pathlib import Path

import pytest
from langchain_core.tools import tool

from trademark_monitor_agent.pi_runtime import PiAnalysisError, analyze_with_pi

REFERENCE = {"source_id": "SYNTHETIC-RECORD", "locator": "Entry 1"}
TOOL_TURN = {"tool": "find_record", "arguments": {"query": "synthetic"}}


@pytest.fixture
def evidence():
    calls = []

    @tool
    def find_record(query: str) -> list[dict]:
        """Find a synthetic evidence record by its query."""
        calls.append(query)
        return [{**REFERENCE, "excerpt": "A synthetic excerpt."}]

    return {"find_record": find_record}, calls


def report(reference=REFERENCE):
    return {
        "conclusion": "Synthetic comparison",
        "supporting_factors": [{"statement": "The excerpt supports this finding.", "references": [reference]}],
        "adverse_factors": [],
        "evidence_gaps": ["The business scope still needs verification."],
    }


def run_pi(tools, **options):
    return asyncio.run(analyze_with_pi(
        system_prompt="Write a report from the returned evidence.",
        user_prompt="Compare this synthetic case.",
        model="deepseek-flash",
        tools=tools,
        timeout_seconds=15,
        **options,
    ))


def test_faux_uses_tool_citation_and_parses_fenced_json(evidence):
    tools, calls = evidence
    output = {"text": "```json\n" + json.dumps(report()) + "\n```"}
    result = run_pi(tools, provider="faux", faux_turns=[TOOL_TURN, output], max_iterations=1)
    assert result == report()
    assert calls == ["synthetic"]


def test_faux_without_final_script_preserves_iteration_limit(evidence):
    tools, _ = evidence
    with pytest.raises(PiAnalysisError, match="已达到 1 轮"):
        run_pi(tools, provider="faux", faux_turns=[TOOL_TURN], max_iterations=1)


def test_faux_keeps_immediate_rejection_of_unobserved_references(evidence):
    tools, _ = evidence
    invented = report({**REFERENCE, "locator": "Unobserved position"})
    with pytest.raises(PiAnalysisError, match="报告含本轮取证未返回的引用位置"):
        run_pi(tools, provider="faux", faux_turns=[
            TOOL_TURN, {"text": json.dumps(invented)}, {"text": json.dumps(report())},
        ])


@pytest.fixture
def simulated_deepseek(tmp_path, monkeypatch):
    """Intercept only the DeepSeek SDK's HTTP calls in the worker process."""
    preload = tmp_path / "simulate-deepseek.mjs"
    preload.write_text(
        """
import { appendFileSync } from "node:fs";

const scripted = JSON.parse(process.env.TEST_PI_DEEPSEEK_TURNS);
const trace = process.env.TEST_PI_DEEPSEEK_TRACE;
let cursor = 0;
globalThis.fetch = async (input, init) => {
  const target = new URL(input.url ?? input);
  if (target.origin !== "https://api.deepseek.com" || target.pathname !== "/chat/completions") {
    throw new Error("Unexpected endpoint in offline test");
  }
  const body = JSON.parse(init?.body ?? await input.text());
  appendFileSync(trace, JSON.stringify(body) + "\\n");
  const turn = scripted[cursor++];
  if (!turn) throw new Error("Unexpected extra model call");
  const toolCalls = turn.tool_calls?.map(({tool, arguments: args}, index) => ({
    index, id: `tool-${cursor}-${index}`, type: "function",
    function: { name: tool, arguments: JSON.stringify(args) },
  }));
  const delta = toolCalls ? { role: "assistant", tool_calls: toolCalls } : { role: "assistant", content: turn.text };
  const finish = toolCalls ? "tool_calls" : "stop";
  const base = { id: "mock-deepseek", object: "chat.completion.chunk", model: body.model, created: 1 };
  const chunks = [
    {...base, choices: [{index: 0, delta, finish_reason: null}]},
    {...base, choices: [{index: 0, delta: {}, finish_reason: finish}]},
  ];
  return new Response(chunks.map((chunk) => `data: ${JSON.stringify(chunk)}\\n\\n`).join("") + "data: [DONE]\\n\\n",
    {headers: {"content-type": "text/event-stream"}});
};
""",
        encoding="utf-8",
    )
    trace = tmp_path / "requests.jsonl"
    monkeypatch.setenv("NODE_OPTIONS", f"--import={preload.as_uri()}")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-test-key")
    monkeypatch.setenv("TEST_PI_DEEPSEEK_TRACE", str(trace))

    def configure(turns) -> Path:
        monkeypatch.setenv("TEST_PI_DEEPSEEK_TURNS", json.dumps(turns))
        return trace

    return configure


def requests_from(trace):
    return [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]


def message_text(message):
    content = message["content"]
    if isinstance(content, str):
        return content
    return "".join(block["text"] for block in content if block["type"] == "text")


@pytest.mark.parametrize("limit", ["tools", "turns"])
def test_budget_triggers_one_tool_free_finalization(evidence, simulated_deepseek, limit):
    tools, calls = evidence
    steps = [{"tool_calls": [TOOL_TURN]}]
    if limit == "tools":
        steps.append({"tool_calls": [TOOL_TURN]})
    steps.append({"text": "Final report follows.\n" + json.dumps(report())})
    trace = simulated_deepseek(steps)
    options = {"max_tool_calls": 1} if limit == "tools" else {"max_iterations": 1}

    assert run_pi(tools, provider="deepseek", **options) == report()
    assert calls == ["synthetic"]
    requests = requests_from(trace)
    assert len(requests) == len(steps)
    final = requests[-1]
    assert not final.get("tools")
    assert "不要再调用工具" in message_text(final["messages"][-1])
    tool_results = [message_text(message) for message in final["messages"] if message["role"] == "tool"]
    assert any(REFERENCE["source_id"] in content for content in tool_results)
    if limit == "tools":
        assert json.loads(tool_results[-1])["budget_exhausted"] is True


@pytest.mark.parametrize("failure", ["contract", "reference"])
def test_json_and_validation_share_two_tool_free_corrections(evidence, simulated_deepseek, failure):
    tools, calls = evidence
    invalid = report()
    if failure == "contract":
        invalid.pop("evidence_gaps")
    else:
        invalid = report({**REFERENCE, "locator": "Unobserved position"})
    trace = simulated_deepseek([
        {"tool_calls": [TOOL_TURN]},
        {"text": "This is not JSON"},
        {"text": json.dumps(invalid)},
        {"text": json.dumps(report())},
    ])
    assert run_pi(tools, provider="deepseek") == report()
    assert calls == ["synthetic"]
    requests = requests_from(trace)
    assert len(requests) == 4
    assert all(not request.get("tools") for request in requests[-2:])
    assert "你的输出不是合法 JSON" in message_text(requests[-2]["messages"][-1])
    feedback = message_text(requests[-1]["messages"][-1])
    assert REFERENCE["source_id"] in feedback and REFERENCE["locator"] in feedback
    error_path = "evidence_gaps" if failure == "contract" else "supporting_factors[0].references[0]"
    assert error_path in feedback


def test_validation_rejects_after_two_corrections(evidence, simulated_deepseek):
    tools, calls = evidence
    invalid = {"text": json.dumps(report({**REFERENCE, "locator": "Unobserved position"}))}
    trace = simulated_deepseek([{"tool_calls": [TOOL_TURN]}, invalid, invalid, invalid])
    with pytest.raises(PiAnalysisError, match="报告含本轮取证未返回的引用位置"):
        run_pi(tools, provider="deepseek")
    assert len(requests_from(trace)) == 4
    assert calls == ["synthetic"]


def test_tool_requests_have_a_hard_limit_after_soft_budget(evidence, simulated_deepseek):
    tools, calls = evidence
    simulated_deepseek([{"tool_calls": [TOOL_TURN] * 6}])
    with pytest.raises(PiAnalysisError, match="工具请求硬上限"):
        run_pi(tools, provider="deepseek", max_tool_calls=1)
    assert calls == ["synthetic"]
