import { Agent } from "@earendil-works/pi-agent-core";

export class IterationLimitError extends Error {}
export class ModelResponseError extends Error {}

export function parseReportJson(text) {
  try {
    return JSON.parse(text);
  } catch (directError) {
    for (const match of text.matchAll(/```(?:json)?\s*([\s\S]*?)```/gi)) {
      try {
        return JSON.parse(match[1]);
      } catch {
        // Try the next complete block or the outer object below.
      }
    }
    const start = text.indexOf("{");
    const end = text.lastIndexOf("}");
    if (start >= 0 && end > start) {
      return JSON.parse(text.slice(start, end + 1));
    }
    throw directError;
  }
}

function reportText(agent) {
  const last = agent.state.messages.at(-1);
  if (last?.role === "assistant" && (last.stopReason === "error" || last.stopReason === "aborted")) {
    const detail = last.errorMessage ?? agent.state.errorMessage ?? "No provider error message";
    throw new ModelResponseError(`${last.stopReason}: ${detail}`);
  }
  if (last?.role !== "assistant" || !["stop", "length"].includes(last.stopReason)) {
    throw new Error("Analysis ended without a complete assistant report");
  }
  return last.content.filter((block) => block.type === "text").map((block) => block.text).join("");
}

const FINALIZE_REPORT = "不要再调用工具。用已有材料直接输出符合 AnalysisReport 结构的纯 JSON 对象，未查清事项写入 evidence_gaps。";

/** Keep evidence and draft revisions in one Pi transcript. */
export async function runAnalysis({
  systemPrompt, userPrompt, models, model, tools, maxIterations, maxToolCalls, onToolError,
  toolBudgetExhausted, canFinalize, maxReportCorrections = 0, validateReport,
}) {
  if (typeof systemPrompt !== "string" || typeof userPrompt !== "string") {
    throw new TypeError("Pi expects separate system and user strings");
  }
  if (!Number.isSafeInteger(maxIterations) || maxIterations < 1) {
    throw new RangeError("maxIterations must be a positive, safe integer");
  }
  let turns = 0;
  let finalizing = false;
  // The installed DeepSeek Flash catalog supports low and excludes medium.
  const thinkingLevel = model.provider === "deepseek" ? "low" : "off";
  const agent = new Agent({
    initialState: { systemPrompt, model, tools, thinkingLevel },
    streamFn: models.streamSimple.bind(models),
    toolExecution: "sequential",
    finishTurn: () => {
      if (finalizing || ++turns >= maxIterations || toolBudgetExhausted?.()) {
        return { action: "end" };
      }
    },
  });
  async function promptWithoutTools(instruction) {
    finalizing = true;
    agent.state.tools = [];
    await agent.prompt(`${instruction}\n${FINALIZE_REPORT}`);
  }

  agent.subscribe((event) => {
    if (event.type === "tool_execution_end" && event.isError) {
      const details = event.result.content.filter((block) => block.type === "text").map((block) => block.text);
      onToolError?.(event.toolName, details.join("\n"));
    }
  });
  // Pi constructs the native user message (including timestamp and text content).
  await agent.prompt(userPrompt);
  const last = agent.state.messages.at(-1);
  const atToolBoundary = last?.role === "toolResult" || last?.stopReason === "toolUse";
  if (atToolBoundary && (turns >= maxIterations || toolBudgetExhausted?.())) {
    if (canFinalize?.() === false) {
      throw new IterationLimitError("Reached the analysis budget with no scripted final response");
    }
    const reason = toolBudgetExhausted?.()
      ? `取证工具调用已达 ${maxToolCalls} 次上限。`
      : `取证轮次已达 ${maxIterations} 轮上限。`;
    await promptWithoutTools(reason);
  }

  for (let attempt = 0; ; attempt += 1) {
    const text = reportText(agent);
    const canCorrect = attempt < maxReportCorrections;
    let candidate;
    try {
      candidate = parseReportJson(text);
    } catch (error) {
      if (!canCorrect) throw error;
      await promptWithoutTools("你的输出不是合法 JSON，请检查 JSON 语法和字段结构。");
      continue;
    }
    const validationError = await validateReport?.(candidate, canCorrect);
    if (validationError === undefined) return candidate;
    if (!canCorrect) throw new Error("Report validation exhausted the correction budget");
    await promptWithoutTools(
      `请按以下校验结果修正上一份报告。找不到可核原文出处的陈述请移入 evidence_gaps，不得编造引用。\n${validationError}`
    );
  }
}
