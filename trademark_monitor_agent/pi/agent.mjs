import { Agent } from "@earendil-works/pi-agent-core";

export class IterationLimitError extends Error {}
export class ModelResponseError extends Error {}

/** One case, one Pi agent. The caller receives only the parsed terminal report. */
export async function runAnalysis({ systemPrompt, userPrompt, models, model, tools, maxIterations, onToolError }) {
  if (typeof systemPrompt !== "string" || typeof userPrompt !== "string") {
    throw new TypeError("Pi expects separate system and user strings");
  }
  if (!Number.isSafeInteger(maxIterations) || maxIterations < 1) {
    throw new RangeError("maxIterations must be a positive, safe integer");
  }
  let turns = 0;
  const agent = new Agent({
    initialState: { systemPrompt, model, tools, thinkingLevel: "off" },
    streamFn: models.streamSimple.bind(models),
    toolExecution: "sequential",
    finishTurn: () => (++turns >= maxIterations ? { action: "end" } : undefined),
  });
  agent.subscribe((event) => {
    if (event.type === "tool_execution_end" && event.isError) {
      const details = event.result.content.filter((block) => block.type === "text").map((block) => block.text);
      onToolError?.(event.toolName, details.join("\n"));
    }
  });
  // Pi constructs the native user message (including timestamp and text content).
  await agent.prompt(userPrompt);
  const last = agent.state.messages.at(-1);
  if (last?.role === "assistant" && (last.stopReason === "error" || last.stopReason === "aborted")) {
    const detail = last.errorMessage ?? agent.state.errorMessage ?? "No provider error message";
    throw new ModelResponseError(`${last.stopReason}: ${detail}`);
  }
  if (last?.role !== "assistant" || last.stopReason !== "stop") {
    if (turns >= maxIterations && (last?.role === "toolResult" || last?.stopReason === "toolUse")) {
      throw new IterationLimitError("Reached the maximum number of model turns");
    }
    throw new Error("Analysis ended without a complete assistant report");
  }
  const text = last.content.filter((block) => block.type === "text").map((block) => block.text).join("");
  return JSON.parse(text);
}
