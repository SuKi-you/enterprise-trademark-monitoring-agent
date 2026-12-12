import { createInterface } from "node:readline";
import { createModels, fauxAssistantMessage, fauxProvider, fauxToolCall } from "@earendil-works/pi-ai";
import { deepseekProvider } from "@earendil-works/pi-ai/providers/deepseek";
import { IterationLimitError, ModelResponseError, runAnalysis } from "./agent.mjs";

const input = createInterface({ input: process.stdin, crlfDelay: Infinity });
const lines = input[Symbol.asyncIterator]();
const send = (event) => process.stdout.write(JSON.stringify(event) + "\n");

async function receive() {
  const line = await lines.next();
  if (line.done) throw new Error("Host disconnected");
  return JSON.parse(line.value);
}

function diagnosticText(message) {
  const key = process.env.DEEPSEEK_API_KEY?.trim();
  const redacted = key ? message.replaceAll(key, "[已隐藏]") : message;
  return redacted.replace(/\bsk-[\w-]+/g, "[已隐藏]").slice(0, 1000);
}

async function selectModel(request) {
  if (request.provider === "deepseek") {
    const models = createModels();
    models.setProvider(deepseekProvider());
    const model = models.getModel("deepseek", request.model);
    if (!model) throw new Error("Unknown DeepSeek model");
    return { models, model };
  }
  if (request.provider !== "faux") {
    const { builtinModels } = await import("@earendil-works/pi-ai/providers/all");
    const models = builtinModels();
    const model = models.getModel(request.provider, request.model);
    if (!model) throw new Error("Unknown model");
    return { models, model };
  }
  // The official in-memory provider executes a scripted conversation with real Pi tool dispatch.
  const faux = fauxProvider({ models: [{ id: request.model }] });
  faux.setResponses(request.fauxTurns.map((step) =>
    typeof step.text === "string"
      ? fauxAssistantMessage(step.text)
      : fauxAssistantMessage(fauxToolCall(step.tool, step.arguments), { stopReason: "toolUse" })
  ));
  const models = createModels();
  models.setProvider(faux.provider);
  return { models, model: faux.getModel(), canFinalize: () => faux.getPendingResponseCount() > 0 };
}

function hostTool(definition, onBudgetExhausted) {
  return {
    ...definition,
    label: definition.name,
    execute: async (id, args) => {
      send({ type: "tool", id, name: definition.name, args });
      const reply = await receive();
      if (reply.id !== id || reply.error) throw new Error("Requested evidence is unavailable");
      if (reply.budget_exhausted) onBudgetExhausted();
      return { content: [{ type: "text", text: JSON.stringify(reply.result) }], details: {} };
    },
  };
}

async function validateReport(report, canCorrect) {
  send({ type: "report", report, can_correct: canCorrect });
  const reply = await receive();
  if (reply.type === "report_accepted") return;
  if (reply.type === "validation_error" && typeof reply.errors === "string") return reply.errors;
  throw new Error("Unexpected validation reply from host");
}

try {
  const request = await receive();
  const configured = await selectModel(request);
  let budgetExhausted = false;
  await runAnalysis({
    ...configured,
    systemPrompt: request.systemPrompt,
    userPrompt: request.userPrompt,
    tools: request.tools.map((definition) => hostTool(definition, () => { budgetExhausted = true; })),
    maxIterations: request.maxIterations,
    maxToolCalls: request.maxToolCalls,
    maxReportCorrections: request.maxReportCorrections,
    toolBudgetExhausted: () => budgetExhausted,
    validateReport,
    onToolError: (name, detail) => send({ type: "tool_error", name, detail: diagnosticText(detail) }),
  });
} catch (error) {
  let code = "pi_runtime";
  if (error instanceof IterationLimitError) code = "iteration_limit";
  else if (error instanceof ModelResponseError) code = "model_response";
  else if (error instanceof SyntaxError) code = "invalid_json";
  const message = error instanceof Error ? error.message : String(error);
  send({ type: "error", code, detail: diagnosticText(message) });
} finally {
  input.close();
  process.stdin.pause();
}
