import type { OpenClawConfig } from "../config/config.js";
import { hashText } from "../memory/internal.js";
import { resolveAgentConfig } from "./agent-scope.js";
import { DEEP_THINK_JOB_STATES, type DeepThinkJobState } from "./subagent-registry.types.js";

export type DeepThinkPolicy = {
  enabled: boolean;
  maxConcurrent: number;
  prompt?: string;
  policyVersion: number;
};

export type DeepThinkStateEvent =
  | { type: "schedule" }
  | { type: "start" }
  | { type: "complete" }
  | { type: "fail" }
  | { type: "supersede" }
  | { type: "cancel" };

function normalizePositiveInt(value: unknown, fallback: number): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) {
    return fallback;
  }
  return Math.max(1, Math.floor(value));
}

function readDeepThinkConfig(source: unknown): {
  enabled?: boolean;
  prompt?: string;
  maxConcurrent?: number;
} {
  if (!source || typeof source !== "object") {
    return {};
  }
  const typed = source as {
    enabled?: unknown;
    prompt?: unknown;
    maxConcurrent?: unknown;
  };
  return {
    enabled: typeof typed.enabled === "boolean" ? typed.enabled : undefined,
    prompt: typeof typed.prompt === "string" ? typed.prompt.trim() || undefined : undefined,
    maxConcurrent: normalizePositiveInt(typed.maxConcurrent, 0) || undefined,
  };
}

export function resolveDeepThinkPolicy(params: {
  cfg?: OpenClawConfig;
  agentId?: string;
}): DeepThinkPolicy {
  const defaults = readDeepThinkConfig(params.cfg?.agents?.defaults?.subagents?.deepThink);
  const agent = params.agentId
    ? readDeepThinkConfig(
        resolveAgentConfig(params.cfg ?? {}, params.agentId)?.subagents?.deepThink,
      )
    : {};
  const enabled = agent.enabled ?? defaults.enabled ?? false;
  const maxConcurrent = Math.max(1, agent.maxConcurrent ?? defaults.maxConcurrent ?? 1);
  const prompt = agent.prompt ?? defaults.prompt;
  const policyVersion = 1;
  return { enabled, maxConcurrent, prompt, policyVersion };
}

export function resolveDeepThinkPolicyRevision(policy: DeepThinkPolicy): string {
  return hashText(JSON.stringify(policy));
}

export function isDeepThinkTerminalState(state?: DeepThinkJobState): boolean {
  return (
    state === "superseded" || state === "canceled" || state === "completed" || state === "failed"
  );
}

export function transitionDeepThinkState(
  current: DeepThinkJobState | undefined,
  event: DeepThinkStateEvent,
): DeepThinkJobState {
  if (!current || current === "idle") {
    if (event.type === "schedule" || event.type === "start") {
      return "running";
    }
    if (event.type === "cancel") {
      return "canceled";
    }
    return "idle";
  }

  if (current === "running") {
    if (event.type === "complete") {
      return "completed";
    }
    if (event.type === "fail") {
      return "failed";
    }
    if (event.type === "supersede") {
      return "superseded";
    }
    if (event.type === "cancel") {
      return "canceled";
    }
    return current;
  }

  if (DEEP_THINK_JOB_STATES.includes(current)) {
    return current;
  }

  return current;
}
