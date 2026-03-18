import type { AgentMessage } from "@mariozechner/pi-agent-core";
import { abortEmbeddedPiRun } from "../agents/pi-embedded.js";
import { loadConfig, type OpenClawConfig } from "../config/config.js";
import {
  loadSessionStore,
  resolveSessionStoreEntry,
  resolveStorePath,
} from "../config/sessions.js";
import { callGateway } from "../gateway/call.js";
import {
  isCronSessionKey,
  isSubagentSessionKey,
  resolveAgentIdFromSessionKey,
} from "../routing/session-key.js";
import { defaultRuntime } from "../runtime.js";
import { extractTextFromChatContent } from "../shared/chat-content.js";
import { normalizeDeliveryContext, type DeliveryContext } from "../utils/delivery-context.js";
import { resolveDeepThinkPolicy, resolveDeepThinkPolicyRevision } from "./deep-think-policy.js";
import {
  listSubagentRunsForRequester,
  updateSubagentRun,
  type SubagentRunRecord,
} from "./subagent-registry.js";
import { spawnSubagentDirect } from "./subagent-spawn.js";

const DEEP_THINK_TASK_MAX_CHARS = 8_000;

export type DeepThinkInterruptReason = "superseded" | "canceled";

export type DeepThinkTurnContext = {
  cfg?: OpenClawConfig;
  sessionKey?: string;
  sessionAgentId: string;
  sessionId: string;
  sessionFile: string;
  workspaceDir: string;
  agentDir?: string;
  agentChannel?: string;
  agentAccountId?: string;
  agentTo?: string;
  agentThreadId?: string | number;
  agentGroupId?: string | null;
  agentGroupChannel?: string | null;
  agentGroupSpace?: string | null;
  requesterOrigin?: DeliveryContext;
  runId: string;
  messagesSnapshot: AgentMessage[];
};

function capTaskText(text: string): string {
  const trimmed = text.trim();
  if (trimmed.length <= DEEP_THINK_TASK_MAX_CHARS) {
    return trimmed;
  }
  return `${trimmed.slice(0, DEEP_THINK_TASK_MAX_CHARS)}\n\n[truncated]`;
}

function summarizeTurnMessages(messages: AgentMessage[]): string {
  const recent = messages.slice(-4);
  const lines: string[] = [];
  for (const message of recent) {
    const content = (message as { content?: unknown }).content;
    const text = extractTextFromChatContent(content, {
      normalizeText: (value) => value.replace(/\s+/g, " ").trim(),
      joinWith: " ",
    });
    if (!text) {
      continue;
    }
    const role = typeof message.role === "string" ? message.role : "message";
    lines.push(`${role}: ${capTaskText(text)}`);
  }
  return lines.join("\n");
}

function buildDeepThinkTask(params: {
  policyPrompt?: string;
  messagesSnapshot: AgentMessage[];
  requesterSessionKey: string;
  requesterDisplayKey: string;
}): string {
  const summary = summarizeTurnMessages(params.messagesSnapshot);
  return [
    "## Deep Think",
    "This is an internal background reasoning pass.",
    "Do not send a user-facing reply.",
    "Do not change prompt assembly, memory, or channel state.",
    "Capture hidden assumptions, unresolved risks, and useful follow-up work.",
    params.policyPrompt ? `Policy prompt: ${params.policyPrompt}` : undefined,
    `Requester session: ${params.requesterSessionKey}`,
    `Requester display key: ${params.requesterDisplayKey}`,
    summary ? `Recent turn context:\n${summary}` : undefined,
  ]
    .filter((line): line is string => Boolean(line))
    .join("\n\n");
}

function isVisibleDeepThinkRun(entry: SubagentRunRecord): boolean {
  return entry.deepThinkState !== undefined || entry.suppressAnnounceReason === "deep-think";
}

function resolveDeepThinkChildSessionId(childSessionKey: string): string | undefined {
  const key = childSessionKey.trim();
  if (!key) {
    return undefined;
  }
  try {
    const cfg = loadConfig();
    const agentId = resolveAgentIdFromSessionKey(key);
    const storePath = resolveStorePath(cfg.session?.store, { agentId });
    const store = loadSessionStore(storePath);
    const resolved = resolveSessionStoreEntry({ store, sessionKey: key }).existing;
    return resolved?.sessionId?.trim() || key;
  } catch {
    return key;
  }
}

export function countRunningDeepThinkRunsForRequester(requesterSessionKey: string): number {
  const key = requesterSessionKey.trim();
  if (!key) {
    return 0;
  }
  return listSubagentRunsForRequester(key, { includeDeepThink: true }).filter(
    (entry) => isVisibleDeepThinkRun(entry) && entry.deepThinkState === "running",
  ).length;
}

export function interruptDeepThinkJobsForRequester(params: {
  requesterSessionKey: string;
  reason: DeepThinkInterruptReason;
  deleteSession?: (childSessionKey: string) => Promise<void> | void;
  abortRun?: (sessionId: string) => boolean;
  resolveSessionId?: (childSessionKey: string) => string | undefined;
}): number {
  const requesterSessionKey = params.requesterSessionKey.trim();
  if (!requesterSessionKey) {
    return 0;
  }

  const matching = listSubagentRunsForRequester(requesterSessionKey, {
    includeDeepThink: true,
  }).filter((entry) => isVisibleDeepThinkRun(entry) && entry.deepThinkState === "running");
  if (matching.length === 0) {
    return 0;
  }

  const now = Date.now();
  let updated = 0;
  for (const entry of matching) {
    const terminalState = params.reason === "superseded" ? "superseded" : "canceled";
    const changed = updateSubagentRun(entry.runId, (current) => {
      let mutated = false;
      if (current.deepThinkState !== terminalState) {
        current.deepThinkState = terminalState;
        mutated = true;
      }
      if (current.endedAt !== now) {
        current.endedAt = now;
        mutated = true;
      }
      if (current.cleanupHandled !== true) {
        current.cleanupHandled = true;
        mutated = true;
      }
      if (current.cleanupCompletedAt !== now) {
        current.cleanupCompletedAt = now;
        mutated = true;
      }
      if (current.suppressAnnounceReason !== "deep-think") {
        current.suppressAnnounceReason = "deep-think";
        mutated = true;
      }
      if (!current.outcome || current.outcome.status !== "error") {
        current.outcome = {
          status: "error",
          error: params.reason === "superseded" ? "superseded by newer live turn" : "canceled",
        };
        mutated = true;
      }
      if (!mutated) {
        return false;
      }
      return true;
    });
    if (!changed) {
      continue;
    }
    updated += 1;
    const abortRun = params.abortRun ?? abortEmbeddedPiRun;
    const sessionId =
      params.resolveSessionId?.(entry.childSessionKey) ??
      resolveDeepThinkChildSessionId(entry.childSessionKey);
    if (sessionId) {
      try {
        abortRun(sessionId);
      } catch {
        // Best-effort cleanup only.
      }
    }
    const deleteSession =
      params.deleteSession ??
      ((childSessionKey: string) =>
        callGateway({
          method: "sessions.delete",
          params: {
            key: childSessionKey,
            deleteTranscript: true,
            emitLifecycleHooks: false,
          },
          timeoutMs: 10_000,
        }));
    void Promise.resolve(deleteSession(entry.childSessionKey)).catch(() => {
      // Best-effort cleanup only.
    });
  }
  return updated;
}

export async function maybeScheduleDeepThinkJob(
  params: DeepThinkTurnContext & {
    spawnSubagent?: typeof spawnSubagentDirect;
  },
): Promise<boolean> {
  if (!params.sessionKey) {
    return false;
  }
  if (isSubagentSessionKey(params.sessionKey) || isCronSessionKey(params.sessionKey)) {
    return false;
  }

  const policy = resolveDeepThinkPolicy({
    cfg: params.cfg,
    agentId: params.sessionAgentId,
  });
  if (!policy.enabled) {
    return false;
  }
  if (countRunningDeepThinkRunsForRequester(params.sessionKey) >= policy.maxConcurrent) {
    return false;
  }

  const requesterOrigin = normalizeDeliveryContext(params.requesterOrigin);
  const requesterDisplayKey = params.sessionKey;
  const requesterSessionKey = params.sessionKey;
  const task = buildDeepThinkTask({
    policyPrompt: policy.prompt,
    messagesSnapshot: params.messagesSnapshot,
    requesterSessionKey,
    requesterDisplayKey,
  });

  try {
    const spawnSubagent = params.spawnSubagent ?? spawnSubagentDirect;
    const result = await spawnSubagent(
      {
        task,
        label: "deep-think",
        agentId: params.sessionAgentId,
        mode: "run",
        cleanup: "keep",
        thinking: "off",
        runTimeoutSeconds:
          params.cfg?.agents?.defaults?.subagents?.runTimeoutSeconds ??
          params.cfg?.agents?.defaults?.timeoutSeconds ??
          0,
        deepThink: {
          requesterSessionKey,
          configRevision: resolveDeepThinkPolicyRevision(policy),
          policyVersion: policy.policyVersion,
          prompt: policy.prompt,
        },
      },
      {
        agentSessionKey: params.sessionKey,
        agentChannel: params.agentChannel,
        agentAccountId: params.agentAccountId,
        agentTo: params.agentTo,
        agentThreadId: params.agentThreadId,
        agentGroupId: params.agentGroupId,
        agentGroupChannel: params.agentGroupChannel,
        agentGroupSpace: params.agentGroupSpace,
        requesterAgentIdOverride: params.sessionAgentId,
        workspaceDir: params.workspaceDir,
      },
    );
    if (result.status !== "accepted") {
      return false;
    }
    defaultRuntime.log(
      `[info] scheduled deep-think run for requester=${requesterOrigin?.channel ?? "session"}:${requesterSessionKey} runId=${result.runId ?? "n/a"} child=${result.childSessionKey ?? "n/a"}`,
    );
    return true;
  } catch (err) {
    defaultRuntime.log(`[warn] deep-think scheduling failed: ${String(err)}`);
    return false;
  }
}
