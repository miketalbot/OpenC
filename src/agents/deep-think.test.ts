import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { captureEnv } from "../test-utils/env.js";

const spawnSubagentDirectMock = vi.fn(async () => ({
  status: "accepted" as const,
  childSessionKey: "agent:main:subagent:deep-think",
  runId: "run-deep-think",
  mode: "run" as const,
}));

const deleteSessionMock = vi.fn(async () => undefined);
const abortRunMock = vi.fn(() => true);
const resolveSessionIdMock = vi.fn(() => "session-deep-think");

import { isDeepThinkTerminalState, transitionDeepThinkState } from "./deep-think-policy.js";
import { maybeScheduleDeepThinkJob, interruptDeepThinkJobsForRequester } from "./deep-think.js";
import {
  addSubagentRunForTests,
  listSubagentRunsForRequester,
  resetSubagentRegistryForTests,
} from "./subagent-registry.js";

describe("deep-think orchestration", () => {
  const envSnapshot = captureEnv(["OPENCLAW_STATE_DIR"]);
  let tempStateDir: string | null = null;

  beforeEach(async () => {
    spawnSubagentDirectMock.mockClear();
    deleteSessionMock.mockClear();
    abortRunMock.mockClear();
    resolveSessionIdMock.mockClear();
    tempStateDir = await fs.mkdtemp(path.join(os.tmpdir(), "openclaw-deep-think-"));
    process.env.OPENCLAW_STATE_DIR = tempStateDir;
    resetSubagentRegistryForTests({ persist: false });
  });

  afterEach(async () => {
    resetSubagentRegistryForTests({ persist: false });
    if (tempStateDir) {
      await fs.rm(tempStateDir, { recursive: true, force: true });
      tempStateDir = null;
    }
    envSnapshot.restore();
  });

  it("schedules deep-think for top-level sessions and passes semantic task metadata", async () => {
    const scheduled = await maybeScheduleDeepThinkJob({
      cfg: {
        agents: {
          defaults: {
            subagents: {
              deepThink: {
                enabled: true,
                prompt: "surface missing follow-up risks",
                maxConcurrent: 1,
              },
            },
          },
        },
      },
      sessionKey: "agent:main:main",
      sessionAgentId: "main",
      sessionId: "session-1",
      sessionFile: "/tmp/session.json",
      workspaceDir: "/tmp/workspace",
      agentDir: "/tmp/agent",
      agentChannel: "discord",
      agentAccountId: "acct-1",
      agentTo: "channel-1",
      agentThreadId: "thread-1",
      agentGroupId: "group-1",
      agentGroupChannel: "general",
      agentGroupSpace: "space-1",
      runId: "run-live",
      messagesSnapshot: [
        { role: "user", content: "Should we ship this?" },
        { role: "assistant", content: "Yes, but let's verify the fallback path." },
      ] as never[],
      spawnSubagent: spawnSubagentDirectMock,
    });

    expect(scheduled).toBe(true);
    expect(spawnSubagentDirectMock).toHaveBeenCalledTimes(1);
    const [spawnParams, spawnCtx] = spawnSubagentDirectMock.mock.calls[0] ?? [];
    expect(spawnParams).toMatchObject({
      agentId: "main",
      label: "deep-think",
      cleanup: "keep",
      thinking: "off",
      deepThink: {
        requesterSessionKey: "agent:main:main",
        policyVersion: 1,
        prompt: "surface missing follow-up risks",
      },
    });
    expect(String(spawnParams.task)).toContain("background reasoning pass");
    expect(String(spawnParams.task)).toContain("Should we ship this?");
    expect(spawnCtx).toMatchObject({
      agentSessionKey: "agent:main:main",
      requesterAgentIdOverride: "main",
      workspaceDir: "/tmp/workspace",
    });
  });

  it("follows the deep-think state machine for schedule, interrupt, and terminal states", () => {
    expect(transitionDeepThinkState(undefined, { type: "schedule" })).toBe("running");
    expect(transitionDeepThinkState("idle", { type: "start" })).toBe("running");
    expect(transitionDeepThinkState("running", { type: "supersede" })).toBe("superseded");
    expect(transitionDeepThinkState("running", { type: "cancel" })).toBe("canceled");
    expect(transitionDeepThinkState("running", { type: "complete" })).toBe("completed");
    expect(transitionDeepThinkState("running", { type: "fail" })).toBe("failed");
    expect(isDeepThinkTerminalState("superseded")).toBe(true);
    expect(isDeepThinkTerminalState("running")).toBe(false);
  });

  it("keeps deep-think jobs hidden from normal listings while preserving terminal state", async () => {
    addSubagentRunForTests({
      runId: "run-deep-think",
      childSessionKey: "agent:main:subagent:deep-think",
      controllerSessionKey: "agent:main:main",
      requesterSessionKey: "agent:main:main",
      requesterDisplayKey: "main",
      task: "deep-think",
      cleanup: "keep",
      createdAt: Date.now() - 10,
      startedAt: Date.now() - 9,
      deepThinkState: "running",
      deepThinkRequesterSessionKey: "agent:main:main",
      deepThinkConfigRevision: "rev-1",
      deepThinkPrompt: "surface missing follow-up risks",
      deepThinkPolicyVersion: 1,
      suppressAnnounceReason: "deep-think",
    });

    const interrupted = interruptDeepThinkJobsForRequester({
      requesterSessionKey: "agent:main:main",
      reason: "superseded",
      deleteSession: deleteSessionMock,
    });

    expect(interrupted).toBe(1);
    expect(deleteSessionMock).toHaveBeenCalledWith("agent:main:subagent:deep-think");
    expect(listSubagentRunsForRequester("agent:main:main")).toHaveLength(0);

    const visible = listSubagentRunsForRequester("agent:main:main", {
      includeDeepThink: true,
    });
    expect(visible).toHaveLength(1);
    expect(visible[0]).toMatchObject({
      deepThinkState: "superseded",
      cleanupHandled: true,
      suppressAnnounceReason: "deep-think",
    });
    expect(typeof visible[0]?.cleanupCompletedAt).toBe("number");
  });

  it("aborts the underlying embedded run before deep-think cleanup", async () => {
    addSubagentRunForTests({
      runId: "run-deep-think",
      childSessionKey: "agent:main:subagent:deep-think",
      controllerSessionKey: "agent:main:main",
      requesterSessionKey: "agent:main:main",
      requesterDisplayKey: "main",
      task: "deep-think",
      cleanup: "keep",
      createdAt: Date.now() - 10,
      startedAt: Date.now() - 9,
      deepThinkState: "running",
      deepThinkRequesterSessionKey: "agent:main:main",
      deepThinkConfigRevision: "rev-1",
      deepThinkPrompt: "surface missing follow-up risks",
      deepThinkPolicyVersion: 1,
      suppressAnnounceReason: "deep-think",
    });

    const interrupted = interruptDeepThinkJobsForRequester({
      requesterSessionKey: "agent:main:main",
      reason: "canceled",
      abortRun: abortRunMock,
      resolveSessionId: resolveSessionIdMock,
      deleteSession: deleteSessionMock,
    });

    expect(interrupted).toBe(1);
    expect(resolveSessionIdMock).toHaveBeenCalledWith("agent:main:subagent:deep-think");
    expect(abortRunMock).toHaveBeenCalledWith("session-deep-think");
    expect(deleteSessionMock).toHaveBeenCalledWith("agent:main:subagent:deep-think");
  });
});
