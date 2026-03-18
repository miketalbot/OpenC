import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { requireNodeSqlite } from "../memory/sqlite.js";
import { resolvePhase1CognitiveStorePath } from "./phase1-store.js";
import { Phase1CognitiveContextEngine } from "./phase1.js";
import type { ContextEngine } from "./types.js";

const sqlite = requireNodeSqlite();

describe("Phase 1 cognitive context engine", () => {
  const tempDirs: string[] = [];

  afterEach(async () => {
    while (tempDirs.length > 0) {
      const dir = tempDirs.pop();
      if (dir) {
        await fs.rm(dir, { recursive: true, force: true });
      }
    }
  });

  it("writes a turn snapshot without changing legacy pass-through behavior", async () => {
    const engine: ContextEngine = new Phase1CognitiveContextEngine();
    const workspaceDir = await fs.mkdtemp(path.join(os.tmpdir(), "openclaw-phase1-workspace-"));
    tempDirs.push(workspaceDir);
    const sessionFile = path.join(workspaceDir, "session.jsonl");
    await fs.writeFile(sessionFile, "", "utf8");

    const messages = [
      { role: "user", content: "hello", timestamp: 1 },
      { role: "assistant", content: "world", timestamp: 2 },
    ] as Parameters<NonNullable<ContextEngine["afterTurn"]>>[0]["messages"];

    const assembled = await engine.assemble({
      sessionId: "session-1",
      sessionKey: "agent:main:session:1",
      messages,
    });
    expect(assembled.messages).toBe(messages);
    expect(assembled.estimatedTokens).toBe(0);

    await engine.afterTurn?.({
      sessionId: "session-1",
      sessionKey: "agent:main:session:1",
      sessionFile,
      messages,
      prePromptMessageCount: 1,
      tokenBudget: 4096,
      runtimeContext: {
        workspaceDir,
        agentDir: "/tmp/openclaw-agent",
        messageChannel: "discord",
        messageProvider: "discord",
        agentAccountId: "acct-1",
        authProfileId: "profile-1",
        provider: "openai",
        model: "gpt-test",
        trigger: "user",
        senderIsOwner: true,
      },
    });

    await engine.dispose?.();

    const dbPath = resolvePhase1CognitiveStorePath(workspaceDir);
    const db = new sqlite.DatabaseSync(dbPath, { readOnly: true });
    try {
      const sessionRow = db
        .prepare(
          "SELECT session_id, session_key, session_file, workspace_dir, agent_dir, first_seen_at, last_seen_at FROM sessions WHERE session_id = ?",
        )
        .get("session-1") as
        | {
            session_id: string;
            session_key: string | null;
            session_file: string;
            workspace_dir: string;
            agent_dir: string | null;
            first_seen_at: number;
            last_seen_at: number;
          }
        | undefined;
      expect(sessionRow).toMatchObject({
        session_id: "session-1",
        session_key: "agent:main:session:1",
        session_file: sessionFile,
        workspace_dir: workspaceDir,
        agent_dir: "/tmp/openclaw-agent",
      });

      const turnRow = db
        .prepare(
          "SELECT context_engine_id, context_engine_version, pre_prompt_message_count, message_count, is_heartbeat, token_budget, trigger, provider, model, message_channel, message_provider, agent_account_id, auth_profile_id, sender_is_owner, runtime_snapshot_json, message_summary_json, messages_json FROM turns WHERE session_id = ?",
        )
        .get("session-1") as
        | {
            context_engine_id: string;
            context_engine_version: string | null;
            pre_prompt_message_count: number;
            message_count: number;
            is_heartbeat: number;
            token_budget: number | null;
            trigger: string | null;
            provider: string | null;
            model: string | null;
            message_channel: string | null;
            message_provider: string | null;
            agent_account_id: string | null;
            auth_profile_id: string | null;
            sender_is_owner: number | null;
            runtime_snapshot_json: string;
            message_summary_json: string;
            messages_json: string;
          }
        | undefined;
      expect(turnRow).toMatchObject({
        context_engine_id: "cognitive-phase1",
        context_engine_version: "0.1.0",
        pre_prompt_message_count: 1,
        message_count: 2,
        is_heartbeat: 0,
        token_budget: 4096,
        trigger: "user",
        provider: "openai",
        model: "gpt-test",
        message_channel: "discord",
        message_provider: "discord",
        agent_account_id: "acct-1",
        auth_profile_id: "profile-1",
        sender_is_owner: 1,
      });

      expect(JSON.parse(turnRow?.runtime_snapshot_json ?? "{}")).toMatchObject({
        workspaceDir,
        agentDir: "/tmp/openclaw-agent",
        messageChannel: "discord",
        messageProvider: "discord",
        agentAccountId: "acct-1",
        authProfileId: "profile-1",
        provider: "openai",
        model: "gpt-test",
        trigger: "user",
        senderIsOwner: true,
      });
      expect(JSON.parse(turnRow?.message_summary_json ?? "{}")).toMatchObject({
        totalMessages: 2,
        roleCounts: { assistant: 1, user: 1 },
        totalTextChars: 10,
        totalImageBlocks: 0,
        maxMessageTextChars: 5,
      });
      expect(JSON.parse(turnRow?.messages_json ?? "[]")).toHaveLength(2);
    } finally {
      db.close();
    }
  });
});
