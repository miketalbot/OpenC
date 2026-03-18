import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { requireNodeSqlite } from "../memory/sqlite.js";
import { resolvePhase1CognitiveStorePath } from "./phase1-store.js";
import { Phase2CognitiveContextEngine } from "./phase2.js";

const sqlite = requireNodeSqlite();

describe("Phase 2 cognitive context engine", () => {
  const tempDirs: string[] = [];

  afterEach(async () => {
    while (tempDirs.length > 0) {
      const dir = tempDirs.pop();
      if (dir) {
        await fs.rm(dir, { recursive: true, force: true });
      }
    }
  });

  it("stores semantic metadata and supports semantic search with timeline expansion", async () => {
    const engine = new Phase2CognitiveContextEngine();
    const workspaceDir = await fs.mkdtemp(path.join(os.tmpdir(), "openclaw-phase2-workspace-"));
    tempDirs.push(workspaceDir);
    const sessionFile = path.join(workspaceDir, "session.jsonl");
    await fs.writeFile(sessionFile, "", "utf8");

    const runtimeContext = {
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
    };

    const turn1Messages = [
      { role: "user", content: "We need the red marker for the diagram.", timestamp: 1 },
      { role: "assistant", content: "Okay, I will use the red marker.", timestamp: 2 },
    ] as const;
    const turn2Messages = [
      ...turn1Messages,
      { role: "user", content: "Please remember the red marker choice.", timestamp: 3 },
      { role: "assistant", content: "I have remembered the red marker choice.", timestamp: 4 },
    ] as const;
    const turn3Messages = [
      ...turn2Messages,
      { role: "user", content: "What did we decide before?", timestamp: 5 },
      { role: "assistant", content: "We decided on the red marker for the diagram.", timestamp: 6 },
    ] as const;

    await engine.afterTurn({
      sessionId: "session-1",
      sessionKey: "agent:main:session:1",
      sessionFile,
      messages: turn1Messages as unknown as Parameters<
        Phase2CognitiveContextEngine["afterTurn"]
      >[0]["messages"],
      prePromptMessageCount: 0,
      tokenBudget: 4096,
      runtimeContext,
    });
    await engine.afterTurn({
      sessionId: "session-1",
      sessionKey: "agent:main:session:1",
      sessionFile,
      messages: turn2Messages as unknown as Parameters<
        Phase2CognitiveContextEngine["afterTurn"]
      >[0]["messages"],
      prePromptMessageCount: 2,
      tokenBudget: 4096,
      runtimeContext,
    });
    await engine.afterTurn({
      sessionId: "session-1",
      sessionKey: "agent:main:session:1",
      sessionFile,
      messages: turn3Messages as unknown as Parameters<
        Phase2CognitiveContextEngine["afterTurn"]
      >[0]["messages"],
      prePromptMessageCount: 4,
      tokenBudget: 4096,
      runtimeContext,
    });

    const dbPath = resolvePhase1CognitiveStorePath(workspaceDir);
    const db = new sqlite.DatabaseSync(dbPath, { readOnly: true });
    try {
      const rows = db
        .prepare(
          "SELECT ordinal, entry_id, scope_key, message_role, recorded_at, summary, keywords_json, embedding_json FROM context_entries ORDER BY ordinal ASC",
        )
        .all() as Array<{
        ordinal: number;
        entry_id: string;
        scope_key: string;
        message_role: string;
        recorded_at: number;
        summary: string;
        keywords_json: string;
        embedding_json: string;
      }>;

      expect(rows).toHaveLength(6);
      expect(rows[0]).toMatchObject({
        ordinal: 1,
        scope_key: "agent:main:session:1",
        message_role: "user",
      });
      expect(rows[0]?.summary).toContain("red marker");
      expect(JSON.parse(rows[0]?.keywords_json ?? "[]")).toContain("red");
      expect(JSON.parse(rows[0]?.embedding_json ?? "[]")).toHaveLength(96);
      expect(typeof rows[0]?.recorded_at).toBe("number");
    } finally {
      db.close();
    }

    const searchResult = await engine.searchContext({
      sessionId: "session-1",
      sessionKey: "agent:main:session:1",
      sessionFile,
      query: "remembered choice",
      maxResults: 2,
      expandBefore: 1,
      expandAfter: 1,
      runtimeContext,
    });

    expect(searchResult.scopeKey).toBe("agent:main:session:1");
    expect(searchResult.hits.length).toBeGreaterThan(0);
    expect(searchResult.context.length).toBeGreaterThanOrEqual(3);

    const hit = searchResult.hits[0];
    expect(hit?.entry.summary).toContain("red marker");
    expect(hit?.entry.timeline.turnOrdinal).toBeGreaterThan(0);
    expect(hit?.entry.timeline.recordedAt).toBeGreaterThan(0);
    expect(hit?.entry.beforeEntryId).toBeTruthy();
    expect(hit?.entry.afterEntryId).toBeTruthy();

    const before = searchResult.context.find((entry) => entry.id === hit?.entry.beforeEntryId);
    const after = searchResult.context.find((entry) => entry.id === hit?.entry.afterEntryId);
    expect(before).toBeTruthy();
    expect(after).toBeTruthy();

    const thread = await engine.getThreadContext({
      sessionId: "session-1",
      sessionKey: "agent:main:session:1",
      sessionFile,
      runtimeContext,
    });
    expect(thread.scopeKey).toBe("agent:main:session:1");
    expect(thread.context).toHaveLength(6);
    expect(thread.context[0]?.timeline.ordinal).toBe(1);
    expect(thread.context[5]?.timeline.ordinal).toBe(6);

    const assembled = await engine.assemble({
      sessionId: "session-1",
      sessionKey: "agent:main:session:1",
      messages: turn3Messages as unknown as Parameters<
        Phase2CognitiveContextEngine["assemble"]
      >[0]["messages"],
      tokenBudget: 4096,
      runtimeContext,
    });
    expect(assembled.messages).toBe(turn3Messages);
    expect(assembled.estimatedTokens).toBe(0);
  });

  it("fails soft on empty semantic context stores", async () => {
    const engine = new Phase2CognitiveContextEngine();
    const workspaceDir = await fs.mkdtemp(path.join(os.tmpdir(), "openclaw-phase2-empty-"));
    tempDirs.push(workspaceDir);

    await expect(
      engine.searchContext({
        sessionId: "session-empty",
        sessionKey: "agent:main:session:empty",
        query: "anything",
        runtimeContext: { workspaceDir },
      }),
    ).resolves.toMatchObject({ hits: [], context: [] });

    const assembled = await engine.assemble({
      sessionId: "session-empty",
      messages: [],
    });
    expect(assembled.messages).toEqual([]);
    expect(assembled.estimatedTokens).toBe(0);
  });
});
