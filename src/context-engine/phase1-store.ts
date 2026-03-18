import fs from "node:fs/promises";
import path from "node:path";
import type { DatabaseSync } from "node:sqlite";
import type { AgentMessage } from "@mariozechner/pi-agent-core";
import { requireNodeSqlite } from "../memory/sqlite.js";
import { resolveUserPath } from "../utils.js";
import type { ContextEngineInfo } from "./types.js";
import type {
  Phase1ContextStore,
  Phase1LiveTurnContext,
  Phase1MessageSummary,
  Phase1RuntimeSnapshot,
  Phase1TurnRecord,
} from "./types.js";

type SQLiteModule = typeof import("node:sqlite");

export function resolvePhase1CognitiveStorePath(workspaceDir: string): string {
  return path.join(
    path.resolve(resolveUserPath(workspaceDir)),
    ".openclaw",
    "context-engine",
    "phase1.sqlite",
  );
}

export function summarizePhase1Messages(messages: AgentMessage[]): Phase1MessageSummary {
  const roleCounts = new Map<string, number>();
  let totalTextChars = 0;
  let totalImageBlocks = 0;
  let maxMessageTextChars = 0;

  for (const message of messages) {
    const role =
      typeof message.role === "string" && message.role.trim() ? message.role.trim() : "unknown";
    roleCounts.set(role, (roleCounts.get(role) ?? 0) + 1);

    const content = (message as { content?: unknown }).content;
    let messageTextChars = 0;
    if (typeof content === "string") {
      messageTextChars = content.length;
    } else if (Array.isArray(content)) {
      for (const block of content) {
        if (!block || typeof block !== "object") {
          continue;
        }
        const typedBlock = block as { type?: unknown; text?: unknown };
        if (typedBlock.type === "image") {
          totalImageBlocks += 1;
          continue;
        }
        if (typeof typedBlock.text === "string") {
          messageTextChars += typedBlock.text.length;
        }
      }
    }

    totalTextChars += messageTextChars;
    if (messageTextChars > maxMessageTextChars) {
      maxMessageTextChars = messageTextChars;
    }
  }

  return {
    totalMessages: messages.length,
    roleCounts: Object.fromEntries(
      [...roleCounts.entries()].toSorted(([a], [b]) => a.localeCompare(b)),
    ),
    totalTextChars,
    totalImageBlocks,
    maxMessageTextChars,
  };
}

function readString(value: unknown): string | undefined {
  if (typeof value !== "string") {
    return undefined;
  }
  const trimmed = value.trim();
  return trimmed || undefined;
}

function readBoolean(value: unknown): boolean | undefined {
  return typeof value === "boolean" ? value : undefined;
}

function buildRuntimeSnapshot(
  runtimeContext: Phase1LiveTurnContext["runtimeContext"],
): Phase1RuntimeSnapshot {
  if (!runtimeContext || typeof runtimeContext !== "object") {
    return {};
  }
  const record = runtimeContext as Record<string, unknown>;
  return {
    workspaceDir: readString(record.workspaceDir),
    agentDir: readString(record.agentDir),
    messageChannel: readString(record.messageChannel),
    messageProvider: readString(record.messageProvider),
    agentAccountId: readString(record.agentAccountId),
    authProfileId: readString(record.authProfileId),
    provider: readString(record.provider),
    model: readString(record.model),
    thinkLevel: readString(record.thinkLevel),
    reasoningLevel: readString(record.reasoningLevel),
    trigger: readString(record.trigger),
    senderIsOwner: readBoolean(record.senderIsOwner),
  };
}

function safeJsonStringify(value: unknown): string {
  try {
    const json = JSON.stringify(value);
    return json ?? "null";
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return JSON.stringify({ error: "serialization_failed", message });
  }
}

export function buildPhase1TurnRecord(
  params: Phase1LiveTurnContext & {
    contextEngine: ContextEngineInfo;
  },
): Phase1TurnRecord {
  const runtimeSnapshot = buildRuntimeSnapshot(params.runtimeContext);
  const workspaceDir =
    runtimeSnapshot.workspaceDir ?? path.dirname(resolveUserPath(params.sessionFile));
  const agentDir = runtimeSnapshot.agentDir;
  const normalizedWorkspaceDir = path.resolve(resolveUserPath(workspaceDir));
  const normalizedAgentDir = agentDir ? path.resolve(resolveUserPath(agentDir)) : undefined;
  return {
    sessionId: params.sessionId,
    sessionKey: params.sessionKey,
    sessionFile: path.resolve(resolveUserPath(params.sessionFile)),
    workspaceDir: normalizedWorkspaceDir,
    agentDir: normalizedAgentDir,
    contextEngineId: params.contextEngine.id,
    contextEngineVersion: params.contextEngine.version,
    trigger: runtimeSnapshot.trigger,
    provider: runtimeSnapshot.provider,
    model: runtimeSnapshot.model,
    messageChannel: runtimeSnapshot.messageChannel,
    messageProvider: runtimeSnapshot.messageProvider,
    agentAccountId: runtimeSnapshot.agentAccountId,
    authProfileId: runtimeSnapshot.authProfileId,
    senderIsOwner: runtimeSnapshot.senderIsOwner,
    prePromptMessageCount: params.prePromptMessageCount,
    messageCount: params.messages.length,
    isHeartbeat: params.isHeartbeat ?? false,
    tokenBudget: params.tokenBudget,
    recordedAt: Date.now(),
    runtimeSnapshot,
    messageSummary: summarizePhase1Messages(params.messages),
    messages: params.messages,
  };
}

class Phase1CognitiveContextStore implements Phase1ContextStore {
  private readonly db: DatabaseSync;
  private readonly upsertSessionStmt: ReturnType<DatabaseSync["prepare"]>;
  private readonly insertTurnStmt: ReturnType<DatabaseSync["prepare"]>;
  private closed = false;

  constructor(
    private readonly dbPath: string,
    sqlite: SQLiteModule,
  ) {
    this.db = new sqlite.DatabaseSync(dbPath);
    this.db.exec(`
      PRAGMA foreign_keys = ON;
      PRAGMA journal_mode = WAL;
      PRAGMA synchronous = NORMAL;
      PRAGMA busy_timeout = 1000;
    `);
    ensurePhase1CognitiveSchema(this.db);
    this.upsertSessionStmt = this.db.prepare(`
      INSERT INTO sessions (
        session_id,
        session_key,
        session_file,
        workspace_dir,
        agent_dir,
        first_seen_at,
        last_seen_at
      ) VALUES (
        @sessionId,
        @sessionKey,
        @sessionFile,
        @workspaceDir,
        @agentDir,
        @recordedAt,
        @recordedAt
      )
      ON CONFLICT(session_id) DO UPDATE SET
        session_key = excluded.session_key,
        session_file = excluded.session_file,
        workspace_dir = excluded.workspace_dir,
        agent_dir = excluded.agent_dir,
        last_seen_at = excluded.last_seen_at;
    `);
    this.insertTurnStmt = this.db.prepare(`
      INSERT INTO turns (
        session_id,
        session_key,
        session_file,
        workspace_dir,
        agent_dir,
        context_engine_id,
        context_engine_version,
        recorded_at,
        pre_prompt_message_count,
        message_count,
        is_heartbeat,
        token_budget,
        trigger,
        provider,
        model,
        message_channel,
        message_provider,
        agent_account_id,
        auth_profile_id,
        sender_is_owner,
        runtime_snapshot_json,
        message_summary_json,
        messages_json
      ) VALUES (
        @sessionId,
        @sessionKey,
        @sessionFile,
        @workspaceDir,
        @agentDir,
        @contextEngineId,
        @contextEngineVersion,
        @recordedAt,
        @prePromptMessageCount,
        @messageCount,
        @isHeartbeat,
        @tokenBudget,
        @trigger,
        @provider,
        @model,
        @messageChannel,
        @messageProvider,
        @agentAccountId,
        @authProfileId,
        @senderIsOwner,
        @runtimeSnapshotJson,
        @messageSummaryJson,
        @messagesJson
      );
    `);
  }

  async recordTurn(params: Phase1TurnRecord): Promise<void> {
    if (this.closed) {
      throw new Error("Phase 1 cognitive store has been closed");
    }

    const senderIsOwner = params.senderIsOwner === undefined ? null : params.senderIsOwner ? 1 : 0;

    this.upsertSessionStmt.run({
      sessionId: params.sessionId,
      sessionKey: params.sessionKey ?? null,
      sessionFile: params.sessionFile,
      workspaceDir: params.workspaceDir,
      agentDir: params.agentDir ?? null,
      recordedAt: params.recordedAt,
    });

    this.insertTurnStmt.run({
      sessionId: params.sessionId,
      sessionKey: params.sessionKey ?? null,
      sessionFile: params.sessionFile,
      workspaceDir: params.workspaceDir,
      agentDir: params.agentDir ?? null,
      contextEngineId: params.contextEngineId,
      contextEngineVersion: params.contextEngineVersion ?? null,
      recordedAt: params.recordedAt,
      prePromptMessageCount: params.prePromptMessageCount,
      messageCount: params.messageCount,
      isHeartbeat: params.isHeartbeat ? 1 : 0,
      tokenBudget: params.tokenBudget ?? null,
      trigger: params.trigger ?? null,
      provider: params.provider ?? null,
      model: params.model ?? null,
      messageChannel: params.messageChannel ?? null,
      messageProvider: params.messageProvider ?? null,
      agentAccountId: params.agentAccountId ?? null,
      authProfileId: params.authProfileId ?? null,
      senderIsOwner,
      runtimeSnapshotJson: safeJsonStringify(params.runtimeSnapshot),
      messageSummaryJson: safeJsonStringify(params.messageSummary),
      messagesJson: safeJsonStringify(params.messages),
    });
  }

  async dispose(): Promise<void> {
    if (this.closed) {
      return;
    }
    this.closed = true;
    this.db.close();
  }
}

function ensurePhase1CognitiveSchema(db: DatabaseSync): void {
  db.exec(`
    CREATE TABLE IF NOT EXISTS sessions (
      session_id TEXT PRIMARY KEY,
      session_key TEXT,
      session_file TEXT NOT NULL,
      workspace_dir TEXT NOT NULL,
      agent_dir TEXT,
      first_seen_at INTEGER NOT NULL,
      last_seen_at INTEGER NOT NULL
    );
  `);
  db.exec(`
    CREATE TABLE IF NOT EXISTS turns (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      session_id TEXT NOT NULL,
      session_key TEXT,
      session_file TEXT NOT NULL,
      workspace_dir TEXT NOT NULL,
      agent_dir TEXT,
      context_engine_id TEXT NOT NULL,
      context_engine_version TEXT,
      recorded_at INTEGER NOT NULL,
      pre_prompt_message_count INTEGER NOT NULL,
      message_count INTEGER NOT NULL,
      is_heartbeat INTEGER NOT NULL DEFAULT 0,
      token_budget INTEGER,
      trigger TEXT,
      provider TEXT,
      model TEXT,
      message_channel TEXT,
      message_provider TEXT,
      agent_account_id TEXT,
      auth_profile_id TEXT,
      sender_is_owner INTEGER,
      runtime_snapshot_json TEXT NOT NULL,
      message_summary_json TEXT NOT NULL,
      messages_json TEXT NOT NULL,
      FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
    );
  `);
  db.exec(`CREATE INDEX IF NOT EXISTS idx_phase1_turns_session_id ON turns(session_id);`);
  db.exec(`CREATE INDEX IF NOT EXISTS idx_phase1_turns_recorded_at ON turns(recorded_at);`);
}

export async function createPhase1ContextStore(workspaceDir: string): Promise<Phase1ContextStore> {
  const sqlite = requireNodeSqlite();
  const dbPath = resolvePhase1CognitiveStorePath(workspaceDir);
  await fs.mkdir(path.dirname(dbPath), { recursive: true });
  return new Phase1CognitiveContextStore(dbPath, sqlite);
}

function hasPathLikeWorkspaceDir(
  snapshot: Phase1RuntimeSnapshot,
): snapshot is Phase1RuntimeSnapshot & {
  workspaceDir: string;
} {
  return typeof snapshot.workspaceDir === "string" && snapshot.workspaceDir.trim().length > 0;
}

export async function persistPhase1Turn(params: Phase1TurnRecord): Promise<void> {
  const store = await createPhase1ContextStore(
    hasPathLikeWorkspaceDir(params.runtimeSnapshot)
      ? params.runtimeSnapshot.workspaceDir
      : params.workspaceDir,
  );
  try {
    await store.recordTurn(params);
  } finally {
    await store.dispose?.();
  }
}
