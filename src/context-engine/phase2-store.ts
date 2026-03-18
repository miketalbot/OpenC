import fs from "node:fs/promises";
import path from "node:path";
import type { DatabaseSync } from "node:sqlite";
import type { AgentMessage } from "@mariozechner/pi-agent-core";
import { cosineSimilarity, hashText } from "../memory/internal.js";
import { requireNodeSqlite } from "../memory/sqlite.js";
import { truncateUtf16Safe } from "../utils.js";
import { resolvePhase1CognitiveStorePath } from "./phase1-store.js";
import type {
  Phase1TurnRecord,
  SemanticContextEntry,
  SemanticContextHit,
  SemanticContextSearchResult,
  SemanticThreadContextResult,
} from "./types.js";

const SEMANTIC_VECTOR_DIMENSIONS = 96;

type ContextEntryRow = {
  ordinal: number;
  entry_id: string;
  scope_key: string;
  session_id: string;
  session_key: string | null;
  session_file: string;
  workspace_dir: string;
  turn_ordinal: number;
  turn_recorded_at: number;
  message_index: number;
  message_role: string;
  recorded_at: number;
  content_json: string;
  content_text: string;
  summary: string;
  keywords_json: string;
  embedding_json: string;
  token_count: number;
  turn_message_count: number;
  pre_prompt_message_count: number;
};

type ContextEntryIndexes = {
  indexByOrdinal: Map<number, number>;
};

function normalizeText(input: string): string {
  return input.replace(/\s+/g, " ").trim();
}

function summarizeText(input: string): string {
  const text = normalizeText(input);
  if (!text) {
    return "";
  }
  const firstSentenceEnd = text.search(/[.!?](?:\s|$)/);
  if (firstSentenceEnd > 0) {
    return truncateUtf16Safe(text.slice(0, firstSentenceEnd + 1), 180);
  }
  return truncateUtf16Safe(text, 180);
}

const STOP_WORDS = new Set([
  "a",
  "about",
  "after",
  "all",
  "also",
  "an",
  "and",
  "are",
  "as",
  "at",
  "be",
  "because",
  "been",
  "before",
  "but",
  "by",
  "can",
  "could",
  "do",
  "does",
  "for",
  "from",
  "had",
  "has",
  "have",
  "how",
  "i",
  "if",
  "in",
  "into",
  "is",
  "it",
  "its",
  "just",
  "me",
  "more",
  "my",
  "not",
  "of",
  "on",
  "or",
  "our",
  "out",
  "so",
  "some",
  "such",
  "than",
  "that",
  "the",
  "their",
  "them",
  "then",
  "there",
  "these",
  "they",
  "this",
  "those",
  "to",
  "up",
  "use",
  "used",
  "using",
  "was",
  "we",
  "were",
  "what",
  "when",
  "where",
  "which",
  "who",
  "why",
  "with",
  "would",
  "you",
  "your",
]);

function stemToken(token: string): string {
  if (token.length <= 4) {
    return token;
  }
  return token
    .replace(/(?:ing|ers?|ed|ly|es|s)$/u, "")
    .replace(/(?:tion|tions)$/u, "t")
    .trim();
}

function tokenize(input: string): string[] {
  return input
    .toLowerCase()
    .replace(/[^a-z0-9\s'-]+/g, " ")
    .split(/\s+/)
    .map((token) => token.replace(/^'+|'+$/g, "").trim())
    .filter((token) => token.length >= 2 && !STOP_WORDS.has(token));
}

function extractKeywords(input: string, limit = 5): string[] {
  const counts = new Map<string, number>();
  for (const token of tokenize(input)) {
    const stemmed = stemToken(token);
    if (!stemmed || STOP_WORDS.has(stemmed)) {
      continue;
    }
    counts.set(stemmed, (counts.get(stemmed) ?? 0) + 1);
  }

  return [...counts.entries()]
    .toSorted((a, b) => {
      if (b[1] !== a[1]) {
        return b[1] - a[1];
      }
      if (b[0].length !== a[0].length) {
        return b[0].length - a[0].length;
      }
      return a[0].localeCompare(b[0]);
    })
    .slice(0, limit)
    .map(([keyword]) => keyword);
}

function buildEmbedding(text: string): number[] {
  const vector = Array.from({ length: SEMANTIC_VECTOR_DIMENSIONS }, () => 0);
  const tokens = tokenize(text);
  if (tokens.length === 0) {
    return vector;
  }

  for (let i = 0; i < tokens.length; i += 1) {
    const token = stemToken(tokens[i] ?? "");
    if (!token) {
      continue;
    }
    const hash = hashText(token);
    const bucket = Number.parseInt(hash.slice(0, 8), 16) % SEMANTIC_VECTOR_DIMENSIONS;
    vector[bucket] = (vector[bucket] ?? 0) + 1;

    const nextToken = tokens[i + 1];
    if (nextToken) {
      const bigram = `${token} ${stemToken(nextToken)}`;
      const bigramBucket =
        Number.parseInt(hashText(bigram).slice(0, 8), 16) % SEMANTIC_VECTOR_DIMENSIONS;
      vector[bigramBucket] = (vector[bigramBucket] ?? 0) + 0.5;
    }
  }

  let magnitude = 0;
  for (const value of vector) {
    magnitude += value * value;
  }
  if (magnitude === 0) {
    return vector;
  }
  const divisor = Math.sqrt(magnitude);
  return vector.map((value) => value / divisor);
}

function extractMessageText(message: AgentMessage): string {
  const content = (message as { content?: unknown }).content;
  if (typeof content === "string") {
    return normalizeText(content);
  }
  if (!Array.isArray(content)) {
    return "";
  }

  const parts: string[] = [];
  for (const block of content) {
    if (!block || typeof block !== "object") {
      continue;
    }
    const typedBlock = block as { type?: unknown; text?: unknown };
    if (typedBlock.type === "image") {
      continue;
    }
    if (typeof typedBlock.text === "string") {
      const text = normalizeText(typedBlock.text);
      if (text) {
        parts.push(text);
      }
    }
  }
  return normalizeText(parts.join(" "));
}

function normalizeSessionScope(params: { sessionId: string; sessionKey?: string }): {
  scopeKey: string;
  sessionKey?: string;
} {
  const sessionKey =
    typeof params.sessionKey === "string" && params.sessionKey.trim()
      ? params.sessionKey.trim()
      : undefined;
  return {
    scopeKey: sessionKey ?? params.sessionId,
    sessionKey,
  };
}

function parseJsonArray(raw: string): unknown[] {
  try {
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function parseMessage(raw: string): AgentMessage {
  try {
    return JSON.parse(raw) as AgentMessage;
  } catch {
    return { role: "user", content: raw } as AgentMessage;
  }
}

function buildContextEntryIndexes(allEntries: ContextEntryRow[]): ContextEntryIndexes {
  const indexByOrdinal = new Map<number, number>();
  for (let i = 0; i < allEntries.length; i += 1) {
    const row = allEntries[i];
    if (!row) {
      continue;
    }
    indexByOrdinal.set(row.ordinal, i);
  }
  return { indexByOrdinal };
}

function entryFromRow(
  row: ContextEntryRow,
  allEntries: ContextEntryRow[],
  indexes: ContextEntryIndexes,
): SemanticContextEntry {
  const currentIndex = indexes.indexByOrdinal.get(row.ordinal);
  const beforeEntry = typeof currentIndex === "number" ? allEntries[currentIndex - 1] : undefined;
  const afterEntry = typeof currentIndex === "number" ? allEntries[currentIndex + 1] : undefined;
  const keywords = parseJsonArray(row.keywords_json)
    .filter((value): value is string => typeof value === "string")
    .map((keyword) => keyword.trim())
    .filter(Boolean);
  const embedding = parseJsonArray(row.embedding_json).filter(
    (value): value is number => typeof value === "number" && Number.isFinite(value),
  );
  return {
    id: row.entry_id,
    role: row.message_role,
    message: parseMessage(row.content_json),
    contentText: row.content_text,
    summary: row.summary,
    keywords,
    embedding,
    tokenEstimate: row.token_count,
    timeline: {
      ordinal: row.ordinal,
      turnOrdinal: row.turn_ordinal,
      messageIndex: row.message_index,
      recordedAt: row.recorded_at,
      positionInTurn: row.message_index - row.pre_prompt_message_count,
    },
    provenance: {
      sessionId: row.session_id,
      sessionKey: row.session_key ?? undefined,
      sessionFile: row.session_file,
      workspaceDir: row.workspace_dir,
    },
    beforeEntryId: beforeEntry?.entry_id,
    afterEntryId: afterEntry?.entry_id,
  };
}

class Phase2SemanticContextStore {
  private readonly db: DatabaseSync;
  private readonly insertEntryStmt: ReturnType<DatabaseSync["prepare"]>;
  private closed = false;

  constructor(
    private readonly dbPath: string,
    sqlite = requireNodeSqlite(),
  ) {
    this.db = new sqlite.DatabaseSync(dbPath);
    this.db.exec(`
      PRAGMA foreign_keys = ON;
      PRAGMA journal_mode = WAL;
      PRAGMA synchronous = NORMAL;
      PRAGMA busy_timeout = 1000;
    `);
    ensurePhase2SemanticSchema(this.db);
    this.insertEntryStmt = this.db.prepare(`
      INSERT INTO context_entries (
        entry_id,
        scope_key,
        session_id,
        session_key,
        session_file,
        workspace_dir,
        turn_ordinal,
        turn_recorded_at,
        message_index,
        message_role,
        recorded_at,
        content_json,
        content_text,
        summary,
        keywords_json,
        embedding_json,
        token_count,
        turn_message_count,
        pre_prompt_message_count
      ) VALUES (
        @entryId,
        @scopeKey,
        @sessionId,
        @sessionKey,
        @sessionFile,
        @workspaceDir,
        @turnOrdinal,
        @turnRecordedAt,
        @messageIndex,
        @messageRole,
        @recordedAt,
        @contentJson,
        @contentText,
        @summary,
        @keywordsJson,
        @embeddingJson,
        @tokenCount,
        @turnMessageCount,
        @prePromptMessageCount
      );
    `);
  }

  async recordTurn(params: Phase1TurnRecord): Promise<void> {
    if (this.closed) {
      throw new Error("Phase 2 semantic context store has been closed");
    }
    const workspaceDir = params.workspaceDir;
    const { scopeKey, sessionKey } = normalizeSessionScope({
      sessionId: params.sessionId,
      sessionKey: params.sessionKey,
    });
    const newMessages = params.messages.slice(params.prePromptMessageCount);
    if (newMessages.length === 0) {
      return;
    }

    this.db.exec("BEGIN IMMEDIATE");
    try {
      // Allocate the next turn ordinal while holding the write lock so concurrent writers
      // cannot observe the same MAX(turn_ordinal) value and race each other.
      const turnOrdinalRow = this.db
        .prepare(
          "SELECT COALESCE(MAX(turn_ordinal), 0) + 1 AS next_turn_ordinal FROM context_entries WHERE scope_key = ?",
        )
        .get(scopeKey) as { next_turn_ordinal?: number } | undefined;
      const turnOrdinal = turnOrdinalRow?.next_turn_ordinal ?? 1;
      const turnRecordedAt = params.recordedAt;

      for (let offset = 0; offset < newMessages.length; offset += 1) {
        const message = newMessages[offset];
        if (!message) {
          continue;
        }
        const messageIndex = params.prePromptMessageCount + offset;
        const contentText = extractMessageText(message);
        const tokenEstimate = Math.max(1, Math.ceil((contentText.length || 1) / 4));
        const entryId = buildEntryId({
          scopeKey,
          turnOrdinal,
          messageIndex,
          contentText,
        });
        this.insertEntryStmt.run({
          entryId,
          scopeKey,
          sessionId: params.sessionId,
          sessionKey: sessionKey ?? null,
          sessionFile: params.sessionFile,
          workspaceDir,
          turnOrdinal,
          turnRecordedAt,
          messageIndex,
          messageRole:
            typeof message.role === "string" && message.role.trim()
              ? message.role.trim()
              : "unknown",
          recordedAt: turnRecordedAt,
          contentJson: JSON.stringify(message),
          contentText,
          summary: summarizeText(contentText),
          keywordsJson: JSON.stringify(extractKeywords(contentText)),
          embeddingJson: JSON.stringify(buildEmbedding(contentText)),
          tokenCount: tokenEstimate,
          turnMessageCount: params.messageCount,
          prePromptMessageCount: params.prePromptMessageCount,
        });
      }
      this.db.exec("COMMIT");
    } catch (err) {
      this.db.exec("ROLLBACK");
      throw err;
    }
  }

  async searchWithinWorkspace(params: {
    workspaceDir: string;
    sessionId: string;
    sessionKey?: string;
    query: string;
    maxResults?: number;
    expandBefore?: number;
    expandAfter?: number;
  }): Promise<SemanticContextSearchResult> {
    if (this.closed) {
      throw new Error("Phase 2 semantic context store has been closed");
    }
    const { scopeKey } = normalizeSessionScope({
      sessionId: params.sessionId,
      sessionKey: params.sessionKey,
    });
    const query = normalizeText(params.query);
    const limit = Math.max(0, Math.floor(params.maxResults ?? 5));
    const before = Math.max(0, Math.floor(params.expandBefore ?? 1));
    const after = Math.max(0, Math.floor(params.expandAfter ?? 1));
    if (!query || limit === 0) {
      return { query, scopeKey, hits: [], context: [] };
    }
    const rows = this.loadScopeRows(params.workspaceDir, scopeKey);
    if (rows.length === 0) {
      return { query, scopeKey, hits: [], context: [] };
    }
    const indexes = buildContextEntryIndexes(rows);

    const queryVector = buildEmbedding(query);
    const scored = rows
      .map((row) => ({
        row,
        score: cosineSimilarity(queryVector, parseJsonArray(row.embedding_json) as number[]),
      }))
      .filter((entry) => Number.isFinite(entry.score))
      .toSorted((a, b) => b.score - a.score);
    const topHits = scored.slice(0, limit);
    const contextByOrdinal = new Map<number, SemanticContextEntry>();
    const hits: SemanticContextHit[] = [];

    for (const hit of topHits) {
      const index = indexes.indexByOrdinal.get(hit.row.ordinal);
      if (typeof index !== "number") {
        continue;
      }
      const spanStart = Math.max(0, index - before);
      const spanEnd = Math.min(rows.length - 1, index + after);
      for (let i = spanStart; i <= spanEnd; i += 1) {
        const spanRow = rows[i];
        if (!spanRow) {
          continue;
        }
        const entry = entryFromRow(spanRow, rows, indexes);
        contextByOrdinal.set(entry.timeline.ordinal, entry);
      }
      hits.push({
        entry: entryFromRow(hit.row, rows, indexes),
        score: hit.score,
      });
    }

    return {
      query,
      scopeKey,
      hits,
      context: [...contextByOrdinal.values()].toSorted(
        (a, b) => a.timeline.ordinal - b.timeline.ordinal,
      ),
    };
  }

  async loadThreadContext(params: {
    sessionId: string;
    sessionKey?: string;
    workspaceDir: string;
    limit?: number;
  }): Promise<SemanticThreadContextResult> {
    if (this.closed) {
      throw new Error("Phase 2 semantic context store has been closed");
    }
    const { scopeKey } = normalizeSessionScope({
      sessionId: params.sessionId,
      sessionKey: params.sessionKey,
    });
    const rows = this.loadScopeRows(params.workspaceDir, scopeKey);
    const indexes = buildContextEntryIndexes(rows);
    const limit = params.limit && params.limit > 0 ? Math.floor(params.limit) : undefined;
    const slice = limit ? rows.slice(Math.max(0, rows.length - limit)) : rows;
    return {
      scopeKey,
      context: slice.map((row) => entryFromRow(row, rows, indexes)),
    };
  }

  async dispose(): Promise<void> {
    if (this.closed) {
      return;
    }
    this.closed = true;
    this.db.close();
  }

  private loadScopeRows(workspaceDir: string, scopeKey: string): ContextEntryRow[] {
    const dbPath = resolvePhase1CognitiveStorePath(workspaceDir);
    if (dbPath !== this.dbPath) {
      throw new Error(
        `semantic context store path mismatch: expected ${this.dbPath}, got ${dbPath}`,
      );
    }
    const rows = this.db
      .prepare(
        `SELECT ordinal, entry_id, scope_key, session_id, session_key, session_file, workspace_dir,\n` +
          `       turn_ordinal, turn_recorded_at, message_index, message_role, recorded_at,\n` +
          `       content_json, content_text, summary, keywords_json, embedding_json,\n` +
          `       token_count, turn_message_count, pre_prompt_message_count\n` +
          `  FROM context_entries\n` +
          ` WHERE scope_key = ?\n` +
          ` ORDER BY ordinal ASC`,
      )
      .all(scopeKey) as ContextEntryRow[];
    return rows;
  }
}

function buildEntryId(params: {
  scopeKey: string;
  turnOrdinal: number;
  messageIndex: number;
  contentText: string;
}): string {
  return hashText(
    JSON.stringify({
      scopeKey: params.scopeKey,
      turnOrdinal: params.turnOrdinal,
      messageIndex: params.messageIndex,
      contentText: params.contentText,
    }),
  );
}

function ensurePhase2SemanticSchema(db: DatabaseSync): void {
  db.exec(`
    CREATE TABLE IF NOT EXISTS context_entries (
      ordinal INTEGER PRIMARY KEY AUTOINCREMENT,
      entry_id TEXT NOT NULL UNIQUE,
      scope_key TEXT NOT NULL,
      session_id TEXT NOT NULL,
      session_key TEXT,
      session_file TEXT NOT NULL,
      workspace_dir TEXT NOT NULL,
      turn_ordinal INTEGER NOT NULL,
      turn_recorded_at INTEGER NOT NULL,
      message_index INTEGER NOT NULL,
      message_role TEXT NOT NULL,
      recorded_at INTEGER NOT NULL,
      content_json TEXT NOT NULL,
      content_text TEXT NOT NULL,
      summary TEXT NOT NULL,
      keywords_json TEXT NOT NULL,
      embedding_json TEXT NOT NULL,
      token_count INTEGER NOT NULL,
      turn_message_count INTEGER NOT NULL,
      pre_prompt_message_count INTEGER NOT NULL
    );
  `);
  db.exec(
    `CREATE INDEX IF NOT EXISTS idx_phase2_context_entries_scope ON context_entries(scope_key, ordinal);`,
  );
  db.exec(
    `CREATE INDEX IF NOT EXISTS idx_phase2_context_entries_scope_turn ON context_entries(scope_key, turn_ordinal, message_index);`,
  );
  db.exec(
    `CREATE INDEX IF NOT EXISTS idx_phase2_context_entries_scope_recorded ON context_entries(scope_key, recorded_at);`,
  );
  db.exec(
    `CREATE INDEX IF NOT EXISTS idx_phase2_context_entries_entry_id ON context_entries(entry_id);`,
  );
}

export async function recordPhase2SemanticTurn(params: Phase1TurnRecord): Promise<void> {
  const workspaceDir = params.workspaceDir?.trim();
  if (!workspaceDir) {
    throw new Error("workspaceDir is required for semantic context recording");
  }
  const dbPath = resolvePhase1CognitiveStorePath(workspaceDir);
  await fs.mkdir(path.dirname(dbPath), { recursive: true });
  const store = new Phase2SemanticContextStore(dbPath);
  try {
    await store.recordTurn(params);
  } finally {
    await store.dispose();
  }
}

export async function searchPhase2SemanticContext(params: {
  workspaceDir: string;
  sessionId: string;
  sessionKey?: string;
  query: string;
  maxResults?: number;
  expandBefore?: number;
  expandAfter?: number;
}): Promise<SemanticContextSearchResult> {
  const dbPath = resolvePhase1CognitiveStorePath(params.workspaceDir);
  await fs.mkdir(path.dirname(dbPath), { recursive: true });
  const store = new Phase2SemanticContextStore(dbPath);
  try {
    return await store.searchWithinWorkspace(params);
  } finally {
    await store.dispose();
  }
}

export async function loadPhase2ThreadContext(params: {
  workspaceDir: string;
  sessionId: string;
  sessionKey?: string;
  limit?: number;
}): Promise<SemanticThreadContextResult> {
  const dbPath = resolvePhase1CognitiveStorePath(params.workspaceDir);
  await fs.mkdir(path.dirname(dbPath), { recursive: true });
  const store = new Phase2SemanticContextStore(dbPath);
  try {
    return await store.loadThreadContext(params);
  } finally {
    await store.dispose();
  }
}
