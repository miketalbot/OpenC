import path from "node:path";
import { createSubsystemLogger } from "../logging/subsystem.js";
import { resolveUserPath } from "../utils.js";
import { buildPhase1TurnRecord } from "./phase1-store.js";
import { Phase1CognitiveContextEngine } from "./phase1.js";
import {
  loadPhase2ThreadContext,
  recordPhase2SemanticTurn,
  searchPhase2SemanticContext,
} from "./phase2-store.js";
import { registerContextEngineForOwner } from "./registry.js";
import type {
  ContextEngineInfo,
  ContextEngineRuntimeContext,
  Phase1LiveTurnContext,
  SemanticContextSearchResult,
  SemanticThreadContextResult,
} from "./types.js";

const log = createSubsystemLogger("context-engine.phase2");

function readWorkspaceDir(value: unknown): string | undefined {
  if (typeof value !== "string") {
    return undefined;
  }
  const trimmed = value.trim();
  return trimmed || undefined;
}

function resolveWorkspaceDirFromSessionFile(sessionFile: string): string {
  const resolvedSessionFile = path.resolve(resolveUserPath(sessionFile));
  let currentDir = path.dirname(resolvedSessionFile);

  while (true) {
    if (path.basename(currentDir) === ".openclaw") {
      return path.dirname(currentDir);
    }
    const parentDir = path.dirname(currentDir);
    if (parentDir === currentDir) {
      return path.dirname(resolvedSessionFile);
    }
    currentDir = parentDir;
  }
}

function resolveWorkspaceDir(params: {
  sessionFile?: string;
  runtimeContext?: ContextEngineRuntimeContext;
}): string {
  const runtimeWorkspace = readWorkspaceDir(params.runtimeContext?.workspaceDir);
  if (runtimeWorkspace) {
    return runtimeWorkspace;
  }
  if (params.sessionFile && params.sessionFile.trim()) {
    return resolveWorkspaceDirFromSessionFile(params.sessionFile);
  }
  throw new Error("workspaceDir required for semantic context retrieval");
}

export class Phase2CognitiveContextEngine extends Phase1CognitiveContextEngine {
  override readonly info: ContextEngineInfo = {
    id: "cognitive-phase2",
    name: "Cognitive Architecture Phase 2",
    version: "0.2.0",
  };

  override async afterTurn(params: {
    sessionId: string;
    sessionKey?: string;
    sessionFile: string;
    messages: import("@mariozechner/pi-agent-core").AgentMessage[];
    prePromptMessageCount: number;
    autoCompactionSummary?: string;
    isHeartbeat?: boolean;
    tokenBudget?: number;
    runtimeContext?: ContextEngineRuntimeContext;
  }): Promise<void> {
    await super.afterTurn(params);
    try {
      const record = buildPhase1TurnRecord({
        sessionId: params.sessionId,
        sessionKey: params.sessionKey,
        sessionFile: params.sessionFile,
        prePromptMessageCount: params.prePromptMessageCount,
        messages: params.messages,
        tokenBudget: params.tokenBudget,
        isHeartbeat: params.isHeartbeat,
        runtimeContext: params.runtimeContext,
        contextEngine: this.info,
      } satisfies Phase1LiveTurnContext & { contextEngine: ContextEngineInfo });
      await recordPhase2SemanticTurn(record);
    } catch (err) {
      log.warn(`phase 2 semantic turn write failed: ${String(err)}`);
    }
  }

  async searchContext(params: {
    sessionId: string;
    sessionKey?: string;
    sessionFile?: string;
    query: string;
    maxResults?: number;
    expandBefore?: number;
    expandAfter?: number;
    runtimeContext?: ContextEngineRuntimeContext;
  }): Promise<SemanticContextSearchResult> {
    const workspaceDir = resolveWorkspaceDir({
      sessionFile: params.sessionFile,
      runtimeContext: params.runtimeContext,
    });
    return await searchPhase2SemanticContext({
      workspaceDir,
      sessionId: params.sessionId,
      sessionKey: params.sessionKey,
      query: params.query,
      maxResults: params.maxResults,
      expandBefore: params.expandBefore,
      expandAfter: params.expandAfter,
    });
  }

  async getThreadContext(params: {
    sessionId: string;
    sessionKey?: string;
    sessionFile?: string;
    limit?: number;
    runtimeContext?: ContextEngineRuntimeContext;
  }): Promise<SemanticThreadContextResult> {
    const workspaceDir = resolveWorkspaceDir({
      sessionFile: params.sessionFile,
      runtimeContext: params.runtimeContext,
    });
    return await loadPhase2ThreadContext({
      workspaceDir,
      sessionId: params.sessionId,
      sessionKey: params.sessionKey,
      limit: params.limit,
    });
  }
}

export function registerPhase2CognitiveContextEngine(): void {
  registerContextEngineForOwner(
    "cognitive-phase2",
    () => new Phase2CognitiveContextEngine(),
    "core",
    {
      allowSameOwnerRefresh: true,
    },
  );
}
