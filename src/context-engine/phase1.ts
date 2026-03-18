import { createSubsystemLogger } from "../logging/subsystem.js";
import { LegacyContextEngine } from "./legacy.js";
import { buildPhase1TurnRecord, persistPhase1Turn } from "./phase1-store.js";
import { registerContextEngineForOwner } from "./registry.js";
import type { ContextEngineInfo } from "./types.js";
import type { Phase1LiveTurnContext } from "./types.js";

const log = createSubsystemLogger("context-engine.phase1");

export class Phase1CognitiveContextEngine extends LegacyContextEngine {
  override readonly info: ContextEngineInfo = {
    id: "cognitive-phase1",
    name: "Cognitive Architecture Phase 1",
    version: "0.1.0",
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
    runtimeContext?: Record<string, unknown>;
  }): Promise<void> {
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
      await persistPhase1Turn(record);
    } catch (err) {
      log.warn(`phase 1 cognitive turn write failed: ${String(err)}`);
    }
  }

  override async dispose(): Promise<void> {
    await super.dispose();
  }
}

export function registerPhase1CognitiveContextEngine(): void {
  registerContextEngineForOwner(
    "cognitive-phase1",
    () => new Phase1CognitiveContextEngine(),
    "core",
    {
      allowSameOwnerRefresh: true,
    },
  );
}
