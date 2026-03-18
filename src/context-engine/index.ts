export type {
  ContextEngine,
  ContextEngineInfo,
  AssembleResult,
  CompactResult,
  IngestResult,
  SemanticContextEntry,
  SemanticContextHit,
  SemanticContextSearchResult,
  SemanticThreadContextResult,
} from "./types.js";

export {
  registerContextEngine,
  getContextEngineFactory,
  listContextEngineIds,
  resolveContextEngine,
} from "./registry.js";
export type { ContextEngineFactory } from "./registry.js";

export { LegacyContextEngine, registerLegacyContextEngine } from "./legacy.js";
export { Phase1CognitiveContextEngine, registerPhase1CognitiveContextEngine } from "./phase1.js";
export { Phase2CognitiveContextEngine, registerPhase2CognitiveContextEngine } from "./phase2.js";

export { ensureContextEnginesInitialized } from "./init.js";
