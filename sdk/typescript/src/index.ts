import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { createConnection, type Socket } from "node:net";
import path from "node:path";
import { createInterface, type Interface } from "node:readline";

export type JsonValue =
  | null
  | boolean
  | number
  | string
  | JsonValue[]
  | { [key: string]: JsonValue };

export type JsonObject = { [key: string]: JsonValue };
export type JsonRpcId = string | number | null;

export type QuipuScope = {
  tenantId?: string | null;
  userId?: string | null;
  agentId?: string | null;
  projectId?: string | null;
};

export type QuipuMethod =
  | "system.health"
  | "system.verify"
  | "memory.remember"
  | "memory.retrieve"
  | "memory.answer"
  | "memory.search"
  | "memory.inspect"
  | "memory.forget"
  | "memory.feedback"
  | "memory.core.get"
  | "memory.core.update"
  | "memory.core.consolidate"
  | "memory.sleep.run"
  | "memory.metathink.run"
  | "memory.world.sync"
  | "memory.aggregate"
  | "memory.cartridge.export"
  | "memory.cartridge.list"
  | "memory.preflight"
  | "memory.zoom"
  | "memory.branch.create"
  | "memory.branch.list"
  | "memory.branch.diff"
  | "memory.branch.merge"
  | "memory.branch.abort";

export type JsonRpcRequest = {
  jsonrpc: "2.0";
  id: JsonRpcId;
  method: QuipuMethod;
  params: JsonObject;
};

export type JsonRpcError = {
  code: string;
  message: string;
  details?: JsonObject;
};

export type JsonRpcResponse =
  | { jsonrpc: "2.0"; id: JsonRpcId; result: JsonObject }
  | { jsonrpc: "2.0"; id: JsonRpcId; error: JsonRpcError };

export type QuipuTransport = (request: JsonRpcRequest) => Promise<JsonRpcResponse> | JsonRpcResponse;

export type EmbeddingProvider =
  | "hash"
  | "local"
  | "ollama"
  | "openai"
  | "openrouter"
  | "openai-compatible"
  | (string & {});

export type CognitionMode = "auto" | "llm_only" | "llm-only" | "deterministic";
export type MetathinkMode = "auto" | "llm" | "llm_only" | "llm-only" | "deterministic";
export type CacheLayout = "single" | "two_tier";

export type QuipuLocalOptions = {
  command?: string[];
  binary?: string;
  dbPath?: string;
  socketPath?: string;
  timeoutMs?: number;
  /** Embedding provider ("local" for LatticeDB 0.24.0 built-in GGUF, "hash", "ollama", "openai", "openrouter"). */
  embeddingProvider?: EmbeddingProvider;
  embeddingModel?: string;
  embeddingUrl?: string;
  embeddingApiKey?: string;
  vectorDimensions?: number;
  /** Reranker endpoint ("local" or "local://<model>" for LatticeDB 0.24.0 GGUF cross-encoder, or HTTP /rerank URL). */
  rerankerUrl?: string;
  rerankerModel?: string;
  rerankerApiKey?: string;
  /** XChaCha20-Poly1305 AEAD encrypted vault passphrase (--encryption-key / QUIPU_ENCRYPTION_KEY). */
  encryptionKey?: string;
  llmProvider?: string;
  llmModel?: string;
  llmBaseUrl?: string;
  llmApiKey?: string;
  cognitionMode?: CognitionMode;
  background?: boolean;
  consolidate?: boolean;
  /** Read-only `.lattice` knowledge cartridges mounted via repeatable `--mount <path>`. */
  mounts?: string[];
  /** Workspace root directory passed via `--workspace-root <dir>` for world-drift sync. */
  workspaceRoot?: string;
  /** Open client in read-only mode (suppresses retrieval/audit writes and rejects mutating RPCs). */
  readOnly?: boolean;
};

export type QuipuDashboardOptions = {
  binary?: string;
  dbPath?: string;
  encryptionKey?: string;
  mounts?: string[];
  workspaceRoot?: string;
  host?: string;
  port?: number;
  open?: boolean;
  readOnly?: boolean;
};

export type QuipuHttpOptions = {
  timeoutMs?: number;
  headers?: Record<string, string>;
  readOnly?: boolean;
};

export type ToolCallRecord = {
  toolName?: string;
  name?: string;
  inputJson?: string;
  outputJson?: string;
  status?: string;
  errorText?: string;
  createdAt?: string;
  [key: string]: JsonValue | undefined;
};

export type ObservationRecord = {
  content?: string;
  text?: string;
  type?: string;
  createdAt?: string;
  [key: string]: JsonValue | undefined;
};

export type RememberRequest = {
  sessionId?: string;
  scope?: QuipuScope;
  messages: Array<{ role: string; content: string; createdAt?: string }>;
  toolCalls?: Array<ToolCallRecord | JsonValue>;
  observations?: Array<ObservationRecord | JsonValue>;
  metadata?: JsonObject;
  extract?: boolean;
  importanceHint?: number;
  privacyClass?: "public" | "normal" | "private" | "secret";
  idempotencyKey?: string;
  branchId?: string;
};

export type QueryExpansionMode = "off" | "rules" | "llm";

export type ThinkingMode = "auto" | "convergent" | "continuation" | "expansive" | "aggregative";

export type MemoryItemType =
  | "raw"
  | "message"
  | "episode"
  | "memory_card"
  | "fact"
  | "preference"
  | "procedure"
  | "core"
  | "summary"
  | "entity"
  | "assertion"
  | "pattern"
  | "mechanism"
  | "hypothesis"
  | "causal_rule"
  | "playbook"
  | "contradiction"
  | "inquiry"
  | "observation"
  | "tool";

export type RetrieveOptions = {
  includeEvidence?: boolean;
  includeDebug?: boolean;
  logTrace?: boolean;
  logRetrieval?: boolean;
  logAudit?: boolean;
  abstainIfWeak?: boolean;
  temporalHints?: boolean;
  /** Let extracted claims act as search keys that return their source evidence. */
  factKeys?: boolean;
  /** Put matching extracted claims ahead of the raw evidence as dated current/superseded facts. */
  facts?: boolean;
  format?: "prompt" | "json";
  /** Set false to bypass a configured reranker for this request. */
  rerank?: boolean;
  /** Leading candidates sent to a configured reranker (default 50). */
  rerankCandidates?: number;
  /**
   * Query decomposition before candidate generation (default "off"): "rules"
   * splits recognizable choices and intervals, "llm" asks the daemon's
   * expansion provider for sub-queries. The daemon fuses the results.
   */
  queryExpansion?: QueryExpansionMode;
  /**
   * Cognitive retrieval mode (default "auto"): "convergent", "continuation",
   * "expansive", or "aggregative".
   */
  thinkingMode?: ThinkingMode;
  /** Prompt KV-cache layout ("single" or prefix-stable "two_tier"). */
  cacheLayout?: CacheLayout;
  /** Minimum salience threshold in [0, 1] for retrieval gating. */
  salienceThreshold?: number;
  /** Enable 2-hop graph/entity bridge expansion during retrieval. */
  twoHop?: boolean;
};

export type TimeFilter = {
  validAt?: string | null;
  eventWindowStart?: string | null;
  eventWindowEnd?: string | null;
  eventStart?: string | null;
  eventEnd?: string | null;
};

export type RetrieveRequest = {
  query: string;
  sessionId?: string;
  task?: string;
  mode?: "fts" | "vector" | "hybrid" | "graph";
  scope?: QuipuScope;
  budgetTokens?: number;
  needs?: string[];
  time?: TimeFilter;
  thinkingMode?: ThinkingMode;
  options?: RetrieveOptions;
  branchId?: string;
};

export type AnswerOptions = RetrieveOptions & {
  readerReasoning?: boolean;
  fallbackDeterministic?: boolean;
  llmProvider?: string;
  llmModel?: string;
  llmUrl?: string;
};

export type AnswerRequest = Omit<RetrieveRequest, "options"> & {
  options?: AnswerOptions;
};

export type SynapseEdgeState = {
  alpha: number;
  beta: number;
  excitatoryCount: number;
  inhibitoryCount: number;
  clusterHashes?: number[];
  evidenceQids?: string[];
  updatedAt?: string | null;
};

export type SleepRunParams = {
  scope?: QuipuScope;
  mode?: CognitionMode;
  waves?: number;
  metathink?: boolean;
  owner?: string;
  branchId?: string;
};

export type MetathinkRunParams = {
  scope?: QuipuScope;
  mode?: MetathinkMode;
  limit?: number;
  branchId?: string;
};

export type MetathinkRunResult = {
  mode: string;
  retrievalsAudited: number;
  searchCuesAdded: number;
  factsAudited: number;
  factsQualified: number;
  inquiriesWritten: number;
  inquiriesOpen: number;
  inquiryQids: string[];
  checksWritten?: number;
  checksUpdated?: number;
  pollutedNodesDemoted?: number;
  evidenceMissesSkipped?: number;
  checkQids?: string[];
};

export type WorldSyncParams = {
  scope?: QuipuScope;
  workspaceRoot?: string | null;
  paths?: string[];
  filePaths?: string[];
  gitHead?: string | null;
  commitSha?: string | null;
  mode?: string;
  dryRun?: boolean;
  limit?: number;
  branchId?: string;
};

export type AggregateParams = {
  query?: string;
  scope?: QuipuScope;
  slotKey?: string;
  subject?: string;
  attribute?: string;
  label?: string;
  labels?: string[];
  operation?: string;
  op?: string;
  groupBy?: string;
  time?: TimeFilter;
  mode?: "fts" | "vector" | "hybrid" | "graph";
  limit?: number;
  includeEvidence?: boolean;
  includeSuperseded?: boolean;
  includeDebug?: boolean;
  branchId?: string;
};

export type CartridgeExportParams = {
  outputPath?: string;
  path?: string;
  name?: string;
  description?: string;
  version?: string;
  scope?: QuipuScope;
  labels?: string[];
  includeRaw?: boolean;
  includeEpisodes?: boolean;
  maxPrivacyClass?: "public" | "normal" | "private" | "secret";
  privacyMax?: "public" | "normal" | "private" | "secret";
  encryptionKey?: string;
  overwrite?: boolean;
  branchId?: string;
};

export type CartridgeListParams = {
  scope?: QuipuScope;
};

export type SleepRunResult = {
  status: "completed" | string;
  mode: string;
  wavesRun: number;
  drains: {
    extractions: number;
    entities: number;
    consolidations: number;
    summaries: number;
    patterns: number;
    cognitionScopes: number;
  };
  rumination: {
    contradictionsOpened: number;
    contradictionsResolved: number;
    playbooksCompiled: number;
    playbooksUpdated: number;
    crossEpisodeLinksWritten: number;
    outcomesCalibrated: number;
    mechanismsWritten: number;
    hypothesesWritten: number;
    rulesWritten: number;
  };
  highlights: Array<{ qid: string; label: string; text: string }>;
};

export type PreflightParams = {
  scope?: QuipuScope;
  intent?: string;
  toolName?: string;
  command?: string;
  filePaths?: string[];
  stateTags?: string[];
  limit?: number;
  branchId?: string;
};

export type ZoomParams = {
  qid: string;
  depth?: number;
  limit?: number;
  branchId?: string;
};

export type BranchCreateParams = {
  name?: string;
  note?: string;
  parentBranchId?: string | null;
};

export type BranchListParams = {
  status?: "active" | "merged" | "aborted";
};

export type BranchAbortParams = {
  branchId: string;
  distillFailure?: boolean;
  scope?: QuipuScope;
  hypothesis?: string;
  rejectionReason?: string;
  wakeTriggers?: string[];
  evidenceText?: string;
};

export type VerifyParams = {
  leaks?: boolean;
};

export type VerifyResult = {
  status: "ok" | "failed";
  checks: string[];
  issueCount: number;
  issues: Array<{
    code: string;
    message: string;
    qid?: string | null;
    relatedQid?: string | null;
  }>;
};

export type FeedbackCorrection = {
  type: string;
  text: string;
};

export type FeedbackParams = {
  retrievalId: string;
  rating: "helpful" | "not_helpful" | "harmful";
  usedItemQids?: string[];
  ignoredItemQids?: string[];
  corrections?: FeedbackCorrection[];
  metadata?: JsonObject;
};

export type FeedbackRequest = FeedbackParams;

export type FeedbackResult = {
  feedbackQid: string;
  queuedJobs: string[];
  status: "stored";
};

export type CoreConsolidateParams = {
  scope?: QuipuScope;
  blockKey?: string;
  limit?: number;
};

export type CoreConsolidateResult = {
  blockQid: string;
  blockKey: string;
  status: "stored" | "updated";
  sourceCount: number;
};

const MAX_SOCKET_PATH_BYTES = 100;
const DEFAULT_TIMEOUT_MS = 120_000;
const MAX_STDERR_CHARS = 8_192;
const QID_PATTERN = /^q_[a-z0-9]+_[A-Za-z0-9_-]+$/;

const ERROR_CODES = new Set([
  "invalid_request",
  "unauthorized",
  "forbidden",
  "not_found",
  "conflict",
  "provider_error",
  "embedding_error",
  "llm_error",
  "storage_error",
  "schema_error",
  "migration_required",
  "version_mismatch",
  "rate_limited",
  "cancelled",
  "internal_error",
]);

export const SUPPORTED_METHODS: QuipuMethod[] = [
  "system.health",
  "system.verify",
  "memory.remember",
  "memory.retrieve",
  "memory.answer",
  "memory.search",
  "memory.inspect",
  "memory.forget",
  "memory.feedback",
  "memory.core.get",
  "memory.core.update",
  "memory.core.consolidate",
  "memory.sleep.run",
  "memory.metathink.run",
  "memory.world.sync",
  "memory.aggregate",
  "memory.cartridge.export",
  "memory.cartridge.list",
  "memory.preflight",
  "memory.zoom",
  "memory.branch.create",
  "memory.branch.list",
  "memory.branch.diff",
  "memory.branch.merge",
  "memory.branch.abort",
];

const METHOD_SET = new Set<string>(SUPPORTED_METHODS);
const SCOPE_KEYS = new Set(["tenantId", "userId", "agentId", "projectId"]);
const NEEDS = new Set(["core", "current_facts", "preferences", "procedural", "recent_episodes", "raw"]);

export class QuipuProtocolError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "QuipuProtocolError";
  }
}

export class QuipuRpcError extends Error {
  readonly code: string;
  readonly details?: JsonObject;

  constructor(code: string, message: string, details?: JsonObject) {
    super(message);
    this.name = "QuipuRpcError";
    this.code = code;
    this.details = details;
  }
}

export function resolveSocketPath(options: { dbPath?: string; socketPath?: string } = {}): string | undefined {
  const explicit = options.socketPath ?? process.env.QUIPU_SOCKET_PATH;
  if (explicit && explicit.trim().length > 0) {
    const trimmed = explicit.trim();
    return Buffer.byteLength(trimmed, "utf8") <= MAX_SOCKET_PATH_BYTES ? trimmed : undefined;
  }
  if (process.platform === "win32") return undefined;
  const rawDb =
    options.dbPath ??
    process.env.QUIPU_DB_PATH ??
    (process.env.HOME ? path.join(process.env.HOME, ".quipu", "default", "quipu.lattice") : undefined);
  if (!rawDb) return undefined;
  const candidate = `${path.resolve(rawDb)}.sock`;
  return Buffer.byteLength(candidate, "utf8") <= MAX_SOCKET_PATH_BYTES ? candidate : undefined;
}

function assertObject(value: unknown, label: string): asserts value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new QuipuProtocolError(`${label} must be an object`);
  }
}

function rejectExtra(value: Record<string, unknown>, allowed: Set<string>, label: string): void {
  const extras = Object.keys(value).filter((key) => !allowed.has(key));
  if (extras.length > 0) {
    throw new QuipuProtocolError(`${label} has unsupported field(s): ${extras.join(", ")}`);
  }
}

function requireNonEmptyString(value: unknown, label: string): void {
  if (typeof value !== "string" || value.length === 0) {
    throw new QuipuProtocolError(`${label} must be a non-empty string`);
  }
}

function optionalString(value: Record<string, unknown>, key: string, label: string): void {
  if (key in value && value[key] !== null && typeof value[key] !== "string") {
    throw new QuipuProtocolError(`${label}.${key} must be a string or null`);
  }
}

function optionalBoolean(value: Record<string, unknown>, key: string, label: string): void {
  if (key in value && typeof value[key] !== "boolean") {
    throw new QuipuProtocolError(`${label}.${key} must be a boolean`);
  }
}

function validateRerankCandidates(options: Record<string, unknown>): void {
  if (!("rerankCandidates" in options)) return;
  const count = options.rerankCandidates;
  if (!Number.isInteger(count) || Number(count) < 1) {
    throw new QuipuProtocolError("options.rerankCandidates must be a positive integer");
  }
}

const QUERY_EXPANSION_MODES = new Set(["off", "rules", "llm"]);
const THINKING_MODES = new Set(["auto", "convergent", "continuation", "expansive", "aggregative"]);
const CACHE_LAYOUTS = new Set(["single", "two_tier"]);

function validateQueryExpansion(options: Record<string, unknown>): void {
  if (!("queryExpansion" in options)) return;
  if (typeof options.queryExpansion !== "string" || !QUERY_EXPANSION_MODES.has(options.queryExpansion)) {
    throw new QuipuProtocolError("options.queryExpansion must be off, rules, or llm");
  }
}

function validateThinkingMode(options: Record<string, unknown>, label = "options.thinkingMode"): void {
  if (!("thinkingMode" in options)) return;
  if (typeof options.thinkingMode !== "string" || !THINKING_MODES.has(options.thinkingMode)) {
    throw new QuipuProtocolError(`${label} must be auto, convergent, continuation, expansive, or aggregative`);
  }
}

function validateCacheAndSalienceOptions(options: Record<string, unknown>): void {
  if ("cacheLayout" in options) {
    if (typeof options.cacheLayout !== "string" || !CACHE_LAYOUTS.has(options.cacheLayout)) {
      throw new QuipuProtocolError("options.cacheLayout must be single or two_tier");
    }
  }
  if ("salienceThreshold" in options) {
    const thr = options.salienceThreshold;
    if (typeof thr !== "number" || !Number.isFinite(thr) || thr < 0 || thr > 1) {
      throw new QuipuProtocolError("options.salienceThreshold must be a number between 0 and 1");
    }
  }
  optionalBoolean(options, "twoHop", "options");
}

function validateScope(value: unknown, label = "scope"): void {
  assertObject(value, label);
  rejectExtra(value, SCOPE_KEYS, label);
  for (const key of SCOPE_KEYS) {
    optionalString(value, key, label);
  }
}

function validateQid(value: unknown, label: string): void {
  if (typeof value !== "string" || !QID_PATTERN.test(value)) {
    throw new QuipuProtocolError(`${label} must be a valid qid string`);
  }
}

function validateQidList(value: unknown, label: string): void {
  if (!Array.isArray(value)) {
    throw new QuipuProtocolError(`${label} must be a list`);
  }
  value.forEach((qid, index) => validateQid(qid, `${label}[${index}]`));
}

function validateMetadata(value: unknown, label: string): void {
  assertObject(value, label);
}

function validateSystemHealth(params: Record<string, unknown>): void {
  if (Object.keys(params).length !== 0) {
    throw new QuipuProtocolError("system.health params must be empty");
  }
}

function validateSystemVerify(params: Record<string, unknown>): void {
  rejectExtra(params, new Set(["leaks"]), "system.verify params");
  optionalBoolean(params, "leaks", "system.verify params");
}

function validateRemember(params: Record<string, unknown>): void {
  rejectExtra(
    params,
    new Set([
      "sessionId",
      "scope",
      "messages",
      "toolCalls",
      "observations",
      "metadata",
      "extract",
      "importanceHint",
      "privacyClass",
      "idempotencyKey",
      "branchId",
    ]),
    "memory.remember params",
  );
  optionalString(params, "branchId", "memory.remember params");
  const messages = params.messages;
  if (!Array.isArray(messages) || messages.length === 0) {
    throw new QuipuProtocolError("memory.remember messages must be a non-empty list");
  }
  optionalString(params, "sessionId", "memory.remember params");
  optionalString(params, "idempotencyKey", "memory.remember params");
  optionalBoolean(params, "extract", "memory.remember params");
  if ("scope" in params) validateScope(params.scope);
  if ("metadata" in params) validateMetadata(params.metadata, "metadata");
  if ("toolCalls" in params && !Array.isArray(params.toolCalls)) {
    throw new QuipuProtocolError("toolCalls must be a list");
  }
  if ("observations" in params && !Array.isArray(params.observations)) {
    throw new QuipuProtocolError("observations must be a list");
  }
  if ("importanceHint" in params) {
    const hint = params.importanceHint;
    if (typeof hint !== "number" || !Number.isFinite(hint) || hint < 0 || hint > 1) {
      throw new QuipuProtocolError("importanceHint must be between 0 and 1");
    }
  }
  if (
    "privacyClass" in params &&
    !["public", "normal", "private", "secret"].includes(String(params.privacyClass))
  ) {
    throw new QuipuProtocolError("privacyClass is invalid");
  }
  messages.forEach((message, index) => {
    const label = `messages[${index}]`;
    assertObject(message, label);
    rejectExtra(message, new Set(["role", "content", "createdAt"]), label);
    if (typeof message.role !== "string" || message.role.trim().length === 0) {
      throw new QuipuProtocolError(`${label}.role must be a non-empty string`);
    }
    requireNonEmptyString(message.content, `${label}.content`);
    optionalString(message, "createdAt", label);
  });
}

function validateRetrieve(params: Record<string, unknown>): void {
  rejectExtra(
    params,
    new Set([
      "query",
      "sessionId",
      "task",
      "mode",
      "scope",
      "budgetTokens",
      "needs",
      "time",
      "thinkingMode",
      "options",
      "branchId",
    ]),
    "memory.retrieve params",
  );
  optionalString(params, "branchId", "memory.retrieve params");
  optionalString(params, "sessionId", "memory.retrieve params");
  requireNonEmptyString(params.query, "query");
  optionalString(params, "task", "memory.retrieve params");
  validateThinkingMode(params, "thinkingMode");
  if ("mode" in params && !["fts", "vector", "hybrid", "graph"].includes(String(params.mode))) {
    throw new QuipuProtocolError("mode is invalid");
  }
  if ("scope" in params) validateScope(params.scope);
  if ("budgetTokens" in params) {
    const budget = params.budgetTokens;
    if (!Number.isInteger(budget) || Number(budget) < 1) {
      throw new QuipuProtocolError("budgetTokens must be a positive integer");
    }
  }
  if ("needs" in params) {
    if (!Array.isArray(params.needs) || params.needs.some((need) => !NEEDS.has(String(need)))) {
      throw new QuipuProtocolError("needs contains an unsupported value");
    }
  }
  if ("time" in params) {
    assertObject(params.time, "time");
    rejectExtra(
      params.time,
      new Set(["validAt", "eventWindowStart", "eventWindowEnd", "eventStart", "eventEnd"]),
      "time",
    );
    optionalString(params.time, "validAt", "time");
    optionalString(params.time, "eventWindowStart", "time");
    optionalString(params.time, "eventWindowEnd", "time");
    optionalString(params.time, "eventStart", "time");
    optionalString(params.time, "eventEnd", "time");
  }
  if ("options" in params) {
    assertObject(params.options, "options");
    rejectExtra(
      params.options,
      new Set([
        "includeEvidence",
        "includeDebug",
        "logTrace",
        "logRetrieval",
        "logAudit",
        "abstainIfWeak",
        "format",
        "rerank",
        "rerankCandidates",
        "temporalHints",
        "factKeys",
        "facts",
        "queryExpansion",
        "thinkingMode",
        "cacheLayout",
        "salienceThreshold",
        "twoHop",
      ]),
      "options",
    );
    for (const key of [
      "includeEvidence",
      "includeDebug",
      "logTrace",
      "logRetrieval",
      "logAudit",
      "abstainIfWeak",
      "rerank",
      "temporalHints",
      "factKeys",
      "facts",
    ]) {
      optionalBoolean(params.options, key, "options");
    }
    if ("format" in params.options && !["prompt", "json"].includes(String(params.options.format))) {
      throw new QuipuProtocolError("options.format is invalid");
    }
    validateRerankCandidates(params.options);
    validateQueryExpansion(params.options);
    validateThinkingMode(params.options);
    validateCacheAndSalienceOptions(params.options);
  }
}

function validateAnswer(params: Record<string, unknown>): void {
  rejectExtra(
    params,
    new Set([
      "query",
      "sessionId",
      "task",
      "mode",
      "scope",
      "budgetTokens",
      "needs",
      "time",
      "thinkingMode",
      "options",
      "branchId",
    ]),
    "memory.answer params",
  );
  optionalString(params, "branchId", "memory.answer params");
  optionalString(params, "sessionId", "memory.answer params");
  requireNonEmptyString(params.query, "query");
  optionalString(params, "task", "memory.answer params");
  validateThinkingMode(params, "thinkingMode");
  if ("mode" in params && !["fts", "vector", "hybrid", "graph"].includes(String(params.mode))) {
    throw new QuipuProtocolError("mode is invalid");
  }
  if ("scope" in params) validateScope(params.scope);
  if ("budgetTokens" in params) {
    const budget = params.budgetTokens;
    if (!Number.isInteger(budget) || Number(budget) < 1) {
      throw new QuipuProtocolError("budgetTokens must be a positive integer");
    }
  }
  if ("needs" in params) {
    if (!Array.isArray(params.needs) || params.needs.some((need) => !NEEDS.has(String(need)))) {
      throw new QuipuProtocolError("needs contains an unsupported value");
    }
  }
  if ("time" in params) {
    assertObject(params.time, "time");
    rejectExtra(
      params.time,
      new Set(["validAt", "eventWindowStart", "eventWindowEnd", "eventStart", "eventEnd"]),
      "time",
    );
    optionalString(params.time, "validAt", "time");
    optionalString(params.time, "eventWindowStart", "time");
    optionalString(params.time, "eventWindowEnd", "time");
    optionalString(params.time, "eventStart", "time");
    optionalString(params.time, "eventEnd", "time");
  }
  if ("options" in params) {
    assertObject(params.options, "options");
    rejectExtra(
      params.options,
      new Set([
        "includeEvidence",
        "includeDebug",
        "logTrace",
        "logRetrieval",
        "logAudit",
        "abstainIfWeak",
        "format",
        "rerank",
        "rerankCandidates",
        "readerReasoning",
        "fallbackDeterministic",
        "llmProvider",
        "llmModel",
        "llmUrl",
        "temporalHints",
        "factKeys",
        "facts",
        "queryExpansion",
        "thinkingMode",
        "cacheLayout",
        "salienceThreshold",
        "twoHop",
      ]),
      "options",
    );
    for (const key of [
      "includeEvidence",
      "includeDebug",
      "logTrace",
      "logRetrieval",
      "logAudit",
      "abstainIfWeak",
      "rerank",
      "readerReasoning",
      "fallbackDeterministic",
      "temporalHints",
      "factKeys",
      "facts",
    ]) {
      optionalBoolean(params.options, key, "options");
    }
    for (const key of ["llmProvider", "llmModel", "llmUrl"]) {
      optionalString(params.options, key, "options");
    }
    if ("format" in params.options && !["prompt", "json"].includes(String(params.options.format))) {
      throw new QuipuProtocolError("options.format is invalid");
    }
    validateRerankCandidates(params.options);
    validateQueryExpansion(params.options);
    validateThinkingMode(params.options);
    validateCacheAndSalienceOptions(params.options);
  }
}

function validateSearch(params: Record<string, unknown>): void {
  rejectExtra(params, new Set(["query", "mode", "labels", "scope", "limit", "includeDeleted", "branchId"]), "memory.search params");
  optionalString(params, "branchId", "memory.search params");
  requireNonEmptyString(params.query, "query");
  if ("mode" in params && !["fts", "vector", "hybrid", "graph"].includes(String(params.mode))) {
    throw new QuipuProtocolError("mode is invalid");
  }
  if ("labels" in params && !Array.isArray(params.labels)) {
    throw new QuipuProtocolError("labels must be a list");
  }
  if ("scope" in params) validateScope(params.scope);
  if ("limit" in params && (!Number.isInteger(params.limit) || Number(params.limit) < 1 || Number(params.limit) > 100)) {
    throw new QuipuProtocolError("limit must be between 1 and 100");
  }
  optionalBoolean(params, "includeDeleted", "memory.search params");
}

function validateInspect(params: Record<string, unknown>): void {
  rejectExtra(params, new Set(["qid", "includeProvenance", "includeDependents", "includeRaw"]), "memory.inspect params");
  validateQid(params.qid, "qid");
  for (const key of ["includeProvenance", "includeDependents", "includeRaw"]) {
    optionalBoolean(params, key, "memory.inspect params");
  }
}

function validateForget(params: Record<string, unknown>): void {
  rejectExtra(params, new Set(["mode", "selector", "propagate", "dryRun", "reason"]), "memory.forget params");
  if (!["hard_delete", "redact", "expire"].includes(String(params.mode))) {
    throw new QuipuProtocolError("mode is invalid");
  }
  assertObject(params.selector, "selector");
  rejectExtra(params.selector, new Set(["qids", "query", "scope", "timeWindow"]), "selector");
  const hasQids = "qids" in params.selector;
  const hasQuery = "query" in params.selector && params.selector.query !== null;
  if (!hasQids && !hasQuery) {
    throw new QuipuProtocolError("selector.qids or selector.query is required");
  }
  if (hasQids) validateQidList(params.selector.qids, "selector.qids");
  optionalString(params.selector, "query", "selector");
  if (hasQuery && String(params.selector.query).trim().length === 0) {
    throw new QuipuProtocolError("selector.query must be a non-empty string");
  }
  if ("scope" in params.selector) validateScope(params.selector.scope);
  if ("timeWindow" in params.selector && params.selector.timeWindow !== null) {
    assertObject(params.selector.timeWindow, "timeWindow");
    rejectExtra(params.selector.timeWindow, new Set(["start", "end"]), "timeWindow");
    optionalString(params.selector.timeWindow, "start", "timeWindow");
    optionalString(params.selector.timeWindow, "end", "timeWindow");
  }
  optionalBoolean(params, "propagate", "memory.forget params");
  optionalBoolean(params, "dryRun", "memory.forget params");
  optionalString(params, "reason", "memory.forget params");
}

function validateFeedback(params: Record<string, unknown>): void {
  rejectExtra(
    params,
    new Set(["retrievalId", "rating", "usedItemQids", "ignoredItemQids", "corrections", "metadata"]),
    "memory.feedback params",
  );
  validateQid(params.retrievalId, "retrievalId");
  if (!["helpful", "not_helpful", "harmful"].includes(String(params.rating))) {
    throw new QuipuProtocolError("rating is invalid");
  }
  if ("usedItemQids" in params) validateQidList(params.usedItemQids, "usedItemQids");
  if ("ignoredItemQids" in params) validateQidList(params.ignoredItemQids, "ignoredItemQids");
  if ("corrections" in params) {
    if (!Array.isArray(params.corrections)) {
      throw new QuipuProtocolError("corrections must be a list");
    }
    params.corrections.forEach((correction, index) => {
      const label = `corrections[${index}]`;
      assertObject(correction, label);
      rejectExtra(correction, new Set(["type", "text"]), label);
      requireNonEmptyString(correction.type, `${label}.type`);
      requireNonEmptyString(correction.text, `${label}.text`);
    });
  }
  if ("metadata" in params) validateMetadata(params.metadata, "metadata");
}

function validateCoreGet(params: Record<string, unknown>): void {
  rejectExtra(params, new Set(["scope", "blockKey"]), "memory.core.get params");
  if (!("scope" in params)) throw new QuipuProtocolError("scope is required");
  validateScope(params.scope);
  optionalString(params, "blockKey", "memory.core.get params");
}

function validateCoreUpdate(params: Record<string, unknown>): void {
  rejectExtra(params, new Set(["blockKey", "scope", "text", "mode", "evidenceQids", "managedBy"]), "memory.core.update params");
  requireNonEmptyString(params.blockKey, "blockKey");
  if (!("scope" in params)) throw new QuipuProtocolError("scope is required");
  validateScope(params.scope);
  if (typeof params.text !== "string") throw new QuipuProtocolError("text must be a string");
  if (!["replace", "append"].includes(String(params.mode))) throw new QuipuProtocolError("mode is invalid");
  if (!["user", "system"].includes(String(params.managedBy))) throw new QuipuProtocolError("managedBy is invalid");
  if ("evidenceQids" in params) validateQidList(params.evidenceQids, "evidenceQids");
}

function validateCoreConsolidate(params: Record<string, unknown>): void {
  rejectExtra(params, new Set(["scope", "blockKey", "limit", "branchId"]), "memory.core.consolidate params");
  optionalString(params, "branchId", "memory.core.consolidate params");
  if ("scope" in params) validateScope(params.scope);
  if ("blockKey" in params) requireNonEmptyString(params.blockKey, "blockKey");
  if ("limit" in params) {
    if (!Number.isInteger(params.limit) || Number(params.limit) < 1) {
      throw new QuipuProtocolError("limit must be a positive integer");
    }
  }
}

function validateSleepRun(params: Record<string, unknown>): void {
  rejectExtra(params, new Set(["scope", "mode", "waves", "metathink", "owner", "branchId"]), "memory.sleep.run params");
  if ("scope" in params) validateScope(params.scope);
  if ("mode" in params && !["auto", "llm_only", "llm-only", "deterministic"].includes(String(params.mode))) {
    throw new QuipuProtocolError("mode must be auto, llm_only, or deterministic");
  }
  if ("waves" in params && (!Number.isInteger(params.waves) || Number(params.waves) < 1 || Number(params.waves) > 5)) {
    throw new QuipuProtocolError("waves must be an integer between 1 and 5");
  }
  optionalBoolean(params, "metathink", "memory.sleep.run params");
  optionalString(params, "owner", "memory.sleep.run params");
  optionalString(params, "branchId", "memory.sleep.run params");
}

function validateMetathinkRun(params: Record<string, unknown>): void {
  rejectExtra(params, new Set(["scope", "mode", "limit", "branchId"]), "memory.metathink.run params");
  if ("scope" in params) validateScope(params.scope);
  if ("mode" in params && !["auto", "llm", "llm_only", "llm-only", "deterministic"].includes(String(params.mode))) {
    throw new QuipuProtocolError("mode must be auto, llm, or deterministic");
  }
  if ("limit" in params && (!Number.isInteger(params.limit) || Number(params.limit) < 1)) {
    throw new QuipuProtocolError("limit must be a positive integer");
  }
  optionalString(params, "branchId", "memory.metathink.run params");
}

function validateWorldSync(params: Record<string, unknown>): void {
  rejectExtra(
    params,
    new Set([
      "scope",
      "workspaceRoot",
      "paths",
      "filePaths",
      "gitHead",
      "commitSha",
      "mode",
      "dryRun",
      "limit",
      "branchId",
    ]),
    "memory.world.sync params",
  );
  if ("scope" in params) validateScope(params.scope);
  for (const key of ["workspaceRoot", "gitHead", "commitSha", "mode", "branchId"]) {
    optionalString(params, key, "memory.world.sync params");
  }
  for (const listKey of ["paths", "filePaths"]) {
    if (listKey in params) {
      const val = params[listKey];
      if (!Array.isArray(val) || val.some((item) => typeof item !== "string")) {
        throw new QuipuProtocolError(`${listKey} must be a list of strings`);
      }
    }
  }
  optionalBoolean(params, "dryRun", "memory.world.sync params");
  if ("limit" in params && (!Number.isInteger(params.limit) || Number(params.limit) < 1)) {
    throw new QuipuProtocolError("limit must be a positive integer");
  }
}

function validateAggregate(params: Record<string, unknown>): void {
  rejectExtra(
    params,
    new Set([
      "query",
      "scope",
      "slotKey",
      "subject",
      "attribute",
      "label",
      "labels",
      "operation",
      "op",
      "groupBy",
      "time",
      "mode",
      "limit",
      "includeEvidence",
      "includeSuperseded",
      "includeDebug",
      "branchId",
    ]),
    "memory.aggregate params",
  );
  if ("scope" in params) validateScope(params.scope);
  for (const key of ["query", "slotKey", "subject", "attribute", "label", "operation", "op", "groupBy", "branchId"]) {
    optionalString(params, key, "memory.aggregate params");
  }
  if ("labels" in params) {
    const val = params.labels;
    if (!Array.isArray(val) || val.some((item) => typeof item !== "string")) {
      throw new QuipuProtocolError("labels must be a list of strings");
    }
  }
  if ("mode" in params && !["fts", "vector", "hybrid", "graph"].includes(String(params.mode))) {
    throw new QuipuProtocolError("mode is invalid");
  }
  if ("time" in params) {
    assertObject(params.time, "time");
    rejectExtra(
      params.time,
      new Set(["validAt", "eventWindowStart", "eventWindowEnd", "eventStart", "eventEnd"]),
      "time",
    );
    for (const key of ["validAt", "eventWindowStart", "eventWindowEnd", "eventStart", "eventEnd"]) {
      optionalString(params.time, key, "time");
    }
  }
  if ("limit" in params && (!Number.isInteger(params.limit) || Number(params.limit) < 1)) {
    throw new QuipuProtocolError("limit must be a positive integer");
  }
  for (const key of ["includeEvidence", "includeSuperseded", "includeDebug"]) {
    optionalBoolean(params, key, "memory.aggregate params");
  }
}

function validateCartridgeExport(params: Record<string, unknown>): void {
  rejectExtra(
    params,
    new Set([
      "outputPath",
      "path",
      "name",
      "description",
      "version",
      "scope",
      "labels",
      "includeRaw",
      "includeEpisodes",
      "maxPrivacyClass",
      "privacyMax",
      "encryptionKey",
      "overwrite",
      "branchId",
    ]),
    "memory.cartridge.export params",
  );
  const outPath = params.outputPath ?? params.path;
  if (typeof outPath !== "string" || outPath.trim().length === 0) {
    throw new QuipuProtocolError("outputPath or path must be a non-empty string");
  }
  if ("outputPath" in params) requireNonEmptyString(params.outputPath, "outputPath");
  if ("path" in params) requireNonEmptyString(params.path, "path");
  if ("scope" in params) validateScope(params.scope);
  for (const key of ["name", "description", "version", "encryptionKey", "branchId"]) {
    optionalString(params, key, "memory.cartridge.export params");
  }
  if ("labels" in params) {
    const val = params.labels;
    if (!Array.isArray(val) || val.some((item) => typeof item !== "string")) {
      throw new QuipuProtocolError("labels must be a list of strings");
    }
  }
  for (const pKey of ["maxPrivacyClass", "privacyMax"]) {
    if (pKey in params && !["public", "normal", "private", "secret"].includes(String(params[pKey]))) {
      throw new QuipuProtocolError(`${pKey} is invalid`);
    }
  }
  for (const bKey of ["includeRaw", "includeEpisodes", "overwrite"]) {
    optionalBoolean(params, bKey, "memory.cartridge.export params");
  }
}

function validateCartridgeList(params: Record<string, unknown>): void {
  rejectExtra(params, new Set(["scope"]), "memory.cartridge.list params");
  if ("scope" in params) validateScope(params.scope);
}

function validatePreflight(params: Record<string, unknown>): void {
  rejectExtra(
    params,
    new Set(["scope", "intent", "toolName", "command", "filePaths", "stateTags", "limit", "branchId"]),
    "memory.preflight params",
  );
  if ("scope" in params) validateScope(params.scope);
  for (const key of ["intent", "toolName", "command", "branchId"]) {
    optionalString(params, key, "memory.preflight params");
  }
  for (const listKey of ["filePaths", "stateTags"]) {
    if (listKey in params) {
      const val = params[listKey];
      if (!Array.isArray(val) || val.some((item) => typeof item !== "string")) {
        throw new QuipuProtocolError(`${listKey} must be a list of strings`);
      }
    }
  }
  if ("limit" in params && (!Number.isInteger(params.limit) || Number(params.limit) < 1 || Number(params.limit) > 32)) {
    throw new QuipuProtocolError("limit must be between 1 and 32");
  }
}

function validateZoom(params: Record<string, unknown>): void {
  rejectExtra(params, new Set(["qid", "depth", "limit", "branchId"]), "memory.zoom params");
  validateQid(params.qid, "qid");
  if ("depth" in params && (!Number.isInteger(params.depth) || Number(params.depth) < 1 || Number(params.depth) > 3)) {
    throw new QuipuProtocolError("depth must be between 1 and 3");
  }
  if ("limit" in params && (!Number.isInteger(params.limit) || Number(params.limit) < 1 || Number(params.limit) > 100)) {
    throw new QuipuProtocolError("limit must be between 1 and 100");
  }
  optionalString(params, "branchId", "memory.zoom params");
}

function validateBranchCreate(params: Record<string, unknown>): void {
  rejectExtra(params, new Set(["name", "note", "parentBranchId"]), "memory.branch.create params");
  for (const key of ["name", "note", "parentBranchId"]) {
    optionalString(params, key, "memory.branch.create params");
  }
}

function validateBranchList(params: Record<string, unknown>): void {
  rejectExtra(params, new Set(["status"]), "memory.branch.list params");
  if ("status" in params && !["active", "merged", "aborted"].includes(String(params.status))) {
    throw new QuipuProtocolError("status must be active, merged, or aborted");
  }
}

function validateBranchRef(params: Record<string, unknown>): void {
  rejectExtra(params, new Set(["branchId"]), "memory.branch params");
  requireNonEmptyString(params.branchId, "branchId");
}

function validateBranchAbort(params: Record<string, unknown>): void {
  rejectExtra(
    params,
    new Set(["branchId", "distillFailure", "scope", "hypothesis", "rejectionReason", "wakeTriggers", "evidenceText"]),
    "memory.branch.abort params",
  );
  requireNonEmptyString(params.branchId, "branchId");
  optionalBoolean(params, "distillFailure", "memory.branch.abort params");
  if ("scope" in params) validateScope(params.scope);
  for (const key of ["hypothesis", "rejectionReason", "evidenceText"]) {
    optionalString(params, key, "memory.branch.abort params");
  }
  if ("wakeTriggers" in params) {
    const wt = params.wakeTriggers;
    if (!Array.isArray(wt) || wt.some((item) => typeof item !== "string")) {
      throw new QuipuProtocolError("wakeTriggers must be a list of strings");
    }
  }
}

const VALIDATORS: Record<QuipuMethod, (params: Record<string, unknown>) => void> = {
  "system.health": validateSystemHealth,
  "system.verify": validateSystemVerify,
  "memory.remember": validateRemember,
  "memory.retrieve": validateRetrieve,
  "memory.answer": validateAnswer,
  "memory.search": validateSearch,
  "memory.inspect": validateInspect,
  "memory.forget": validateForget,
  "memory.feedback": validateFeedback,
  "memory.core.get": validateCoreGet,
  "memory.core.update": validateCoreUpdate,
  "memory.core.consolidate": validateCoreConsolidate,
  "memory.sleep.run": validateSleepRun,
  "memory.metathink.run": validateMetathinkRun,
  "memory.world.sync": validateWorldSync,
  "memory.aggregate": validateAggregate,
  "memory.cartridge.export": validateCartridgeExport,
  "memory.cartridge.list": validateCartridgeList,
  "memory.preflight": validatePreflight,
  "memory.zoom": validateZoom,
  "memory.branch.create": validateBranchCreate,
  "memory.branch.list": validateBranchList,
  "memory.branch.diff": validateBranchRef,
  "memory.branch.merge": validateBranchRef,
  "memory.branch.abort": validateBranchAbort,
};

export function validateRpcParams(method: string, params: unknown = {}): asserts method is QuipuMethod {
  if (!METHOD_SET.has(method)) {
    throw new QuipuProtocolError(`unsupported method: ${method}`);
  }
  assertObject(params, "params");
  VALIDATORS[method as QuipuMethod](params);
}

export function validateJsonRpcRequest(request: unknown): asserts request is JsonRpcRequest {
  assertObject(request, "request");
  rejectExtra(request, new Set(["jsonrpc", "id", "method", "params"]), "request");
  if (request.jsonrpc !== "2.0") {
    throw new QuipuProtocolError("request.jsonrpc must be 2.0");
  }
  if (!("id" in request)) {
    throw new QuipuProtocolError("request.id is required");
  }
  if (typeof request.method !== "string") {
    throw new QuipuProtocolError("request.method must be a string");
  }
  validateRpcParams(request.method, request.params ?? {});
}

export function validateJsonRpcResponse(response: unknown): asserts response is JsonRpcResponse {
  assertObject(response, "response");
  rejectExtra(response, new Set(["jsonrpc", "id", "result", "error"]), "response");
  if (response.jsonrpc !== "2.0") {
    throw new QuipuProtocolError("response.jsonrpc must be 2.0");
  }
  if (!("id" in response)) {
    throw new QuipuProtocolError("response.id is required");
  }
  const hasResult = "result" in response;
  const hasError = "error" in response;
  if (hasResult === hasError) {
    throw new QuipuProtocolError("response must contain exactly one of result or error");
  }
  if (hasResult) {
    assertObject(response.result, "result");
  }
  if (hasError) {
    assertObject(response.error, "error");
    rejectExtra(response.error, new Set(["code", "message", "details"]), "error");
    if (!ERROR_CODES.has(String(response.error.code))) {
      throw new QuipuProtocolError("error.code is invalid");
    }
    requireNonEmptyString(response.error.message, "error.message");
    if ("details" in response.error) {
      assertObject(response.error.details, "error.details");
    }
  }
}

function jsonParams(params: Record<string, unknown>): JsonObject {
  return params as JsonObject;
}

function compactRecord(params: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined) out[key] = value;
  }
  return out;
}

export function buildLocalCommand(options: QuipuLocalOptions = {}): string[] {
  const binary = options.binary ?? process.env.QUIPU_CORE_BINARY ?? process.env.QUIPU_BIN ?? "quipu";
  const command = [binary];
  const dbPath = options.dbPath ?? process.env.QUIPU_DB_PATH;
  if (dbPath) command.push("--db", dbPath);
  if (options.encryptionKey) command.push("--encryption-key", options.encryptionKey);
  if (options.embeddingProvider) command.push("--embedding-provider", options.embeddingProvider);
  if (options.embeddingModel) command.push("--embedding-model", options.embeddingModel);
  if (options.embeddingUrl) command.push("--embedding-url", options.embeddingUrl);
  if (options.embeddingApiKey) command.push("--embedding-api-key", options.embeddingApiKey);
  if (options.vectorDimensions !== undefined) {
    command.push("--vector-dimensions", String(options.vectorDimensions));
  }
  if (options.rerankerUrl) command.push("--reranker-url", options.rerankerUrl);
  if (options.rerankerModel) command.push("--reranker-model", options.rerankerModel);
  if (options.rerankerApiKey) command.push("--reranker-api-key", options.rerankerApiKey);
  if (options.llmProvider) command.push("--llm-provider", options.llmProvider);
  if (options.llmModel) command.push("--llm-model", options.llmModel);
  if (options.llmBaseUrl) command.push("--llm-base-url", options.llmBaseUrl);
  if (options.llmApiKey) command.push("--llm-api-key", options.llmApiKey);
  if (options.cognitionMode) {
    command.push("--cognition-mode", options.cognitionMode === "llm_only" ? "llm-only" : options.cognitionMode);
  }
  if (options.background !== undefined) command.push("--background", options.background ? "on" : "off");
  if (options.consolidate !== undefined) command.push("--consolidate", options.consolidate ? "on" : "off");
  if (options.mounts) {
    for (const mountPath of options.mounts) {
      if (mountPath && mountPath.trim().length > 0) {
        command.push("--mount", mountPath.trim());
      }
    }
  }
  if (options.workspaceRoot && options.workspaceRoot.trim().length > 0) {
    command.push("--workspace-root", options.workspaceRoot.trim());
  }
  command.push("serve-stdio");
  if (options.readOnly) command.push("--read-only");
  return command;
}

export function buildDashboardCommand(options: QuipuDashboardOptions = {}): string[] {
  const binary = options.binary ?? process.env.QUIPU_CORE_BINARY ?? process.env.QUIPU_BIN ?? "quipu";
  const command = [binary];
  const dbPath = options.dbPath ?? process.env.QUIPU_DB_PATH;
  if (dbPath) command.push("--db", dbPath);
  if (options.encryptionKey) command.push("--encryption-key", options.encryptionKey);
  if (options.mounts) {
    for (const mountPath of options.mounts) {
      if (mountPath && mountPath.trim().length > 0) {
        command.push("--mount", mountPath.trim());
      }
    }
  }
  if (options.workspaceRoot && options.workspaceRoot.trim().length > 0) {
    command.push("--workspace-root", options.workspaceRoot.trim());
  }
  command.push("dashboard");
  if (options.readOnly) command.push("--read-only");
  if (options.host) command.push("--host", options.host);
  if (options.port !== undefined) command.push("--port", String(options.port));
  if (options.open) command.push("--open");
  return command;
}

function defaultLocalCommand(options: QuipuLocalOptions = {}): string[] {
  return buildLocalCommand(options);
}

const READ_ONLY_MUTATING_METHODS = new Set<QuipuMethod>([
  "memory.remember",
  "memory.feedback",
  "memory.core.update",
  "memory.core.consolidate",
  "memory.sleep.run",
  "memory.metathink.run",
  "memory.cartridge.export",
  "memory.branch.create",
  "memory.branch.merge",
  "memory.branch.abort",
]);

function normalizeRetrievalWireParams(
  rawParams: Record<string, unknown>,
  readOnly: boolean,
): Record<string, unknown> {
  const params: Record<string, unknown> = compactRecord(rawParams);
  let optionsObj: Record<string, unknown> | undefined =
    params.options && typeof params.options === "object" && !Array.isArray(params.options)
      ? compactRecord(params.options as Record<string, unknown>)
      : undefined;

  if (typeof params.thinkingMode === "string") {
    optionsObj = { ...(optionsObj ?? {}) };
    if (optionsObj.thinkingMode === undefined) {
      optionsObj.thinkingMode = params.thinkingMode;
    }
    delete params.thinkingMode;
  }

  if (readOnly) {
    optionsObj = { ...(optionsObj ?? {}) };
    if (optionsObj.logRetrieval === undefined) optionsObj.logRetrieval = false;
    if (optionsObj.logAudit === undefined) optionsObj.logAudit = false;
  }

  if (optionsObj !== undefined) {
    params.options = optionsObj;
  }

  if (params.time && typeof params.time === "object" && !Array.isArray(params.time)) {
    const timeObj = compactRecord(params.time as Record<string, unknown>);
    if ("eventStart" in timeObj) {
      if (timeObj.eventWindowStart === undefined) timeObj.eventWindowStart = timeObj.eventStart;
      delete timeObj.eventStart;
    }
    if ("eventEnd" in timeObj) {
      if (timeObj.eventWindowEnd === undefined) timeObj.eventWindowEnd = timeObj.eventEnd;
      delete timeObj.eventEnd;
    }
    params.time = timeObj;
  }

  return params;
}

type PendingCall = {
  resolve: (response: JsonRpcResponse) => void;
  reject: (error: Error) => void;
  timer: ReturnType<typeof setTimeout>;
};

function rpcIdKey(id: JsonRpcId): string {
  if (id === null) return "null";
  return `${typeof id}:${String(id)}`;
}

export class QuipuUnixSocketTransport {
  private readonly socketPath: string;
  private readonly timeoutMs: number;
  private socket?: Socket;
  private lines?: Interface;
  private connectPromise?: Promise<Socket>;
  private pending = new Map<string, PendingCall>();

  constructor(socketPath: string, options: { timeoutMs?: number } = {}) {
    this.socketPath = socketPath;
    this.timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  }

  async call(request: JsonRpcRequest): Promise<JsonRpcResponse> {
    const socket = await this.ensureConnected();
    const key = rpcIdKey(request.id);
    if (this.pending.has(key)) {
      throw new Error(`Duplicate in-flight JSON-RPC id: ${String(request.id)}`);
    }
    return new Promise<JsonRpcResponse>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(key);
        reject(new Error(`Timed out after ${this.timeoutMs}ms waiting for Quipu socket response`));
      }, this.timeoutMs);
      this.pending.set(key, { resolve, reject, timer });
      socket.write(`${JSON.stringify(request)}\n`, (err) => {
        if (err) {
          clearTimeout(timer);
          this.pending.delete(key);
          reject(err);
        }
      });
    });
  }

  close(): void {
    this.lines?.close();
    this.lines = undefined;
    if (this.socket) {
      this.socket.destroy();
      this.socket = undefined;
    }
    this.connectPromise = undefined;
    this.rejectAll(new Error("Quipu Unix socket transport closed"));
  }

  private ensureConnected(): Promise<Socket> {
    if (this.socket && !this.socket.destroyed && this.socket.writable) {
      return Promise.resolve(this.socket);
    }
    if (this.connectPromise) return this.connectPromise;

    this.connectPromise = new Promise<Socket>((resolve, reject) => {
      const socket = createConnection(this.socketPath);
      const onConnectError = (err: Error) => {
        this.connectPromise = undefined;
        socket.destroy();
        reject(err);
      };
      socket.once("error", onConnectError);
      socket.once("connect", () => {
        socket.removeListener("error", onConnectError);
        this.socket = socket;
        this.connectPromise = undefined;
        const lines = createInterface({ input: socket });
        this.lines = lines;
        lines.on("line", (line) => this.handleLine(line));
        socket.on("error", (err) => this.handleDisconnect(err));
        socket.on("close", () => this.handleDisconnect(new Error("Quipu Unix socket closed")));
        resolve(socket);
      });
    });

    return this.connectPromise;
  }

  private handleLine(line: string): void {
    if (!line.trim()) return;
    let parsed: unknown;
    try {
      parsed = JSON.parse(line);
      validateJsonRpcResponse(parsed);
    } catch (error) {
      this.rejectAll(error instanceof Error ? error : new Error(String(error)));
      return;
    }
    const key = rpcIdKey(parsed.id);
    const entry = this.pending.get(key);
    if (!entry) return;
    clearTimeout(entry.timer);
    this.pending.delete(key);
    entry.resolve(parsed);
  }

  private handleDisconnect(error: Error): void {
    this.lines?.close();
    this.lines = undefined;
    this.socket = undefined;
    this.connectPromise = undefined;
    this.rejectAll(error);
  }

  private rejectAll(error: Error): void {
    for (const entry of this.pending.values()) {
      clearTimeout(entry.timer);
      entry.reject(error);
    }
    this.pending.clear();
  }
}

export class QuipuHttpTransport {
  private readonly url: string;
  private readonly timeoutMs: number;
  private readonly headers: Record<string, string>;

  constructor(url: string, options: QuipuHttpOptions = {}) {
    this.url = url;
    this.timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    this.headers = options.headers ?? {};
  }

  async call(request: JsonRpcRequest): Promise<JsonRpcResponse> {
    const res = await fetch(this.url, {
      method: "POST",
      headers: { "content-type": "application/json", ...this.headers },
      body: JSON.stringify(request),
      signal: AbortSignal.timeout(this.timeoutMs),
    });
    const parsed = (await res.json()) as unknown;
    validateJsonRpcResponse(parsed);
    if (parsed.id !== request.id) {
      throw new Error(`Quipu HTTP response id mismatch: expected ${String(request.id)}, got ${String(parsed.id)}`);
    }
    return parsed;
  }

  close(): void {}
}

export class QuipuStdioTransport {
  private readonly command: string[];
  private readonly timeoutMs: number;
  private readonly socketPath?: string;
  private socketTransport?: QuipuUnixSocketTransport;
  private process?: ReturnType<typeof spawn>;
  private lines?: Interface;
  private stderrTail = "";
  private exitError?: Error;
  private pending = new Map<string, PendingCall>();

  constructor(command: string[], options: { timeoutMs?: number; socketPath?: string } = {}) {
    this.command = command;
    this.timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    this.socketPath = options.socketPath;
  }

  async call(request: JsonRpcRequest): Promise<JsonRpcResponse> {
    if (!this.process && this.socketPath && existsSync(this.socketPath)) {
      if (!this.socketTransport) {
        this.socketTransport = new QuipuUnixSocketTransport(this.socketPath, { timeoutMs: this.timeoutMs });
      }
      try {
        return await this.socketTransport.call(request);
      } catch (err) {
        const code = (err as NodeJS.ErrnoException)?.code;
        if (code === "ECONNREFUSED" || code === "ENOENT") {
          this.socketTransport.close();
          this.socketTransport = undefined;
        } else {
          throw err;
        }
      }
    }

    const child = this.ensureProcess();
    if (this.exitError || !child.stdin || !child.stdin.writable) {
      throw this.exitError ?? new Error(this.formatFailure("Quipu process stdin is closed"));
    }

    const key = rpcIdKey(request.id);
    if (this.pending.has(key)) {
      throw new Error(`Duplicate in-flight JSON-RPC id: ${String(request.id)}`);
    }

    return new Promise<JsonRpcResponse>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(key);
        reject(new Error(`Timed out after ${this.timeoutMs}ms waiting for Quipu response`));
      }, this.timeoutMs);
      this.pending.set(key, { resolve, reject, timer });
      child.stdin!.write(`${JSON.stringify(request)}\n`, (err) => {
        if (err) {
          clearTimeout(timer);
          this.pending.delete(key);
          reject(this.exitError ?? err);
        }
      });
    });
  }

  close(): void {
    this.socketTransport?.close();
    this.socketTransport = undefined;
    if (this.process) {
      this.process.stdin?.end();
      if (!this.process.killed) {
        this.process.kill();
      }
    }
    this.lines?.close();
    this.process = undefined;
    this.lines = undefined;
    this.exitError = undefined;
    this.rejectAll(new Error("Quipu stdio transport closed"));
  }

  private ensureProcess(): ReturnType<typeof spawn> {
    if (this.process) return this.process;
    const [command, ...args] = this.command;
    if (!command) {
      throw new Error("Quipu stdio command cannot be empty");
    }
    this.stderrTail = "";
    this.exitError = undefined;

    const child = spawn(command, args, { stdio: ["pipe", "pipe", "pipe"] });
    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (chunk: string) => {
      this.stderrTail += chunk;
      if (this.stderrTail.length > MAX_STDERR_CHARS) {
        this.stderrTail = this.stderrTail.slice(-MAX_STDERR_CHARS);
      }
    });

    child.on("error", (err) => {
      const wrapped = new Error(this.formatFailure(`Failed to start Quipu process (${err.message})`));
      this.exitError = wrapped;
      this.rejectAll(wrapped);
    });

    child.on("exit", (code, signal) => {
      const wrapped = new Error(
        this.formatFailure(`Quipu process exited with code ${code ?? "null"} signal ${signal ?? "null"}`),
      );
      this.exitError = wrapped;
      this.process = undefined;
      this.lines?.close();
      this.lines = undefined;
      this.rejectAll(wrapped);
    });

    const lines = createInterface({ input: child.stdout });
    lines.on("line", (line) => {
      if (!line.trim()) return;
      let parsed: unknown;
      try {
        parsed = JSON.parse(line);
        validateJsonRpcResponse(parsed);
      } catch (error) {
        this.rejectAll(error instanceof Error ? error : new Error(String(error)));
        return;
      }
      const key = rpcIdKey(parsed.id);
      const entry = this.pending.get(key);
      if (!entry) return;
      clearTimeout(entry.timer);
      this.pending.delete(key);
      entry.resolve(parsed);
    });

    this.process = child;
    this.lines = lines;
    return child;
  }

  private formatFailure(prefix: string): string {
    const stderr = this.stderrTail.trim();
    return stderr ? `${prefix}: ${stderr}` : prefix;
  }

  private rejectAll(error: Error): void {
    for (const entry of this.pending.values()) {
      clearTimeout(entry.timer);
      entry.reject(error);
    }
    this.pending.clear();
  }
}

export class Quipu {
  private transport?: QuipuTransport;
  private closeTransport?: () => void;
  private readonly readOnly: boolean;
  private nextId = 1;

  constructor(
    transport?: QuipuTransport,
    closeTransport?: () => void,
    options: { readOnly?: boolean } = {},
  ) {
    this.readOnly = Boolean(options.readOnly);
    if (transport) {
      this.transport = transport;
      this.closeTransport = closeTransport;
    } else {
      const local = new QuipuStdioTransport(defaultLocalCommand(), {
        socketPath: resolveSocketPath(),
      });
      this.transport = (request) => local.call(request);
      this.closeTransport = () => local.close();
    }
  }

  static async local(options?: string[] | QuipuLocalOptions): Promise<Quipu> {
    if (Array.isArray(options)) return Quipu.stdio(options);
    if (options?.command) {
      return Quipu.stdio(options.command, {
        timeoutMs: options.timeoutMs,
        readOnly: options.readOnly,
      });
    }
    const transport = new QuipuStdioTransport(defaultLocalCommand(options), {
      timeoutMs: options?.timeoutMs,
      socketPath: resolveSocketPath({ dbPath: options?.dbPath, socketPath: options?.socketPath }),
    });
    return new Quipu(
      (request) => transport.call(request),
      () => transport.close(),
      { readOnly: options?.readOnly },
    );
  }

  static stdio(command: string[], options: { timeoutMs?: number; readOnly?: boolean } = {}): Quipu {
    const transport = new QuipuStdioTransport(command, options);
    return new Quipu((request) => transport.call(request), () => transport.close(), {
      readOnly: options.readOnly,
    });
  }

  static unix(socketPath: string, options: { timeoutMs?: number; readOnly?: boolean } = {}): Quipu {
    const transport = new QuipuUnixSocketTransport(socketPath, options);
    return new Quipu((request) => transport.call(request), () => transport.close(), {
      readOnly: options.readOnly,
    });
  }

  static http(url: string, options: QuipuHttpOptions = {}): Quipu {
    const transport = new QuipuHttpTransport(url, options);
    return new Quipu((request) => transport.call(request), () => transport.close(), {
      readOnly: options.readOnly,
    });
  }

  close(): void {
    this.closeTransport?.();
  }

  async call<T extends JsonObject = JsonObject>(method: QuipuMethod, params: Record<string, unknown> = {}): Promise<T> {
    validateRpcParams(method, params);
    if (this.readOnly) {
      const isNonDryForget = method === "memory.forget" && params.dryRun !== true;
      const isNonDryWorldSync = method === "memory.world.sync" && params.dryRun !== true;
      if (READ_ONLY_MUTATING_METHODS.has(method) || isNonDryForget || isNonDryWorldSync) {
        throw new QuipuProtocolError(`Cannot call mutating method ${method} on a read-only Quipu client`);
      }
    }
    const wireParams =
      method === "memory.retrieve" || method === "memory.answer"
        ? normalizeRetrievalWireParams(params, this.readOnly)
        : params;
    if (!this.transport) {
      throw new Error("Quipu transport is not configured");
    }
    const request: JsonRpcRequest = {
      jsonrpc: "2.0",
      id: `ts_${this.nextId}`,
      method,
      params: jsonParams(wireParams),
    };
    this.nextId += 1;
    const response = await this.transport(request);
    validateJsonRpcResponse(response);
    if ("error" in response) {
      throw new QuipuRpcError(response.error.code, response.error.message, response.error.details);
    }
    return response.result as T;
  }

  health(): Promise<JsonObject> {
    return this.call("system.health", {});
  }

  verify(params: VerifyParams = {}): Promise<VerifyResult> {
    return this.call<VerifyResult>("system.verify", compactRecord(params as Record<string, unknown>));
  }

  remember(request: RememberRequest): Promise<JsonObject> {
    return this.call("memory.remember", compactRecord(request as Record<string, unknown>));
  }

  retrieve(request: RetrieveRequest): Promise<JsonObject> {
    return this.call("memory.retrieve", compactRecord(request as Record<string, unknown>));
  }

  answer(request: AnswerRequest): Promise<JsonObject> {
    return this.call("memory.answer", compactRecord(request as Record<string, unknown>));
  }

  search(request: Record<string, unknown>): Promise<JsonObject> {
    return this.call("memory.search", request);
  }

  inspect(request: Record<string, unknown>): Promise<JsonObject> {
    return this.call("memory.inspect", request);
  }

  forget(request: Record<string, unknown>): Promise<JsonObject> {
    return this.call("memory.forget", request);
  }

  feedback(request: FeedbackParams): Promise<FeedbackResult> {
    return this.call<FeedbackResult>("memory.feedback", compactRecord(request as Record<string, unknown>));
  }

  coreGet(request: Record<string, unknown>): Promise<JsonObject> {
    return this.call("memory.core.get", request);
  }

  coreUpdate(request: Record<string, unknown>): Promise<JsonObject> {
    return this.call("memory.core.update", request);
  }

  coreConsolidate(params: CoreConsolidateParams = {}): Promise<CoreConsolidateResult> {
    return this.call<CoreConsolidateResult>("memory.core.consolidate", compactRecord(params as Record<string, unknown>));
  }

  sleepRun(params: SleepRunParams = {}): Promise<SleepRunResult> {
    return this.call<SleepRunResult>("memory.sleep.run", compactRecord(params as Record<string, unknown>));
  }

  metathinkRun(params: MetathinkRunParams = {}): Promise<MetathinkRunResult> {
    return this.call<MetathinkRunResult>("memory.metathink.run", compactRecord(params as Record<string, unknown>));
  }

  worldSync(params: WorldSyncParams = {}): Promise<JsonObject> {
    return this.call("memory.world.sync", compactRecord(params as Record<string, unknown>));
  }

  aggregate(params: AggregateParams = {}): Promise<JsonObject> {
    return this.call("memory.aggregate", compactRecord(params as Record<string, unknown>));
  }

  cartridgeExport(params: CartridgeExportParams): Promise<JsonObject> {
    return this.call("memory.cartridge.export", compactRecord(params as Record<string, unknown>));
  }

  cartridgeList(params: CartridgeListParams = {}): Promise<JsonObject> {
    return this.call("memory.cartridge.list", compactRecord(params as Record<string, unknown>));
  }

  preflight(params: PreflightParams): Promise<JsonObject> {
    return this.call("memory.preflight", compactRecord(params as Record<string, unknown>));
  }

  zoom(params: ZoomParams): Promise<JsonObject> {
    return this.call("memory.zoom", compactRecord(params as Record<string, unknown>));
  }

  branchCreate(params: BranchCreateParams = {}): Promise<JsonObject> {
    return this.call("memory.branch.create", compactRecord(params as Record<string, unknown>));
  }

  branchList(params: BranchListParams = {}): Promise<JsonObject> {
    return this.call("memory.branch.list", compactRecord(params as Record<string, unknown>));
  }

  branchDiff(branchId: string): Promise<JsonObject> {
    return this.call("memory.branch.diff", { branchId });
  }

  branchMerge(branchId: string): Promise<JsonObject> {
    return this.call("memory.branch.merge", { branchId });
  }

  branchAbort(params: BranchAbortParams): Promise<JsonObject> {
    return this.call("memory.branch.abort", compactRecord(params as Record<string, unknown>));
  }
}
