//! General cognitive memory algorithms:
//! 1. De-lexicalized structural mechanism extraction (`Mechanism` nodes) and
//!    domain-neutral causal operator isomorphism matching for zero-overlap
//!    analogical transfer.
//! 2. Epistemic frontier tracking (`Hypothesis` nodes: `open` + `falsified`)
//!    and reverse prospective wakeup matching (`ILLUMINATES`).
//! 3. Contrastive multi-factor causal rule induction (`CausalRule` nodes),
//!    boundary exception discovery (`ANOMALY_OF`), and chronological
//!    bitemporal regime-shift refactoring (`SUPERSEDES`, `validFrom`/`validTo`).
//! 4. Cross-cluster Maximal Marginal Relevance (MMR) & constraint salience
//!    scoring for `thinkingMode: "expansive"` structural hole bridging.
//!
//! Pure algorithmic module: touches no storage or network directly. All outputs
//! are allocated from the caller-supplied `arena`.
const std = @import("std");

pub const prompt_version = "quipu.cognition.v2";

pub const CognitionMode = enum {
    auto,
    llm_only,
    deterministic,

    pub fn parse(raw: ?[]const u8) ?CognitionMode {
        const text = std.mem.trim(u8, raw orelse return .auto, " \t\r\n");
        if (text.len == 0 or std.ascii.eqlIgnoreCase(text, "auto")) return .auto;
        if (std.ascii.eqlIgnoreCase(text, "llm_only") or
            std.ascii.eqlIgnoreCase(text, "llm-only") or
            std.ascii.eqlIgnoreCase(text, "llm"))
        {
            return .llm_only;
        }
        if (std.ascii.eqlIgnoreCase(text, "deterministic") or
            std.ascii.eqlIgnoreCase(text, "offline"))
        {
            return .deterministic;
        }
        return null;
    }

    pub fn asString(self: CognitionMode) []const u8 {
        return switch (self) {
            .auto => "auto",
            .llm_only => "llm_only",
            .deterministic => "deterministic",
        };
    }
};

// ---------------------------------------------------------------------------
// Privacy & Raw Trajectory Input Types

pub const PrivacyClass = enum(u8) {
    public = 0,
    normal = 1,
    private = 2,
    secret = 3,

    pub fn parse(raw: ?[]const u8) PrivacyClass {
        const text = std.mem.trim(u8, raw orelse return .normal, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(text, "public")) return .public;
        if (std.ascii.eqlIgnoreCase(text, "private")) return .private;
        if (std.ascii.eqlIgnoreCase(text, "secret")) return .secret;
        return .normal;
    }

    pub fn asString(self: PrivacyClass) []const u8 {
        return switch (self) {
            .public => "public",
            .normal => "normal",
            .private => "private",
            .secret => "secret",
        };
    }

    pub fn strictest(left: PrivacyClass, right: PrivacyClass) PrivacyClass {
        return if (@intFromEnum(left) >= @intFromEnum(right)) left else right;
    }

    /// Cross-project analogical transfer is strictly forbidden for `private`
    /// and `secret` memories.
    pub fn allowsCrossProject(self: PrivacyClass) bool {
        return switch (self) {
            .public, .normal => true,
            .private, .secret => false,
        };
    }
};

pub const RawNodeKind = enum {
    message,
    tool_call,
    observation,
};

pub const RawItem = struct {
    qid: []const u8,
    kind: RawNodeKind,
    role: []const u8 = "user",
    text: []const u8,
    tool_name: ?[]const u8 = null,
    input_json: ?[]const u8 = null,
    output_json: ?[]const u8 = null,
    status: ?[]const u8 = null,
    error_text: ?[]const u8 = null,
    obs_type: ?[]const u8 = null,
    timestamp: ?[]const u8 = null,
    privacy_class: PrivacyClass = .normal,
};

pub const TurnEpisode = struct {
    turn_qid: []const u8,
    episode_qid: ?[]const u8 = null,
    session_qid: ?[]const u8 = null,
    session_id: ?[]const u8 = null,
    timestamp: ?[]const u8 = null,
    privacy_class: PrivacyClass = .normal,
    seq: usize = 0,
    items: []const RawItem = &.{},
};

// ---------------------------------------------------------------------------
// Output Cognitive Artifacts

pub const InducedMechanism = struct {
    abstract_pattern: []const u8,
    structural_tags: []const []const u8,
    op_mask: u16,
    text: []const u8,
    search_text: []const u8,
    privacy_class: PrivacyClass,
    created_at: ?[]const u8,
    evidence_qids: []const []const u8,
    exemplifies_qids: []const []const u8,
};

pub const HypothesisState = enum {
    open,
    falsified,

    pub fn asString(self: HypothesisState) []const u8 {
        return switch (self) {
            .open => "open",
            .falsified => "falsified",
        };
    }
};

pub const InducedHypothesis = struct {
    state: HypothesisState,
    text: []const u8,
    search_text: []const u8,
    rejection_reason: ?[]const u8 = null,
    wake_triggers: []const []const u8 = &.{},
    illuminated_by_qids: []const []const u8 = &.{},
    evidence_qids: []const []const u8 = &.{},
    created_at: ?[]const u8 = null,
    privacy_class: PrivacyClass = .normal,
    turn_seq: usize = 0,
};

pub const BoundaryException = struct {
    condition: []const u8,
    outcome: []const u8,
    observed_at: ?[]const u8 = null,
    evidence_qids: []const []const u8,
};

pub const InducedCausalRule = struct {
    rule_key: []const u8,
    rule_kind: []const u8 = "causal_law", // "causal_law" or "invariant"
    antecedent_factors: []const []const u8,
    outcome: []const u8,
    state: []const u8, // "current" or "superseded"
    valid_from: ?[]const u8,
    valid_to: ?[]const u8,
    base_text: []const u8,
    text: []const u8,
    search_text: []const u8,
    support_count: usize,
    contrast_count: usize,
    boundary_exceptions: []const BoundaryException = &.{},
    anomaly_qids: []const []const u8 = &.{},
    evidence_qids: []const []const u8,
    /// Index into `ScopeAnalysis.rules` of the earlier rule this rule supersedes.
    supersedes_rule_index: ?usize = null,
    privacy_class: PrivacyClass = .normal,
};

pub const ScopeAnalysis = struct {
    mechanisms: []InducedMechanism = &.{},
    hypotheses: []InducedHypothesis = &.{},
    rules: []InducedCausalRule = &.{},
};

pub const InducedPlaybook = struct {
    playbook_key: []const u8,
    title: []const u8,
    text: []const u8,
    search_text: []const u8,
    trigger_pattern: []const u8,
    preconditions: []const []const u8 = &.{},
    steps: []const []const u8 = &.{},
    avoidance_notes: []const []const u8 = &.{},
    verification_check: []const u8 = "",
    evidence_qids: []const []const u8 = &.{},
    created_at: ?[]const u8 = null,
    privacy_class: PrivacyClass = .normal,
};

pub const ScopedClaimInput = struct {
    qid: []const u8,
    label: []const u8,
    state: []const u8 = "current",
    slot_key: ?[]const u8 = null,
    subject: ?[]const u8 = null,
    attribute: ?[]const u8 = null,
    value: ?[]const u8 = null,
    text: []const u8,
    antecedent_factors: []const []const u8 = &.{},
    outcome: ?[]const u8 = null,
    boundary_exception_conditions: []const []const u8 = &.{},
    boundary_exception_evidence_qids: []const []const u8 = &.{},
    superseded_by_qid: ?[]const u8 = null,
    supersedes_qids: []const []const u8 = &.{},
    evidence_qids: []const []const u8 = &.{},
    timestamp: ?[]const u8 = null,
    privacy_class: PrivacyClass = .normal,
};

pub const ExistingContradictionInput = struct {
    qid: []const u8,
    tension_key: ?[]const u8 = null,
    resolution_state: []const u8 = "unresolved",
    resolution_qid: ?[]const u8 = null,
    claim_a_qid: ?[]const u8 = null,
    claim_b_qid: ?[]const u8 = null,
    evidence_qids: []const []const u8 = &.{},
    tension_summary: []const u8 = "",
    disambiguation_question: []const u8 = "",
    created_at: ?[]const u8 = null,
    privacy_class: PrivacyClass = .normal,
};

pub const InducedContradiction = struct {
    tension_key: []const u8,
    resolved: bool = false,
    resolution_qid: ?[]const u8 = null,
    claim_a_qid: ?[]const u8 = null,
    claim_b_qid: ?[]const u8 = null,
    tension_summary: []const u8,
    disambiguation_question: []const u8,
    text: []const u8,
    search_text: []const u8,
    evidence_qids: []const []const u8,
    created_at: ?[]const u8 = null,
    privacy_class: PrivacyClass = .normal,
};

pub fn playbookUtilityFromBeta(alpha_success: f64, beta_failure: f64) f64 {
    const a = @max(alpha_success, 0.01);
    const b = @max(beta_failure, 0.01);
    const denom = a + b;
    if (denom <= 0.0) return 0.0;
    const diff = (a - b) / denom;
    if (diff >= 0.0) {
        return std.math.clamp(diff * 0.45, 0.0, 0.5);
    }
    return std.math.clamp(diff, -1.0, 0.0);
}

/// Top-level entry point: analyzes all live chronological `turns` in one scope.
pub fn analyzeScope(arena: std.mem.Allocator, turns: []const TurnEpisode) !ScopeAnalysis {
    const mechanisms = try extractMechanisms(arena, turns);
    const hypotheses = try extractAndMatchHypotheses(arena, turns);
    const episodes = try extractOutcomeEpisodes(arena, turns);
    const rules = try induceCausalRules(arena, episodes);
    return .{
        .mechanisms = mechanisms,
        .hypotheses = hypotheses,
        .rules = rules,
    };
}

// ---------------------------------------------------------------------------
// 1. Causal Operator Algebra & De-Lexicalized Structural Signatures

pub const CausalOp = enum(u4) {
    advance_state = 0,
    before_gate = 1,
    verify_ack = 2,
    retry_timeout = 3,
    duplicate_drift = 4,
    two_phase_hold = 5,
    release_drop = 6,
    concurrent_race = 7,
    feedback_delay = 8,
    oscillation = 9,
    damping_hold = 10,
    capacity_exhaust = 11,
    abort_partial = 12,
    stale_overwrite = 13,
    stampede_herd = 14,
    coalesce_jitter = 15,

    pub fn bit(self: CausalOp) u16 {
        return @as(u16, 1) << @intFromEnum(self);
    }

    pub fn tagName(self: CausalOp) []const u8 {
        return switch (self) {
            .advance_state => "op_advance_state",
            .before_gate => "op_before_gate",
            .verify_ack => "op_verify_ack",
            .retry_timeout => "op_retry_timeout",
            .duplicate_drift => "op_duplicate_drift",
            .two_phase_hold => "op_two_phase_hold",
            .release_drop => "op_release_drop",
            .concurrent_race => "op_concurrent_race",
            .feedback_delay => "op_feedback_delay",
            .oscillation => "op_oscillation",
            .damping_hold => "op_damping_hold",
            .capacity_exhaust => "op_capacity_exhaust",
            .abort_partial => "op_abort_partial",
            .stale_overwrite => "op_stale_overwrite",
            .stampede_herd => "op_stampede_herd",
            .coalesce_jitter => "op_coalesce_jitter",
        };
    }
};

pub fn hasOp(mask: u16, op: CausalOp) bool {
    return (mask & op.bit()) != 0;
}

pub const StructuralSignature = struct {
    op_mask: u16 = 0,
    composite_tags: []const []const u8 = &.{},
    all_tags: []const []const u8 = &.{},
    abstract_pattern: []const u8 = "",
    delexicalized_summary: []const u8 = "",
    search_text: []const u8 = "",
    has_failure_cue: bool = false,
    has_causal_or_fix_cue: bool = false,
};

const TopologyTemplate = struct {
    tag: []const u8,
    pattern: []const u8,
    summary: []const u8,
    is_intervention: bool,
};

const topology_templates = [_]TopologyTemplate{
    .{
        .tag = "premature_progress_advance_before_ack",
        .pattern = "[ProgressCursor] --(advances_prior_to_confirmation)--> [UnverifiedStateCommit]",
        .summary = "Progress state or cursor advances before downstream validation or acknowledgment completes.",
        .is_intervention = false,
    },
    .{
        .tag = "retry_amplification_duplicate_effect",
        .pattern = "[TransientTimeoutOrRetry] --(replays_unacknowledged_transition)--> [DuplicateOrCorruptEffect]",
        .summary = "Retries, timeouts, or backpressure replay or skip unconfirmed transitions, producing duplicate or corrupted downstream effects.",
        .is_intervention = false,
    },
    .{
        .tag = "two_phase_commit_ack_gate",
        .pattern = "[TwoPhaseLeaseGate] --(holds_tentative_reservation_until_ack)--> [IdempotentCommit]",
        .summary = "Gate state advancement behind a two-phase lease or tentative reservation that commits only after downstream confirmation or idempotency acknowledgment.",
        .is_intervention = true,
    },
    .{
        .tag = "delayed_feedback_oscillation",
        .pattern = "[DelayedFeedbackSignal] --(overcorrects_on_lagged_measurement)--> [ControlOscillation]",
        .summary = "Reactive controller acts on delayed or windowed feedback measurements, causing overshoot, thrashing, or oscillation.",
        .is_intervention = false,
    },
    .{
        .tag = "deadband_holdoff_stabilizer",
        .pattern = "[DeadbandHoldoffFilter] --(dampens_transient_swings)--> [StableEquilibrium]",
        .summary = "Stabilize delayed feedback loops with a deadband threshold, hysteresis window, cooldown holdoff, or smoothed signal damping.",
        .is_intervention = true,
    },
    .{
        .tag = "early_guard_release_before_flush_race",
        .pattern = "[GuardHolder] --(releases_exclusivity_before_completion)--> [ConcurrentStateRace]",
        .summary = "Releasing a synchronization guard, lock, or seal prior to completion/flush exposes partial state to concurrent readers or writers.",
        .is_intervention = false,
    },
    .{
        .tag = "scoped_lifetime_barrier_sync",
        .pattern = "[ScopedBarrierGuard] --(retains_guard_across_flush_boundary)--> [AtomicVisibility]",
        .summary = "Extend guard or lease lifetime across the full flush/completion barrier before releasing access.",
        .is_intervention = true,
    },
    .{
        .tag = "bounded_capacity_exhaustion_under_retry",
        .pattern = "[BoundedPool] --(saturates_under_blocking_retries)--> [ResourceExhaustionDeadlock]",
        .summary = "Bounded pool, queue, or capacity saturates under retries or concurrent contention, causing starvation or deadlock.",
        .is_intervention = false,
    },
    .{
        .tag = "bounded_admission_backpressure_shedding",
        .pattern = "[BulkheadAdmissionGate] --(sheds_or_isolates_overload)--> [BoundedLatency]",
        .summary = "Enforce bounded admission control, bulkhead pool isolation, or explicit backpressure/load shedding.",
        .is_intervention = true,
    },
    .{
        .tag = "stale_state_on_abort_rollback",
        .pattern = "[AbortedTransition] --(leaves_uncleaned_side_effect)--> [StaleStateDivergence]",
        .summary = "Partial mutation or cached side effect survives an abort, cancellation, or rollback, leaving stale divergent state.",
        .is_intervention = false,
    },
    .{
        .tag = "copy_on_write_compensating_cleanup",
        .pattern = "[ShadowCopySwap] --(discards_aborted_staging_atomically)--> [ConsistentRollback]",
        .summary = "Isolate mutations in a shadow/copy-on-write buffer or run idempotent compensating invalidation on abort.",
        .is_intervention = true,
    },
    .{
        .tag = "uncoordinated_concurrent_mutation",
        .pattern = "[StaleAuthority] --(clobbers_newer_state_out_of_order)--> [LostUpdateSplitBrain]",
        .summary = "Delayed, reordered, or stale concurrent actor overwrites newer state without monotonic authority validation.",
        .is_intervention = false,
    },
    .{
        .tag = "monotonic_fencing_epoch_validation",
        .pattern = "[MonotonicEpochFence] --(rejects_stale_generation_writes)--> [LinearizableMutation]",
        .summary = "Attach monotonic fencing tokens, generation epochs, or compare-and-swap version checks to reject stale writes.",
        .is_intervention = true,
    },
    .{
        .tag = "synchronized_expiry_stampede",
        .pattern = "[SynchronizedExpiryOrWakeup] --(triggers_simultaneous_redundant_work)--> [DownstreamOverloadStampede]",
        .summary = "Synchronized expiration, miss, or wakeup causes many concurrent actors to trigger redundant expensive work simultaneously.",
        .is_intervention = false,
    },
    .{
        .tag = "singleflight_coalescing_jitter",
        .pattern = "[SingleflightCoalescerWithJitter] --(deduplicates_inflight_and_desynchronizes_intervals)--> [SmoothedLoad]",
        .summary = "Coalesce concurrent in-flight work behind a single leader/promise and add randomized jitter to desynchronize periodic renewals.",
        .is_intervention = true,
    },
};

fn containsPhraseIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    return std.ascii.indexOfIgnoreCase(haystack, needle) != null;
}

fn hasWordPrefix(tokens: []const []const u8, prefixes: []const []const u8) bool {
    for (tokens) |tok| {
        for (prefixes) |prefix| {
            if (std.mem.startsWith(u8, tok, prefix)) return true;
        }
    }
    return false;
}

fn hasExactWord(tokens: []const []const u8, words: []const []const u8) bool {
    for (tokens) |tok| {
        for (words) |w| {
            if (std.mem.eql(u8, tok, w)) return true;
        }
    }
    return false;
}

/// Tokenizes `text` into lowercase ASCII alphanumeric words (splitting on
/// punctuation, hyphens, underscores, brackets, and whitespace).
pub fn tokenizeLowerWords(arena: std.mem.Allocator, text: []const u8) ![][]const u8 {
    var out = std.ArrayList([]const u8).empty;
    var buf = try arena.alloc(u8, text.len);
    for (text, 0..) |b, i| buf[i] = std.ascii.toLower(b);

    var start: ?usize = null;
    for (buf, 0..) |b, i| {
        const is_word = std.ascii.isAlphanumeric(b);
        if (is_word) {
            if (start == null) start = i;
        } else if (start) |s| {
            try out.append(arena, buf[s..i]);
            start = null;
        }
    }
    if (start) |s| try out.append(arena, buf[s..]);
    return out.toOwnedSlice(arena);
}

/// Extracts primitive causal operators and domain-neutral structural topology
/// tags from any natural-language or trajectory text.
pub fn extractStructuralSignature(arena: std.mem.Allocator, text: []const u8) !StructuralSignature {
    const tokens = try tokenizeLowerWords(arena, text);
    var mask: u16 = 0;

    if (hasWordPrefix(tokens, &.{
        "advanc",  "increment", "cursor",     "watermark", "offset",
        "pointer", "stepper",   "checkpoint", "dequeue",   "consum",
        "handoff", "progress",  "bookmark",   "seq",       "horizon",
    }) or containsPhraseIgnoreCase(text, "indexed forward") or
        containsPhraseIgnoreCase(text, "moves forward") or
        containsPhraseIgnoreCase(text, "stepped ahead") or
        containsPhraseIgnoreCase(text, "hand-off"))
    {
        mask |= CausalOp.advance_state.bit();
    }

    if (hasExactWord(tokens, &.{ "before", "early", "premature", "prematurely", "optimistic", "optimistically", "eager", "eagerly", "preceding" }) or
        containsPhraseIgnoreCase(text, "prior to") or
        containsPhraseIgnoreCase(text, "ahead of") or
        containsPhraseIgnoreCase(text, "without waiting") or
        containsPhraseIgnoreCase(text, "pre-commit") or
        containsPhraseIgnoreCase(text, "beforehand"))
    {
        mask |= CausalOp.before_gate.bit();
    }

    if (hasWordPrefix(tokens, &.{
        "ack",        "confirm", "validat", "verif",  "idempoten",
        "settl",      "flush",   "persist", "quorum", "receipt",
        "downstream", "complet", "sink",    "latch",
    })) {
        mask |= CausalOp.verify_ack.bit();
    }

    if (hasWordPrefix(tokens, &.{
        "retry",     "retries",     "retransmit", "redeliver", "replay",
        "timeout",   "backpressur", "stall",      "recover",   "reconnect",
        "transient", "slowdown",    "backoff",
    }) or containsPhraseIgnoreCase(text, "timed out")) {
        mask |= CausalOp.retry_timeout.bit();
    }

    if (hasWordPrefix(tokens, &.{
        "doubl",    "duplicat", "overcharg", "overdos",  "overdispens",
        "glitch",   "corrupt",  "drift",     "mismatch", "diverg",
        "reexecut", "twice",    "amplif",    "skip",     "reemitt",
    }) or hasExactWord(tokens, &.{ "drop", "dropped", "drops" }) or
        containsPhraseIgnoreCase(text, "re-run") or
        containsPhraseIgnoreCase(text, "re-emitt") or
        containsPhraseIgnoreCase(text, "re-execut") or
        containsPhraseIgnoreCase(text, "over-charg") or
        containsPhraseIgnoreCase(text, "over-dispens") or
        containsPhraseIgnoreCase(text, "multiple times"))
    {
        mask |= CausalOp.duplicate_drift.bit();
    }

    if (hasWordPrefix(tokens, &.{
        "lease",     "tentativ", "reserv", "staging", "fenc",
        "idempoten",
    }) or containsPhraseIgnoreCase(text, "two-phase") or
        containsPhraseIgnoreCase(text, "two phase") or
        containsPhraseIgnoreCase(text, "two-stage") or
        containsPhraseIgnoreCase(text, "two_stage") or
        containsPhraseIgnoreCase(text, "2pc") or
        containsPhraseIgnoreCase(text, "only after") or
        containsPhraseIgnoreCase(text, "hold until") or
        containsPhraseIgnoreCase(text, "pinned until") or
        containsPhraseIgnoreCase(text, "stays pinned") or
        containsPhraseIgnoreCase(text, "holding a") or
        containsPhraseIgnoreCase(text, "defer") or
        containsPhraseIgnoreCase(text, "commit after") or
        containsPhraseIgnoreCase(text, "strictly upon") or
        containsPhraseIgnoreCase(text, "until ack") or
        containsPhraseIgnoreCase(text, "until confirm") or
        containsPhraseIgnoreCase(text, "until sensor"))
    {
        mask |= CausalOp.two_phase_hold.bit();
    }

    if (hasWordPrefix(tokens, &.{
        "releas", "unlock", "relinquish", "unpin", "unseal",
        "evict",  "dispos",
    }) or (hasExactWord(tokens, &.{ "drop", "drops", "dropped", "dropping", "free", "freed" }) and
        hasWordPrefix(tokens, &.{ "lock", "guard", "latch", "mutex", "lease", "pin", "seal", "clamp", "valve", "interlock", "barrier" })))
    {
        mask |= CausalOp.release_drop.bit();
    }

    if (hasWordPrefix(tokens, &.{
        "race",     "racing",       "races",    "concurren", "interleav",
        "parallel", "simultaneous", "snapshot", "compactor", "reader",
    }) or containsPhraseIgnoreCase(text, "torn read") or
        containsPhraseIgnoreCase(text, "fast-path"))
    {
        mask |= CausalOp.concurrent_race.bit();
    }

    if (hasWordPrefix(tokens, &.{
        "delay", "lag",       "lagged",   "lagging",  "window",
        "sampl", "telemetry", "feedback", "periodic", "interval",
    }) or hasExactWord(tokens, &.{"late"}) or
        containsPhraseIgnoreCase(text, "round-trip") or
        (hasExactWord(tokens, &.{"stale"}) and hasWordPrefix(tokens, &.{ "metric", "sensor", "signal", "reading", "sample", "feedback" })))
    {
        mask |= CausalOp.feedback_delay.bit();
    }

    if ((hasWordPrefix(tokens, &.{
        "oscillat",   "thrash",  "flapping", "flap",     "overshoot",
        "undershoot", "hunting", "bounc",    "instabil", "unstabl",
        "ringing",
    }) or (hasExactWord(tokens, &.{ "swing", "swings", "swung" }) and !containsPhraseIgnoreCase(text, "swinging-bucket")) or
        containsPhraseIgnoreCase(text, "ping-pong")))
    {
        mask |= CausalOp.oscillation.bit();
    }

    if (hasWordPrefix(tokens, &.{
        "deadband", "hysteresis", "holdoff",   "cooldown", "dampen",
        "damping",  "refractory", "smoothing", "dwell",
    }) or containsPhraseIgnoreCase(text, "dead-band") or
        containsPhraseIgnoreCase(text, "hold-off") or
        containsPhraseIgnoreCase(text, "cool-down") or
        containsPhraseIgnoreCase(text, "grace period"))
    {
        mask |= CausalOp.damping_hold.bit();
    }

    if (hasWordPrefix(tokens, &.{
        "exhaust",  "starv",     "deadlock",     "gridlock", "saturat",
        "overflow", "unbounded", "head-of-line",
    }) or (hasExactWord(tokens, &.{ "pool", "queue", "buffer", "capacity", "slots", "handles" }) and
        hasWordPrefix(tokens, &.{ "full", "block", "leak", "limit", "deplet" })))
    {
        mask |= CausalOp.capacity_exhaust.bit();
    }

    if (hasWordPrefix(tokens, &.{
        "abort",    "rollback", "cancel", "orphan", "residual",
        "leftover",
    }) or containsPhraseIgnoreCase(text, "rolled back") or
        containsPhraseIgnoreCase(text, "half-written") or
        containsPhraseIgnoreCase(text, "partial write") or
        containsPhraseIgnoreCase(text, "partial mutation"))
    {
        mask |= CausalOp.abort_partial.bit();
    }

    if (hasWordPrefix(tokens, &.{
        "clobber", "overwrit", "reorder", "straggler", "zombie",
    }) or containsPhraseIgnoreCase(text, "split-brain") or
        containsPhraseIgnoreCase(text, "split brain") or
        containsPhraseIgnoreCase(text, "lost update") or
        containsPhraseIgnoreCase(text, "out-of-order") or
        containsPhraseIgnoreCase(text, "stale leader") or
        containsPhraseIgnoreCase(text, "stale worker"))
    {
        mask |= CausalOp.stale_overwrite.bit();
    }

    if (hasWordPrefix(tokens, &.{
        "stamped", "herd", "thundering", "simultaneous", "synchroniz",
    }) or (hasWordPrefix(tokens, &.{ "expir", "miss", "ttl", "refresh", "renew" }) and
        hasWordPrefix(tokens, &.{ "all", "simultaneous", "spike", "surge", "storm", "flood", "burst" })))
    {
        mask |= CausalOp.stampede_herd.bit();
    }

    if (hasWordPrefix(tokens, &.{
        "singleflight", "coalesc", "jitter", "stagger", "desynchroniz", "deduplicat",
    }) or containsPhraseIgnoreCase(text, "single-flight") or
        containsPhraseIgnoreCase(text, "request coalescing"))
    {
        mask |= CausalOp.coalesce_jitter.bit();
    }

    var composite = std.ArrayList([]const u8).empty;
    var patterns_buf = std.ArrayList(u8).empty;
    var summary_buf = std.ArrayList(u8).empty;

    const addTemplate = struct {
        fn call(
            a: std.mem.Allocator,
            comp: *std.ArrayList([]const u8),
            pbuf: *std.ArrayList(u8),
            sbuf: *std.ArrayList(u8),
            tag_name: []const u8,
        ) !void {
            for (comp.items) |existing| {
                if (std.mem.eql(u8, existing, tag_name)) return;
            }
            try comp.append(a, tag_name);
            for (topology_templates) |tpl| {
                if (std.mem.eql(u8, tpl.tag, tag_name)) {
                    if (pbuf.items.len > 0) try pbuf.appendSlice(a, "; ");
                    try pbuf.appendSlice(a, tpl.pattern);
                    if (sbuf.items.len > 0) try sbuf.append(a, ' ');
                    try sbuf.appendSlice(a, tpl.summary);
                    break;
                }
            }
        }
    }.call;

    if (hasOp(mask, .advance_state) and hasOp(mask, .before_gate) and
        (hasOp(mask, .verify_ack) or hasOp(mask, .retry_timeout) or hasOp(mask, .duplicate_drift)))
    {
        try addTemplate(arena, &composite, &patterns_buf, &summary_buf, "premature_progress_advance_before_ack");
    }
    if (hasOp(mask, .retry_timeout) and (hasOp(mask, .duplicate_drift) or hasOp(mask, .advance_state))) {
        try addTemplate(arena, &composite, &patterns_buf, &summary_buf, "retry_amplification_duplicate_effect");
    }
    if (hasOp(mask, .two_phase_hold) and
        (hasOp(mask, .before_gate) or hasOp(mask, .retry_timeout) or containsPhraseIgnoreCase(text, "two-phase") or containsPhraseIgnoreCase(text, "two phase") or containsPhraseIgnoreCase(text, "two-stage") or containsPhraseIgnoreCase(text, "two_stage")) and
        (hasOp(mask, .verify_ack) or hasOp(mask, .advance_state)))
    {
        try addTemplate(arena, &composite, &patterns_buf, &summary_buf, "two_phase_commit_ack_gate");
    }
    if (hasOp(mask, .oscillation) and (hasOp(mask, .feedback_delay) or hasOp(mask, .damping_hold) or hasOp(mask, .retry_timeout))) {
        try addTemplate(arena, &composite, &patterns_buf, &summary_buf, "delayed_feedback_oscillation");
    }
    if (hasOp(mask, .damping_hold)) {
        try addTemplate(arena, &composite, &patterns_buf, &summary_buf, "deadband_holdoff_stabilizer");
    }
    if (hasOp(mask, .release_drop) and (hasOp(mask, .before_gate) or hasOp(mask, .concurrent_race))) {
        try addTemplate(arena, &composite, &patterns_buf, &summary_buf, "early_guard_release_before_flush_race");
    }
    if (hasOp(mask, .release_drop) and hasOp(mask, .two_phase_hold) and hasOp(mask, .verify_ack)) {
        try addTemplate(arena, &composite, &patterns_buf, &summary_buf, "scoped_lifetime_barrier_sync");
    }
    if (hasOp(mask, .capacity_exhaust) and (hasOp(mask, .retry_timeout) or hasOp(mask, .concurrent_race))) {
        try addTemplate(arena, &composite, &patterns_buf, &summary_buf, "bounded_capacity_exhaustion_under_retry");
    }
    if (hasOp(mask, .capacity_exhaust) and (containsPhraseIgnoreCase(text, "bulkhead") or
        containsPhraseIgnoreCase(text, "circuit breaker") or
        containsPhraseIgnoreCase(text, "load shed") or
        containsPhraseIgnoreCase(text, "admission")))
    {
        try addTemplate(arena, &composite, &patterns_buf, &summary_buf, "bounded_admission_backpressure_shedding");
    }
    if (hasOp(mask, .abort_partial) and (hasOp(mask, .duplicate_drift) or hasOp(mask, .stale_overwrite) or containsPhraseIgnoreCase(text, "stale") or containsPhraseIgnoreCase(text, "cache"))) {
        try addTemplate(arena, &composite, &patterns_buf, &summary_buf, "stale_state_on_abort_rollback");
    }
    if (hasOp(mask, .abort_partial) and (containsPhraseIgnoreCase(text, "copy-on-write") or
        containsPhraseIgnoreCase(text, "shadow") or
        containsPhraseIgnoreCase(text, "atomic swap") or
        containsPhraseIgnoreCase(text, "compensat")))
    {
        try addTemplate(arena, &composite, &patterns_buf, &summary_buf, "copy_on_write_compensating_cleanup");
    }
    if (hasOp(mask, .stale_overwrite) and (hasOp(mask, .concurrent_race) or hasOp(mask, .duplicate_drift))) {
        try addTemplate(arena, &composite, &patterns_buf, &summary_buf, "uncoordinated_concurrent_mutation");
    }
    if (hasOp(mask, .stale_overwrite) and (hasOp(mask, .two_phase_hold) or containsPhraseIgnoreCase(text, "epoch") or containsPhraseIgnoreCase(text, "generation") or containsPhraseIgnoreCase(text, "compare-and-swap"))) {
        try addTemplate(arena, &composite, &patterns_buf, &summary_buf, "monotonic_fencing_epoch_validation");
    }
    if (hasOp(mask, .stampede_herd) and (hasOp(mask, .concurrent_race) or hasOp(mask, .capacity_exhaust) or hasOp(mask, .duplicate_drift) or hasOp(mask, .coalesce_jitter))) {
        try addTemplate(arena, &composite, &patterns_buf, &summary_buf, "synchronized_expiry_stampede");
    }
    if (hasOp(mask, .coalesce_jitter)) {
        try addTemplate(arena, &composite, &patterns_buf, &summary_buf, "singleflight_coalescing_jitter");
    }

    var all_tags = std.ArrayList([]const u8).empty;
    for (composite.items) |tag| try all_tags.append(arena, tag);
    inline for (std.meta.fields(CausalOp)) |field| {
        const op: CausalOp = @enumFromInt(field.value);
        if (hasOp(mask, op)) try all_tags.append(arena, op.tagName());
    }

    var search_buf = std.ArrayList(u8).empty;
    for (all_tags.items, 0..) |tag, idx| {
        if (idx > 0) try search_buf.append(arena, ' ');
        try search_buf.appendSlice(arena, tag);
    }
    if (summary_buf.items.len > 0) {
        try search_buf.append(arena, ' ');
        try search_buf.appendSlice(arena, summary_buf.items);
    }

    const has_failure = hasOp(mask, .duplicate_drift) or
        hasOp(mask, .oscillation) or
        hasOp(mask, .capacity_exhaust) or
        hasOp(mask, .abort_partial) or
        hasOp(mask, .stale_overwrite) or
        hasOp(mask, .stampede_herd) or
        (hasOp(mask, .release_drop) and hasOp(mask, .concurrent_race)) or
        hasWordPrefix(tokens, &.{ "bug", "error", "fail", "fault", "broken", "incident", "issue", "defect", "hazard" });

    const has_causal_or_fix = containsPhraseIgnoreCase(text, "because") or
        containsPhraseIgnoreCase(text, "caused by") or
        containsPhraseIgnoreCase(text, "due to") or
        containsPhraseIgnoreCase(text, "root cause") or
        containsPhraseIgnoreCase(text, "fixed") or
        containsPhraseIgnoreCase(text, "resolved") or
        containsPhraseIgnoreCase(text, "mitigated") or
        containsPhraseIgnoreCase(text, "prevented") or
        hasOp(mask, .two_phase_hold) or
        hasOp(mask, .damping_hold) or
        hasOp(mask, .coalesce_jitter);

    return .{
        .op_mask = mask,
        .composite_tags = try composite.toOwnedSlice(arena),
        .all_tags = try all_tags.toOwnedSlice(arena),
        .abstract_pattern = try patterns_buf.toOwnedSlice(arena),
        .delexicalized_summary = try summary_buf.toOwnedSlice(arena),
        .search_text = try search_buf.toOwnedSlice(arena),
        .has_failure_cue = has_failure,
        .has_causal_or_fix_cue = has_causal_or_fix,
    };
}

/// Scores how strongly a stored `Mechanism` (`mech_tags`, `mech_op_mask`)
/// explains a target problem `query_sig` across domains with 0% shared nouns.
pub fn scoreAnalogicalMatch(
    query_sig: StructuralSignature,
    mech_tags: []const []const u8,
    mech_op_mask: u16,
) f32 {
    if (query_sig.op_mask == 0 and query_sig.composite_tags.len == 0) return 0;

    // 1. Query composite failure-tag coverage inside the candidate mechanism.
    var matched_composite: usize = 0;
    for (query_sig.composite_tags) |q_tag| {
        for (mech_tags) |m_tag| {
            if (std.mem.eql(u8, q_tag, m_tag)) {
                matched_composite += 1;
                break;
            }
        }
    }
    const composite_score: f32 = if (query_sig.composite_tags.len > 0)
        @as(f32, @floatFromInt(matched_composite)) / @as(f32, @floatFromInt(query_sig.composite_tags.len))
    else
        0.0;

    // 2. Primitive causal operator overlap.
    var effective_mech_mask = mech_op_mask;
    if (effective_mech_mask == 0) {
        for (mech_tags) |m_tag| {
            inline for (std.meta.fields(CausalOp)) |field| {
                const op: CausalOp = @enumFromInt(field.value);
                if (std.mem.eql(u8, m_tag, op.tagName())) effective_mech_mask |= op.bit();
            }
        }
    }
    const shared_ops = @popCount(query_sig.op_mask & effective_mech_mask);
    const query_ops = @popCount(query_sig.op_mask);
    const op_coverage: f32 = if (query_ops > 0)
        @as(f32, @floatFromInt(shared_ops)) / @as(f32, @floatFromInt(query_ops))
    else
        0.0;

    if (matched_composite == 0 and shared_ops < 2) return 0;

    // 3. Structural intervention bonus + specificity penalty against noisy
    // multi-tag grab-bag mechanisms carrying unrelated failure templates.
    var has_intervention = false;
    var unmatched_failure_tags: usize = 0;
    for (mech_tags) |m_tag| {
        var is_int = false;
        var is_tpl = false;
        for (topology_templates) |tpl| {
            if (std.mem.eql(u8, m_tag, tpl.tag)) {
                is_tpl = true;
                is_int = tpl.is_intervention;
                break;
            }
        }
        if (is_int) {
            has_intervention = true;
        } else if (is_tpl and !sliceContains(query_sig.composite_tags, m_tag)) {
            unmatched_failure_tags += 1;
        }
    }
    const intervention_bonus: f32 = if (has_intervention) 0.15 else 0.0;
    const noise_penalty: f32 = @min(0.36, @as(f32, @floatFromInt(unmatched_failure_tags)) * 0.14);

    if (query_sig.composite_tags.len > 0) {
        return std.math.clamp(0.55 * composite_score + 0.30 * op_coverage + intervention_bonus - noise_penalty, 0.0, 1.0);
    }
    return std.math.clamp(0.75 * op_coverage + intervention_bonus - noise_penalty, 0.0, 1.0);
}

/// Domain-agnostic open-vocabulary structural similarity in `[0.0, 1.0]` over
/// stemmed non-stopword content tokens and character 4-grams. Enables
/// zero-overlap analogical matching on arbitrary LLM-delexicalized causal
/// topologies outside any fixed template set.
pub fn scoreOpenStructuralSimilarity(
    arena: std.mem.Allocator,
    query_structural_text: []const u8,
    mech_structural_text: []const u8,
) !f32 {
    const q_trimmed = std.mem.trim(u8, query_structural_text, " \t\r\n");
    const m_trimmed = std.mem.trim(u8, mech_structural_text, " \t\r\n");
    if (q_trimmed.len == 0 or m_trimmed.len == 0) return 0;

    const q_toks = try contentTokenSet(arena, q_trimmed);
    const m_toks = try contentTokenSet(arena, m_trimmed);
    if (q_toks.len == 0 or m_toks.len == 0) return 0;

    var shared_toks: usize = 0;
    for (q_toks) |qt| {
        if (sliceContains(m_toks, qt)) shared_toks += 1;
    }
    const tok_jaccard = jaccardSortedSets(q_toks, m_toks);
    const tok_cosine = @as(f32, @floatFromInt(shared_toks)) /
        (@sqrt(@as(f32, @floatFromInt(q_toks.len))) * @sqrt(@as(f32, @floatFromInt(m_toks.len))));

    const q_ngrams = try charFourGramSet(arena, q_trimmed);
    const m_ngrams = try charFourGramSet(arena, m_trimmed);
    const ngram_cos: f32 = if (q_ngrams.len > 0 and m_ngrams.len > 0) blk: {
        var common: usize = 0;
        var i: usize = 0;
        var j: usize = 0;
        while (i < q_ngrams.len and j < m_ngrams.len) {
            switch (std.mem.order(u8, q_ngrams[i], m_ngrams[j])) {
                .eq => {
                    common += 1;
                    i += 1;
                    j += 1;
                },
                .lt => i += 1,
                .gt => j += 1,
            }
        }
        break :blk @as(f32, @floatFromInt(common)) /
            (@sqrt(@as(f32, @floatFromInt(q_ngrams.len))) * @sqrt(@as(f32, @floatFromInt(m_ngrams.len))));
    } else 0.0;

    return std.math.clamp(0.50 * tok_cosine + 0.35 * ngram_cos + 0.15 * tok_jaccard, 0.0, 1.0);
}

fn charFourGramSet(arena: std.mem.Allocator, text: []const u8) ![][]const u8 {
    var norm = std.ArrayList(u8).empty;
    try norm.append(arena, ' ');
    var prev_space = true;
    for (text) |b| {
        if (std.ascii.isAlphanumeric(b)) {
            try norm.append(arena, std.ascii.toLower(b));
            prev_space = false;
        } else if (!prev_space) {
            try norm.append(arena, ' ');
            prev_space = true;
        }
    }
    if (!prev_space) try norm.append(arena, ' ');
    if (norm.items.len < 4) return &.{};

    var grams = std.ArrayList([]const u8).empty;
    var idx: usize = 0;
    while (idx + 4 <= norm.items.len) : (idx += 1) {
        const g = norm.items[idx .. idx + 4];
        try appendUniqueStr(arena, &grams, g);
    }
    std.mem.sort([]const u8, grams.items, {}, strLessThan);
    return grams.toOwnedSlice(arena);
}

fn isUnresolvedOpenHypothesisOnly(text: []const u8) bool {
    const has_unresolved = containsPhraseIgnoreCase(text, "cannot reproduce") or
        containsPhraseIgnoreCase(text, "can't reproduce") or
        containsPhraseIgnoreCase(text, "unable to reproduce") or
        containsPhraseIgnoreCase(text, "need to verify") or
        containsPhraseIgnoreCase(text, "open question");
    if (!has_unresolved) return false;
    const has_fix = containsPhraseIgnoreCase(text, "fixed via") or
        containsPhraseIgnoreCase(text, "fixed by") or
        containsPhraseIgnoreCase(text, "resolved by") or
        containsPhraseIgnoreCase(text, "resolved via") or
        containsPhraseIgnoreCase(text, "test_fix");
    return !has_fix;
}

fn extractMechanisms(arena: std.mem.Allocator, turns: []const TurnEpisode) ![]InducedMechanism {
    var out = std.ArrayList(InducedMechanism).empty;
    if (turns.len == 0) return out.toOwnedSlice(arena);

    // Pre-scan per-turn causal signatures so multi-session failure -> fix arcs
    // (e.g. session N diagnoses a failure and session N+1 applies the verified
    // fix) unify into one validated Mechanism, while unresolved failures and
    // routine zero-failure chores are excluded.
    const TurnScan = struct {
        sig: StructuralSignature,
        has_tool_error: bool = false,
        has_tool_success: bool = false,
        has_fix_obs: bool = false,
        has_resolution_cue: bool = false,
    };
    var scans = try arena.alloc(TurnScan, turns.len);
    for (turns, 0..) |t, idx| {
        var tbuf = std.ArrayList(u8).empty;
        var has_err = false;
        var has_succ = false;
        var has_fobs = false;
        for (t.items) |it| {
            if (it.kind == .tool_call) {
                if (it.status) |st| {
                    if (std.ascii.eqlIgnoreCase(st, "error") or std.ascii.eqlIgnoreCase(st, "failed")) has_err = true;
                    if (std.ascii.eqlIgnoreCase(st, "success") or std.ascii.eqlIgnoreCase(st, "ok")) has_succ = true;
                }
            }
            if (it.kind == .observation) {
                if (it.obs_type) |ot| {
                    if (containsPhraseIgnoreCase(ot, "fix") or containsPhraseIgnoreCase(ot, "resolv")) has_fobs = true;
                }
            }
            if (tbuf.items.len > 0) try tbuf.append(arena, '\n');
            try tbuf.appendSlice(arena, it.text);
        }
        const tsig = try extractStructuralSignature(arena, tbuf.items);
        var has_intervention_tpl = false;
        for (tsig.composite_tags) |ctag| {
            for (topology_templates) |tpl| {
                if (tpl.is_intervention and std.mem.eql(u8, tpl.tag, ctag)) {
                    has_intervention_tpl = true;
                    break;
                }
            }
        }
        const has_res = has_fobs or
            (has_intervention_tpl and !has_err) or
            containsPhraseIgnoreCase(tbuf.items, "fixed") or
            containsPhraseIgnoreCase(tbuf.items, "resolved") or
            containsPhraseIgnoreCase(tbuf.items, "mitigated") or
            containsPhraseIgnoreCase(tbuf.items, "stabilized") or
            containsPhraseIgnoreCase(tbuf.items, "deployed") or
            containsPhraseIgnoreCase(tbuf.items, "applied") or
            containsPhraseIgnoreCase(tbuf.items, "vanished") or
            containsPhraseIgnoreCase(tbuf.items, "eliminated");
        scans[idx] = .{
            .sig = tsig,
            .has_tool_error = has_err,
            .has_tool_success = has_succ,
            .has_fix_obs = has_fobs,
            .has_resolution_cue = has_res,
        };
    }

    var claimed_turns = try arena.alloc(bool, turns.len);
    @memset(claimed_turns, false);

    for (turns, 0..) |turn, i| {
        if (claimed_turns[i]) continue;
        const sess_key = turn.session_id orelse turn.session_qid;

        var group_indices = std.ArrayList(usize).empty;
        try group_indices.append(arena, i);
        claimed_turns[i] = true;

        var group_mask: u16 = scans[i].sig.op_mask;
        var group_has_err_only = (scans[i].has_tool_error or scans[i].sig.has_failure_cue) and !scans[i].has_resolution_cue;

        if (sess_key) |sk| {
            if (sk.len > 0) {
                for (turns[i + 1 ..], i + 1..) |later, j| {
                    if (claimed_turns[j]) continue;
                    const later_key = later.session_id orelse later.session_qid orelse continue;
                    if (std.mem.eql(u8, sk, later_key)) {
                        try group_indices.append(arena, j);
                        claimed_turns[j] = true;
                        group_mask |= scans[j].sig.op_mask;
                        if (scans[j].has_resolution_cue) group_has_err_only = false;
                    }
                }
            }
        }

        // If this session diagnosed a failure without resolving it yet, look ahead
        // up to 4 turns in the same scope for its paired verified fix session!
        if (group_has_err_only and group_mask != 0) {
            const lookahead_end = @min(turns.len, i + 5);
            for (i + 1..lookahead_end) |j| {
                if (claimed_turns[j]) continue;
                if (!scans[j].has_resolution_cue or scans[j].has_tool_error) continue;
                var has_explicit_fix = scans[j].has_fix_obs;
                if (!has_explicit_fix) {
                    for (scans[j].sig.composite_tags) |ctag| {
                        for (topology_templates) |tpl| {
                            if (tpl.is_intervention and std.mem.eql(u8, tpl.tag, ctag)) {
                                has_explicit_fix = true;
                                break;
                            }
                        }
                    }
                }
                if (!has_explicit_fix) continue;
                if ((scans[j].sig.op_mask & group_mask) != 0) {
                    try group_indices.append(arena, j);
                    claimed_turns[j] = true;
                    group_mask |= scans[j].sig.op_mask;
                    break;
                }
            }
        }

        var combined = std.ArrayList(u8).empty;
        var evidence = std.ArrayList([]const u8).empty;
        var exemplifies = std.ArrayList([]const u8).empty;
        var privacy: PrivacyClass = .public;
        var has_any_item = false;
        var has_tool_error = false;
        var has_tool_success = false;
        var has_fix_obs = false;
        var has_resolution_cue = false;
        var created_at: ?[]const u8 = null;

        for (group_indices.items) |idx| {
            const t = turns[idx];
            privacy = PrivacyClass.strictest(privacy, t.privacy_class);
            if (created_at == null) created_at = t.timestamp;
            if (scans[idx].has_tool_error) has_tool_error = true;
            if (scans[idx].has_tool_success) has_tool_success = true;
            if (scans[idx].has_fix_obs) has_fix_obs = true;
            if (scans[idx].has_resolution_cue) has_resolution_cue = true;
            var turn_contributed = false;

            for (t.items) |item| {
                if (std.mem.trim(u8, item.text, " \t\r\n").len == 0) continue;
                has_any_item = true;
                privacy = PrivacyClass.strictest(privacy, item.privacy_class);
                if (created_at == null) created_at = item.timestamp;
                if (combined.items.len > 0) try combined.append(arena, '\n');
                try combined.appendSlice(arena, item.text);
                try appendUniqueStr(arena, &evidence, item.qid);
                turn_contributed = true;
            }
            if (turn_contributed) {
                try appendUniqueStr(arena, &exemplifies, t.episode_qid orelse t.turn_qid);
            }
        }

        if (!has_any_item or evidence.items.len == 0) continue;
        if (privacy == .public and group_indices.items.len > 0) {
            // Preserve default `.normal` unless every source was explicitly `.public`.
            var all_public = true;
            for (group_indices.items) |idx| {
                if (turns[idx].privacy_class != .public) all_public = false;
                for (turns[idx].items) |it| if (it.privacy_class != .public) {
                    all_public = false;
                };
            }
            if (!all_public) privacy = PrivacyClass.strictest(privacy, .normal);
        }

        const text_slice = combined.items;
        if (isUnresolvedOpenHypothesisOnly(text_slice)) continue;

        const sig = try extractStructuralSignature(arena, text_slice);
        var has_failure_tpl = false;
        var has_intervention_tpl = false;
        for (sig.composite_tags) |ctag| {
            for (topology_templates) |tpl| {
                if (std.mem.eql(u8, tpl.tag, ctag)) {
                    if (tpl.is_intervention) has_intervention_tpl = true else has_failure_tpl = true;
                }
            }
        }
        // A transferable Mechanism requires BOTH a real failure/anomaly topology
        // AND a verified resolution/intervention (never an unsolved bug report
        // with only `status == "error"`, and never a routine zero-failure chore).
        const has_real_failure = has_failure_tpl or has_tool_error or sig.has_failure_cue;
        const has_verified_resolution = has_fix_obs or
            (has_resolution_cue and (!has_tool_error or has_tool_success)) or
            (has_intervention_tpl and (!has_tool_error or has_tool_success));
        const qualifies = sig.composite_tags.len > 0 and has_real_failure and has_verified_resolution;
        if (!qualifies) continue;

        const display_text = try std.fmt.allocPrint(
            arena,
            "Abstract causal mechanism ({s}): {s}",
            .{ sig.abstract_pattern, sig.delexicalized_summary },
        );

        // Deduplicate mechanisms within the same scope that share identical
        // composite topology tags, merging their evidence & exemplifies lists.
        var merged_into_existing = false;
        for (out.items) |*existing| {
            if (sameStringSet(existing.structural_tags, sig.composite_tags)) {
                var merged_ev = std.ArrayList([]const u8).empty;
                try merged_ev.appendSlice(arena, existing.evidence_qids);
                for (evidence.items) |q| try appendUniqueStr(arena, &merged_ev, q);
                existing.evidence_qids = try merged_ev.toOwnedSlice(arena);

                var merged_ex = std.ArrayList([]const u8).empty;
                try merged_ex.appendSlice(arena, existing.exemplifies_qids);
                for (exemplifies.items) |q| try appendUniqueStr(arena, &merged_ex, q);
                existing.exemplifies_qids = try merged_ex.toOwnedSlice(arena);

                existing.privacy_class = PrivacyClass.strictest(existing.privacy_class, privacy);
                existing.op_mask |= sig.op_mask;
                merged_into_existing = true;
                break;
            }
        }
        if (merged_into_existing) continue;

        try out.append(arena, .{
            .abstract_pattern = sig.abstract_pattern,
            .structural_tags = sig.composite_tags,
            .op_mask = sig.op_mask,
            .text = display_text,
            .search_text = sig.search_text,
            .privacy_class = privacy,
            .created_at = created_at,
            .evidence_qids = try evidence.toOwnedSlice(arena),
            .exemplifies_qids = try exemplifies.toOwnedSlice(arena),
        });
    }

    return out.toOwnedSlice(arena);
}

// ---------------------------------------------------------------------------
// 2. Epistemic Frontier (`Hypothesis`) & Reverse Prospective Matcher (`ILLUMINATES`)

const TriggerProfile = struct {
    anchors: []const []const u8,
    roles: []const []const u8,
    salient: []const []const u8,
    op_mask: u16,
};

const compound_head_nouns = [_][]const u8{
    "component", "module",  "service",  "worker",     "valve",
    "sensor",    "reagent", "catalyst", "channel",    "stage",
    "adapter",   "driver",  "daemon",   "controller", "pump",
    "buffer",    "queue",   "shard",    "partition",  "subsystem",
    "node",      "reactor", "manifold", "chamber",    "pipeline",
    "filter",    "engine",  "relay",    "broker",     "agent",
};

fn isCompoundHeadNoun(word: []const u8) bool {
    for (compound_head_nouns) |noun| {
        if (std.mem.eql(u8, word, noun)) return true;
    }
    return false;
}

const hypothesis_stopwords = [_][]const u8{
    "a",             "an",         "and",          "are",         "as",
    "at",            "be",         "because",      "been",        "before",
    "but",           "by",         "can",          "cannot",      "cant",
    "check",         "checking",   "could",        "current",     "currently",
    "did",           "do",         "does",         "due",         "during",
    "early",         "either",     "for",          "from",        "had",
    "hard",          "has",        "have",         "hypotheses",  "hypothesis",
    "if",            "in",         "into",         "investigate", "investigating",
    "investigation", "is",         "issue",        "it",          "its",
    "let",           "may",        "maybe",        "might",       "need",
    "next",          "no",         "not",          "of",          "on",
    "open",          "or",         "our",          "pause",       "paused",
    "pausing",       "plausible",  "possible",     "prior",       "problem",
    "question",      "reproduce",  "reproduced",   "remaining",   "root",
    "ruled",         "so",         "still",        "suspect",     "suspected",
    "suspects",      "test",       "tested",       "testing",     "that",
    "the",           "their",      "theory",       "there",       "these",
    "this",          "thread",     "to",           "unable",      "under",
    "unresolved",    "unverified", "verify",       "was",         "we",
    "were",          "what",       "when",         "whether",     "which",
    "while",         "with",       "without",      "wonder",      "working",
    "would",         "yet",        "intermittent", "cause",       "causes",
};

fn isHypothesisStopword(word: []const u8) bool {
    for (hypothesis_stopwords) |sw| {
        if (std.mem.eql(u8, word, sw)) return true;
    }
    return false;
}

fn canonicalRoleTag(word: []const u8) ?[]const u8 {
    if (std.mem.startsWith(u8, word, "lock") or
        std.mem.startsWith(u8, word, "guard") or
        std.mem.startsWith(u8, word, "latch") or
        std.mem.startsWith(u8, word, "mutex") or
        std.mem.startsWith(u8, word, "semaphor"))
    {
        return "role_lock_guard";
    }
    if (std.mem.startsWith(u8, word, "flush") or
        std.mem.startsWith(u8, word, "drain") or
        std.mem.startsWith(u8, word, "fsync") or
        std.mem.startsWith(u8, word, "sync"))
    {
        return "role_flush_sync";
    }
    if (std.mem.startsWith(u8, word, "valve") or
        std.mem.startsWith(u8, word, "seal") or
        std.mem.startsWith(u8, word, "clamp") or
        std.mem.startsWith(u8, word, "vent") or
        std.mem.startsWith(u8, word, "purge"))
    {
        return "role_valve_seal";
    }
    if (std.mem.startsWith(u8, word, "cursor") or
        std.mem.startsWith(u8, word, "watermark") or
        std.mem.startsWith(u8, word, "offset") or
        std.mem.startsWith(u8, word, "pointer"))
    {
        return "role_cursor_ptr";
    }
    return null;
}

/// Extracts normalized compound identifiers (`component `X`` / `[component-X]`
/// -> `component_x`), technical identifiers, role equivalence tags, salient
/// domain tokens, and causal operators.
fn buildTriggerProfile(arena: std.mem.Allocator, text: []const u8) !TriggerProfile {
    var anchors = std.ArrayList([]const u8).empty;
    var roles = std.ArrayList([]const u8).empty;
    var salient = std.ArrayList([]const u8).empty;

    // 1. Scan raw text for hyphenated/underscored or bracketed/backticked
    // identifiers and `<head_noun> <designator>` pairs.
    const RawSpan = struct {
        lower: []const u8,
        raw: []const u8,
        quoted_or_coded: bool,
        sep_before: u8,
    };
    var spans = std.ArrayList(RawSpan).empty;
    var i: usize = 0;
    var prev_sep: u8 = ' ';
    while (i < text.len) {
        while (i < text.len and !std.ascii.isAlphanumeric(text[i])) : (i += 1) {
            prev_sep = text[i];
        }
        if (i >= text.len) break;
        const start = i;
        var has_upper = false;
        var has_digit = false;
        while (i < text.len and std.ascii.isAlphanumeric(text[i])) : (i += 1) {
            if (std.ascii.isUpper(text[i])) has_upper = true;
            if (std.ascii.isDigit(text[i])) has_digit = true;
        }
        const raw_tok = text[start..i];
        const lower_tok = try arena.alloc(u8, raw_tok.len);
        for (raw_tok, 0..) |b, k| lower_tok[k] = std.ascii.toLower(b);
        const quoted = prev_sep == '`' or prev_sep == '\'' or prev_sep == '"' or prev_sep == '[';
        const coded = quoted or has_digit or (has_upper and raw_tok.len <= 4) or (has_upper and start > 0);
        try spans.append(arena, .{
            .lower = lower_tok,
            .raw = raw_tok,
            .quoted_or_coded = coded,
            .sep_before = prev_sep,
        });
        prev_sep = if (i < text.len) text[i] else ' ';
    }

    for (spans.items, 0..) |sp, idx| {
        if (canonicalRoleTag(sp.lower)) |rtag| {
            try appendUniqueStr(arena, &roles, rtag);
        }
        // Check compound `<noun> [-_ `'"] <designator>`
        if (idx + 1 < spans.items.len) {
            const next = spans.items[idx + 1];
            const joined_by_hyphen = next.sep_before == '-' or next.sep_before == '_';
            if (joined_by_hyphen and !isHypothesisStopword(sp.lower) and !isHypothesisStopword(next.lower)) {
                const compound = try std.fmt.allocPrint(arena, "{s}_{s}", .{ sp.lower, next.lower });
                try appendUniqueStr(arena, &anchors, compound);
            } else if (isCompoundHeadNoun(sp.lower) and (next.quoted_or_coded or next.lower.len <= 4) and !isHypothesisStopword(next.lower)) {
                const compound = try std.fmt.allocPrint(arena, "{s}_{s}", .{ sp.lower, next.lower });
                try appendUniqueStr(arena, &anchors, compound);
            }
        }
        // Standalone coded/backticked identifier (length >= 2, e.g. `B7`, `v2`, `X99`, `compX`)
        if (sp.quoted_or_coded and sp.lower.len >= 2 and !isHypothesisStopword(sp.lower) and
            !std.mem.eql(u8, sp.lower, "h1") and !std.mem.eql(u8, sp.lower, "h2") and
            !std.mem.eql(u8, sp.lower, "h3") and !std.mem.eql(u8, sp.lower, "h4"))
        {
            if (std.mem.indexOfAny(u8, sp.raw, "0123456789") != null or sp.sep_before == '`' or sp.sep_before == '[') {
                try appendUniqueStr(arena, &anchors, sp.lower);
            }
        }
        if (sp.lower.len >= 3 and !isHypothesisStopword(sp.lower) and !isCompoundHeadNoun(sp.lower)) {
            const stem = stemSimple(sp.lower);
            if (stem.len >= 3 and !isHypothesisStopword(stem)) {
                try appendUniqueStr(arena, &salient, stem);
            }
        }
    }

    const sig = try extractStructuralSignature(arena, text);
    return .{
        .anchors = try anchors.toOwnedSlice(arena),
        .roles = try roles.toOwnedSlice(arena),
        .salient = try salient.toOwnedSlice(arena),
        .op_mask = sig.op_mask,
    };
}

fn stemSimple(word: []const u8) []const u8 {
    if (word.len > 5 and std.mem.endsWith(u8, word, "ing")) return word[0 .. word.len - 3];
    if (word.len > 4 and std.mem.endsWith(u8, word, "ed")) return word[0 .. word.len - 2];
    if (word.len > 4 and std.mem.endsWith(u8, word, "es")) return word[0 .. word.len - 2];
    if (word.len > 3 and word[word.len - 1] == 's' and !std.mem.endsWith(u8, word, "ss")) return word[0 .. word.len - 1];
    return word;
}

fn splitClausesForHypotheses(arena: std.mem.Allocator, text: []const u8) ![][]const u8 {
    var clauses = std.ArrayList([]const u8).empty;
    var start: usize = 0;
    var paren_depth: usize = 0;
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        const ch = text[i];
        if (ch == '(' or ch == '[') {
            paren_depth += 1;
            continue;
        }
        if ((ch == ')' or ch == ']') and paren_depth > 0) {
            paren_depth -= 1;
            continue;
        }
        if (paren_depth > 0) continue;

        const is_newline = ch == '\n' or ch == '\r';
        const is_semi = ch == ';';
        const is_sentence_end = (ch == '.' or ch == '!' or ch == '?') and
            (i + 1 == text.len or std.ascii.isWhitespace(text[i + 1]));
        if (is_newline or is_semi or is_sentence_end) {
            const end = if (is_sentence_end) i + 1 else i;
            const trimmed = std.mem.trim(u8, text[start..end], " \t\r\n");
            if (trimmed.len > 0) try clauses.append(arena, trimmed);
            start = i + 1;
        }
    }
    if (start < text.len) {
        const trimmed = std.mem.trim(u8, text[start..], " \t\r\n");
        if (trimmed.len > 0) try clauses.append(arena, trimmed);
    }
    return clauses.toOwnedSlice(arena);
}

fn hasFalsificationCue(clause: []const u8) bool {
    return containsPhraseIgnoreCase(clause, "falsif") or
        containsPhraseIgnoreCase(clause, "ruled out") or
        containsPhraseIgnoreCase(clause, "rule out") or
        containsPhraseIgnoreCase(clause, "ruling out") or
        containsPhraseIgnoreCase(clause, "disprov") or
        containsPhraseIgnoreCase(clause, "eliminat") or
        containsPhraseIgnoreCase(clause, "not caused by") or
        containsPhraseIgnoreCase(clause, "not due to") or
        containsPhraseIgnoreCase(clause, "not responsible") or
        containsPhraseIgnoreCase(clause, "not the culprit") or
        containsPhraseIgnoreCase(clause, "not the root cause") or
        containsPhraseIgnoreCase(clause, "not the issue") or
        containsPhraseIgnoreCase(clause, "dead end") or
        containsPhraseIgnoreCase(clause, "dead-end") or
        containsPhraseIgnoreCase(clause, "rejected hypothesis");
}

fn hasOpenHypothesisCue(clause: []const u8) bool {
    if (std.mem.endsWith(u8, clause, "?")) return false; // Direct user questions at probe time aren't stored hypotheses
    return containsPhraseIgnoreCase(clause, "suspect") or
        containsPhraseIgnoreCase(clause, "hypothes") or
        containsPhraseIgnoreCase(clause, "conjectur") or
        containsPhraseIgnoreCase(clause, "open question") or
        containsPhraseIgnoreCase(clause, "cannot reproduce") or
        containsPhraseIgnoreCase(clause, "can't reproduce") or
        containsPhraseIgnoreCase(clause, "unable to reproduce") or
        containsPhraseIgnoreCase(clause, "need to verify") or
        containsPhraseIgnoreCase(clause, "need to check whether") or
        containsPhraseIgnoreCase(clause, "unverified") or
        containsPhraseIgnoreCase(clause, "plausible cause") or
        containsPhraseIgnoreCase(clause, "wonder if") or
        containsPhraseIgnoreCase(clause, "wondering whether");
}

/// Splits coordinated falsified branches such as
/// `"Tested and falsified Hypothesis H1 (network framing) and Hypothesis H2 (allocator alignment)"`
/// or `"We ruled out network framing and allocator alignment"` into separate
/// concise branch descriptions when safe.
fn splitFalsifiedBranches(arena: std.mem.Allocator, clause: []const u8) ![][]const u8 {
    var out = std.ArrayList([]const u8).empty;
    const markers = [_][]const u8{
        "falsified ",
        "ruled out ",
        "disproved ",
        "eliminated ",
        "rejected ",
    };
    for (markers) |marker| {
        if (std.ascii.indexOfIgnoreCase(clause, marker)) |pos| {
            const tail = std.mem.trim(u8, clause[pos + marker.len ..], " \t\r\n.;,");
            if (std.ascii.indexOfIgnoreCase(tail, " and ")) |and_pos| {
                const left = std.mem.trim(u8, tail[0..and_pos], " \t\r\n,;.");
                var right = std.mem.trim(u8, tail[and_pos + 5 ..], " \t\r\n,;.");
                // Strip leading repeated verb if present ("and ruled out Y")
                for (markers) |m2| {
                    if (std.ascii.startsWithIgnoreCase(right, m2)) {
                        right = std.mem.trim(u8, right[m2.len..], " \t\r\n,;.");
                        break;
                    }
                }
                if (left.len >= 4 and right.len >= 4) {
                    try out.append(arena, try std.fmt.allocPrint(arena, "Falsified / ruled out: {s}", .{left}));
                    try out.append(arena, try std.fmt.allocPrint(arena, "Falsified / ruled out: {s}", .{right}));
                    return out.toOwnedSlice(arena);
                }
            }
            break;
        }
    }
    try out.append(arena, clause);
    return out.toOwnedSlice(arena);
}

fn extractAndMatchHypotheses(arena: std.mem.Allocator, turns: []const TurnEpisode) ![]InducedHypothesis {
    const OpenMeta = struct {
        hyp_index: usize,
        profile: TriggerProfile,
    };
    var out = std.ArrayList(InducedHypothesis).empty;
    var open_metas = std.ArrayList(OpenMeta).empty;

    // Document frequency of salient stems across turns so common words in a
    // project never act as high-specificity prospective triggers.
    var doc_freq = std.StringHashMap(usize).init(arena);
    const turn_profiles = try arena.alloc([]TriggerProfile, turns.len);
    for (turns, 0..) |turn, t_idx| {
        const item_profiles = try arena.alloc(TriggerProfile, turn.items.len);
        var seen_in_turn = std.StringHashMap(void).init(arena);
        for (turn.items, 0..) |item, item_idx| {
            const prof = try buildTriggerProfile(arena, item.text);
            item_profiles[item_idx] = prof;
            for (prof.salient) |stem| {
                if (!seen_in_turn.contains(stem)) {
                    try seen_in_turn.put(stem, {});
                    const entry = try doc_freq.getOrPut(stem);
                    if (entry.found_existing) entry.value_ptr.* += 1 else entry.value_ptr.* = 1;
                }
            }
        }
        turn_profiles[t_idx] = item_profiles;
    }

    // Pass 1: Extract falsified and open hypotheses from clauses.
    for (turns, 0..) |turn, t_idx| {
        for (turn.items) |item| {
            if (item.kind == .tool_call) continue;
            // Skip assistant summaries unless no user/observation stated it; actually
            // both user and assistant/observation logs in debugging sessions may record hypotheses.
            const clauses = try splitClausesForHypotheses(arena, item.text);
            for (clauses) |clause| {
                const is_falsified = hasFalsificationCue(clause);
                const is_open = !is_falsified and hasOpenHypothesisCue(clause);
                if (!is_falsified and !is_open) continue;

                const priv = PrivacyClass.strictest(turn.privacy_class, item.privacy_class);
                const ts = item.timestamp orelse turn.timestamp;

                if (is_falsified) {
                    const branches = try splitFalsifiedBranches(arena, clause);
                    for (branches) |branch_text| {
                        if (containsDuplicateHypothesis(out.items, .falsified, branch_text)) continue;
                        const ev = try arena.alloc([]const u8, 1);
                        ev[0] = item.qid;
                        try out.append(arena, .{
                            .state = .falsified,
                            .text = branch_text,
                            .search_text = branch_text,
                            .rejection_reason = "Tested and ruled out / falsified during investigation",
                            .evidence_qids = ev,
                            .created_at = ts,
                            .privacy_class = priv,
                            .turn_seq = t_idx,
                        });
                    }
                } else if (is_open) {
                    if (containsDuplicateHypothesis(out.items, .open, clause)) continue;
                    const prof = try buildTriggerProfile(arena, clause);
                    var triggers = std.ArrayList([]const u8).empty;
                    for (prof.anchors) |a| try appendUniqueStr(arena, &triggers, a);
                    for (prof.roles) |r| try appendUniqueStr(arena, &triggers, r);
                    for (prof.salient) |s| {
                        const df = doc_freq.get(s) orelse 1;
                        if (df <= @max(@as(usize, 3), turns.len / 4)) {
                            try appendUniqueStr(arena, &triggers, s);
                        }
                    }
                    var search_buf = std.ArrayList(u8).empty;
                    try search_buf.appendSlice(arena, clause);
                    for (triggers.items) |tr| {
                        try search_buf.append(arena, ' ');
                        try search_buf.appendSlice(arena, tr);
                    }

                    const ev = try arena.alloc([]const u8, 1);
                    ev[0] = item.qid;
                    const hyp_idx = out.items.len;
                    try out.append(arena, .{
                        .state = .open,
                        .text = clause,
                        .search_text = try search_buf.toOwnedSlice(arena),
                        .wake_triggers = try triggers.toOwnedSlice(arena),
                        .evidence_qids = ev,
                        .created_at = ts,
                        .privacy_class = priv,
                        .turn_seq = t_idx,
                    });
                    try open_metas.append(arena, .{
                        .hyp_index = hyp_idx,
                        .profile = prof,
                    });
                }
            }
        }
    }

    // Pass 2: Reverse Prospective Matcher ("Aha!" Loop).
    // Compare every chronologically later raw item against each open hypothesis.
    const rare_df_cap = @max(@as(usize, 3), turns.len / 5);
    for (open_metas.items) |meta| {
        var hyp = &out.items[meta.hyp_index];
        var illum = std.ArrayList([]const u8).empty;
        var ev_list = std.ArrayList([]const u8).empty;
        try ev_list.appendSlice(arena, hyp.evidence_qids);

        for (turns, 0..) |later_turn, later_idx| {
            if (later_idx <= hyp.turn_seq) continue;
            if (hyp.created_at != null and later_turn.timestamp != null) {
                if (std.mem.order(u8, later_turn.timestamp.?, hyp.created_at.?) == .lt) continue;
            }
            for (later_turn.items, 0..) |later_item, item_idx| {
                if (hasFalsificationCue(later_item.text)) continue;
                const cand = turn_profiles[later_idx][item_idx];

                const anchor_hits = countSharedStrings(meta.profile.anchors, cand.anchors);
                const role_hits = countSharedStrings(meta.profile.roles, cand.roles);
                const op_hits = @popCount(meta.profile.op_mask & cand.op_mask);

                var rare_salient_hits: usize = 0;
                for (meta.profile.salient) |s| {
                    if ((doc_freq.get(s) orelse 999) > rare_df_cap) continue;
                    if (sliceContains(cand.salient, s)) rare_salient_hits += 1;
                }

                const matches_via_anchor = anchor_hits >= 1 and
                    (role_hits >= 1 or op_hits >= 1 or rare_salient_hits >= 1);
                const matches_via_rare_terms = meta.profile.anchors.len == 0 and
                    rare_salient_hits >= 2 and (role_hits >= 1 or op_hits >= 1);

                if (matches_via_anchor or matches_via_rare_terms) {
                    try appendUniqueStr(arena, &illum, later_item.qid);
                    try appendUniqueStr(arena, &ev_list, later_item.qid);
                    hyp.privacy_class = PrivacyClass.strictest(
                        hyp.privacy_class,
                        PrivacyClass.strictest(later_turn.privacy_class, later_item.privacy_class),
                    );
                }
            }
        }

        if (illum.items.len > 0) {
            hyp.illuminated_by_qids = try illum.toOwnedSlice(arena);
            hyp.evidence_qids = try ev_list.toOwnedSlice(arena);
        }
    }

    return out.toOwnedSlice(arena);
}

fn containsDuplicateHypothesis(existing: []const InducedHypothesis, state: HypothesisState, text: []const u8) bool {
    for (existing) |h| {
        if (h.state == state and std.ascii.eqlIgnoreCase(h.text, text)) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// 3. Contrastive Causal Rule Induction, Boundary Exceptions & Bitemporal Regime Shifts

pub const OutcomeEpisode = struct {
    turn_seq: usize,
    timestamp: ?[]const u8,
    factors: []const []const u8,
    negated_factors: []const []const u8,
    outcome: []const u8,
    has_migration_cue: bool,
    privacy_class: PrivacyClass,
    evidence_qids: []const []const u8,
};

const ignored_json_factor_keys = [_][]const u8{
    "id",        "qid",      "run",        "run_id",    "runid",
    "trial",     "episode",  "step",       "index",     "seed",
    "timestamp", "time",     "date",       "createdat", "path",
    "file",      "filename", "cmd",        "command",   "tool",
    "toolname",  "session",  "sessionid",  "timeout",   "timeout_ms",
    "nonce",     "uuid",     "request_id",
};

fn isIgnoredJsonFactorKey(norm_key: []const u8) bool {
    if (norm_key.len < 2) return true;
    for (ignored_json_factor_keys) |ig| {
        if (std.mem.eql(u8, norm_key, ig)) return true;
    }
    return false;
}

const factor_trim_words = [_][]const u8{
    "the",     "a",        "an",        "both",     "only",
    "all",     "just",     "either",    "flag",     "flags",
    "option",  "options",  "setting",   "settings", "parameter",
    "feature", "mode",     "condition", "with",     "when",
    "using",   "under",    "during",    "enabled",  "disabled",
    "active",  "inactive", "on",        "off",      "engaged",
    "set",     "true",     "false",     "is",       "are",
    "was",     "were",
};

fn isFactorTrimWord(word: []const u8) bool {
    for (factor_trim_words) |w| {
        if (std.mem.eql(u8, word, w)) return true;
    }
    return false;
}

/// Normalizes a raw factor phrase like `"the alpha-shield flag"` or
/// `"alpha_shield"` into canonical `snake_case` (`"alpha_shield"`).
pub fn normalizeFactorName(arena: std.mem.Allocator, raw: []const u8) !?[]const u8 {
    var words = std.ArrayList([]const u8).empty;
    var buf = try arena.alloc(u8, raw.len);
    for (raw, 0..) |b, i| buf[i] = std.ascii.toLower(b);

    var start: ?usize = null;
    for (buf, 0..) |b, i| {
        if (std.ascii.isAlphanumeric(b)) {
            if (start == null) start = i;
        } else if (start) |s| {
            try words.append(arena, buf[s..i]);
            start = null;
        }
    }
    if (start) |s| try words.append(arena, buf[s..]);

    var first: usize = 0;
    var last: usize = words.items.len;
    while (first < last and isFactorTrimWord(words.items[first])) first += 1;
    while (last > first and isFactorTrimWord(words.items[last - 1])) last -= 1;
    if (first >= last) return null;
    if (last - first > 4) return null;

    var out = std.ArrayList(u8).empty;
    for (words.items[first..last], 0..) |w, idx| {
        if (idx > 0) try out.append(arena, '_');
        try out.appendSlice(arena, w);
    }
    if (out.items.len < 2 or out.items.len > 48) return null;
    // Reject pure numbers.
    var has_alpha = false;
    for (out.items) |ch| {
        if (std.ascii.isAlphabetic(ch)) {
            has_alpha = true;
            break;
        }
    }
    if (!has_alpha) return null;
    if (isIgnoredJsonFactorKey(out.items)) return null;
    return try out.toOwnedSlice(arena);
}

pub fn normalizeOutcomeValue(arena: std.mem.Allocator, raw: []const u8) !?[]const u8 {
    return normalizeOutcomeValueMode(arena, raw, true);
}

fn normalizeOutcomeValueMode(arena: std.mem.Allocator, raw: []const u8, allow_categorical: bool) !?[]const u8 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n.,;:!?'\"()[]{}");
    if (trimmed.len == 0) return null;

    const words = try tokenizeLowerWords(arena, trimmed);
    if (words.len == 0) return null;

    // Negated failures ("without fault", "no error", "zero errors", "0 faults") -> "ok"
    for (words, 0..) |w, idx| {
        if (std.mem.eql(u8, w, "without") or std.mem.eql(u8, w, "no") or std.mem.eql(u8, w, "zero") or std.mem.eql(u8, w, "0")) {
            if (idx + 1 < words.len and isBinaryFaultWord(words[idx + 1])) {
                return "ok";
            }
        }
    }

    if (allow_categorical and words.len <= 5) {
        // Check if this is a single contiguous symbolic outcome code (e.g.
        // `CRYSTAL_LATTICE_STABLE`, `FIBRIL_PRECIP_COLLAPSE_91`, `CRC_EPOCH_TEAR_77`,
        // `quorum_commit`): preserve the exact normalized identifier!
        const is_single_code_token = std.mem.indexOfAny(u8, trimmed, " \t") == null and
            (std.mem.indexOfScalar(u8, trimmed, '_') != null or std.mem.indexOfScalar(u8, trimmed, '-') != null) and
            words.len >= 2;
        if (is_single_code_token) {
            var cat = std.ArrayList(u8).empty;
            for (words, 0..) |w, idx| {
                if (idx > 0) try cat.append(arena, '_');
                try cat.appendSlice(arena, w);
            }
            if (cat.items.len >= 2 and cat.items.len <= 56) return try cat.toOwnedSlice(arena);
        }
        // Check if this is a clean categorical value vs generic pass/fail.
        if (words.len == 1) {
            if (isBinaryOkWord(words[0])) return "ok";
            if (isBinaryFaultWord(words[0])) return "fault";
        }
        var all_pass = false;
        var all_fail = false;
        for (words) |w| {
            if (isBinaryFaultWord(w)) all_fail = true;
            if (isBinaryOkWord(w)) all_pass = true;
        }
        if (!all_fail and !all_pass and words.len <= 3) {
            var cat = std.ArrayList(u8).empty;
            for (words, 0..) |w, idx| {
                if (idx > 0) try cat.append(arena, '_');
                try cat.appendSlice(arena, w);
            }
            if (cat.items.len >= 2 and cat.items.len <= 48) return try cat.toOwnedSlice(arena);
        }
        if (all_fail and !all_pass) return "fault";
        if (all_pass and !all_fail) return "ok";
    }

    for (words) |w| {
        if (isBinaryFaultWord(w)) return "fault";
    }
    for (words) |w| {
        if (isBinaryOkWord(w)) return "ok";
    }
    return null;
}

fn isBinaryOkWord(w: []const u8) bool {
    const ok_words = [_][]const u8{
        "ok",      "okay",      "pass",       "passed",    "passing",
        "success", "succeeded", "successful", "clean",     "cleanly",
        "nominal", "healthy",   "stable",     "completed",
    };
    for (ok_words) |ow| if (std.mem.eql(u8, w, ow)) return true;
    return false;
}

fn isBinaryFaultWord(w: []const u8) bool {
    const fault_words = [_][]const u8{
        "fault",    "faulted", "faults",    "fail",   "failed",
        "failure",  "error",   "errored",   "errors", "crash",
        "crashed",  "trip",    "tripped",   "abort",  "aborted",
        "deadlock", "corrupt", "corrupted", "panic",  "panicked",
        "timeout",  "halted",
    };
    for (fault_words) |fw| if (std.mem.eql(u8, w, fw)) return true;
    return false;
}

fn hasMigrationCue(text: []const u8) bool {
    return containsPhraseIgnoreCase(text, "migrat") or
        containsPhraseIgnoreCase(text, "cutover") or
        containsPhraseIgnoreCase(text, "architecture shift") or
        containsPhraseIgnoreCase(text, "regime shift") or
        containsPhraseIgnoreCase(text, "switched architecture") or
        containsPhraseIgnoreCase(text, "new architecture") or
        containsPhraseIgnoreCase(text, "replaced engine") or
        containsPhraseIgnoreCase(text, "upgraded engine") or
        containsPhraseIgnoreCase(text, "v2 rollout") or
        containsPhraseIgnoreCase(text, "v2 cutover") or
        containsPhraseIgnoreCase(text, "v2 migration") or
        containsPhraseIgnoreCase(text, "post-migration");
}

fn extractFactorsFromJsonObject(
    arena: std.mem.Allocator,
    obj: std.json.ObjectMap,
    active: *std.ArrayList([]const u8),
    negated: *std.ArrayList([]const u8),
    outcome_out: *?[]const u8,
    depth: usize,
) !void {
    var it = obj.iterator();
    while (it.next()) |entry| {
        const raw_key = entry.key_ptr.*;
        const val = entry.value_ptr.*;

        if (std.ascii.eqlIgnoreCase(raw_key, "outcome") or
            std.ascii.eqlIgnoreCase(raw_key, "result") or
            std.ascii.eqlIgnoreCase(raw_key, "status") or
            std.ascii.eqlIgnoreCase(raw_key, "verdict") or
            std.ascii.eqlIgnoreCase(raw_key, "behavior") or
            std.ascii.eqlIgnoreCase(raw_key, "morphology"))
        {
            if (val == .string) {
                if (try normalizeOutcomeValue(arena, val.string)) |norm_out| {
                    outcome_out.* = norm_out;
                }
            }
            continue;
        }

        if (depth == 0 and val == .object) {
            try extractFactorsFromJsonObject(arena, val.object, active, negated, outcome_out, depth + 1);
            continue;
        }

        if (val == .array) {
            const is_neg_list = std.ascii.eqlIgnoreCase(raw_key, "disabled") or
                std.ascii.eqlIgnoreCase(raw_key, "negated") or
                std.ascii.eqlIgnoreCase(raw_key, "off");
            const is_pos_list = std.ascii.eqlIgnoreCase(raw_key, "flags") or
                std.ascii.eqlIgnoreCase(raw_key, "factors") or
                std.ascii.eqlIgnoreCase(raw_key, "conditions") or
                std.ascii.eqlIgnoreCase(raw_key, "enabled") or
                std.ascii.eqlIgnoreCase(raw_key, "features") or
                std.ascii.eqlIgnoreCase(raw_key, "active");
            if (is_pos_list or is_neg_list) {
                for (val.array.items) |elem| {
                    if (elem == .string) {
                        if (try normalizeFactorName(arena, elem.string)) |nf| {
                            if (is_neg_list) {
                                try appendUniqueStr(arena, negated, nf);
                            } else {
                                try appendUniqueStr(arena, active, nf);
                            }
                        }
                    }
                }
            }
            continue;
        }

        const norm_key = (try normalizeFactorName(arena, raw_key)) orelse blk: {
            if (std.ascii.eqlIgnoreCase(raw_key, "mode") or
                std.ascii.eqlIgnoreCase(raw_key, "condition") or
                std.ascii.eqlIgnoreCase(raw_key, "override") or
                std.ascii.eqlIgnoreCase(raw_key, "guard"))
            {
                break :blk "";
            }
            continue;
        };

        switch (val) {
            .bool => |b| {
                if (norm_key.len > 0) {
                    if (b) try appendUniqueStr(arena, active, norm_key) else try appendUniqueStr(arena, negated, norm_key);
                }
            },
            .integer => |num| {
                if (norm_key.len > 0) {
                    if (num == 1) {
                        try appendUniqueStr(arena, active, norm_key);
                    } else if (num == 0) {
                        try appendUniqueStr(arena, negated, norm_key);
                    }
                }
            },
            .string => |s| {
                const ts = std.mem.trim(u8, s, " \t\r\n");
                if (ts.len == 0 or ts.len > 40) continue;
                if (std.ascii.eqlIgnoreCase(ts, "true") or
                    std.ascii.eqlIgnoreCase(ts, "on") or
                    std.ascii.eqlIgnoreCase(ts, "enabled") or
                    std.ascii.eqlIgnoreCase(ts, "active") or
                    std.ascii.eqlIgnoreCase(ts, "yes") or
                    std.mem.eql(u8, ts, "1"))
                {
                    if (norm_key.len > 0) try appendUniqueStr(arena, active, norm_key);
                } else if (std.ascii.eqlIgnoreCase(ts, "false") or
                    std.ascii.eqlIgnoreCase(ts, "off") or
                    std.ascii.eqlIgnoreCase(ts, "disabled") or
                    std.ascii.eqlIgnoreCase(ts, "inactive") or
                    std.ascii.eqlIgnoreCase(ts, "no") or
                    std.ascii.eqlIgnoreCase(ts, "none") or
                    std.mem.eql(u8, ts, "0"))
                {
                    if (norm_key.len > 0) try appendUniqueStr(arena, negated, norm_key);
                } else {
                    if (try normalizeFactorName(arena, ts)) |norm_val| {
                        if (norm_key.len == 0) {
                            try appendUniqueStr(arena, active, norm_val);
                        } else {
                            const kv = try std.fmt.allocPrint(arena, "{s}_{s}", .{ norm_key, norm_val });
                            try appendUniqueStr(arena, active, kv);
                        }
                    }
                }
            },
            else => {},
        }
    }
}

fn appendFactorListPhrase(
    arena: std.mem.Allocator,
    phrase: []const u8,
    target: *std.ArrayList([]const u8),
) !void {
    // Split coordinated noun phrases on `,` and ` and `
    var cursor: usize = 0;
    while (cursor < phrase.len) {
        var next_split = phrase.len;
        var skip: usize = 0;
        if (std.mem.indexOfPos(u8, phrase, cursor, ",")) |comma| {
            next_split = comma;
            skip = 1;
        }
        if (std.ascii.indexOfIgnoreCase(phrase[cursor..next_split], " and ")) |rel_and| {
            next_split = cursor + rel_and;
            skip = 5;
        }
        const piece = std.mem.trim(u8, phrase[cursor..next_split], " \t\r\n");
        // Skip `key=value` tokens here (`key=false` / `key=none` were already
        // classified with exact polarity in Step 1).
        if (piece.len > 0 and std.mem.indexOfScalar(u8, piece, '=') == null) {
            if (try normalizeFactorName(arena, piece)) |nf| {
                try appendUniqueStr(arena, target, nf);
            }
        }
        if (skip == 0) break;
        cursor = next_split + skip;
    }
}

fn extractFactorsAndOutcomeFromText(
    arena: std.mem.Allocator,
    text: []const u8,
    active: *std.ArrayList([]const u8),
    negated: *std.ArrayList([]const u8),
    outcome_out: *?[]const u8,
) !void {
    // 1. Key=Value pairs (`alpha_mode=on`, `beta_clamp=off`, `outcome=fault`)
    var tok_it = std.mem.tokenizeAny(u8, text, " \t\r\n,;[](){}");
    while (tok_it.next()) |tok| {
        if (std.mem.indexOfScalar(u8, tok, '=')) |eq| {
            if (eq > 0 and eq + 1 < tok.len) {
                const k = tok[0..eq];
                const v = tok[eq + 1 ..];
                if (std.ascii.eqlIgnoreCase(k, "outcome") or
                    std.ascii.eqlIgnoreCase(k, "result") or
                    std.ascii.eqlIgnoreCase(k, "status") or
                    std.ascii.eqlIgnoreCase(k, "behavior") or
                    std.ascii.eqlIgnoreCase(k, "mode_result"))
                {
                    if (try normalizeOutcomeValue(arena, v)) |no| outcome_out.* = no;
                } else if (try normalizeFactorName(arena, k)) |nk| {
                    if (std.ascii.eqlIgnoreCase(v, "true") or
                        std.ascii.eqlIgnoreCase(v, "on") or
                        std.ascii.eqlIgnoreCase(v, "enabled") or
                        std.ascii.eqlIgnoreCase(v, "active") or
                        std.ascii.eqlIgnoreCase(v, "1"))
                    {
                        try appendUniqueStr(arena, active, nk);
                    } else if (std.ascii.eqlIgnoreCase(v, "false") or
                        std.ascii.eqlIgnoreCase(v, "off") or
                        std.ascii.eqlIgnoreCase(v, "disabled") or
                        std.ascii.eqlIgnoreCase(v, "inactive") or
                        std.ascii.eqlIgnoreCase(v, "no") or
                        std.ascii.eqlIgnoreCase(v, "none") or
                        std.ascii.eqlIgnoreCase(v, "0"))
                    {
                        try appendUniqueStr(arena, negated, nk);
                    } else if (try normalizeFactorName(arena, v)) |nv| {
                        try appendUniqueStr(arena, active, try std.fmt.allocPrint(arena, "{s}_{s}", .{ nk, nv }));
                    }
                }
            }
        } else if (std.mem.startsWith(u8, tok, "--enable-")) {
            if (try normalizeFactorName(arena, tok["--enable-".len..])) |nk| {
                try appendUniqueStr(arena, active, nk);
            }
        } else if (std.mem.startsWith(u8, tok, "--disable-")) {
            if (try normalizeFactorName(arena, tok["--disable-".len..])) |nk| {
                try appendUniqueStr(arena, negated, nk);
            }
        }
    }

    // 2. Explicit arrow or outcome label (`-> fault`, `=> quorum_commit`, `outcome: ok`, `result: failed`)
    const arrow_markers = [_][]const u8{
        "=>",           "->",           "outcome:",     "result:",
        "status:",      "verdict:",     "returned ",    "returns ",
        "produced ",    "produces ",    "triggered ",   "triggers ",
        "exhibited ",   "exhibits ",    "achieved ",    "achieves ",
        "yielded ",     "yields ",      "routed to ",   "routes to ",
        "switched to ", "defaults to ", "commits via ", "enforces ",
        "operates in ",
    };
    for (arrow_markers) |marker| {
        if (std.ascii.indexOfIgnoreCase(text, marker)) |pos| {
            const after = text[pos + marker.len ..];
            var end: usize = 0;
            while (end < after.len and after[end] != '.' and after[end] != ';' and after[end] != '\n' and after[end] != ',' and after[end] != '(' and after[end] != '|') : (end += 1) {}
            const rhs = std.mem.trim(u8, after[0..end], " \t\r\n");
            // Handle `"returned X instead of Y"` -> keep `X`!
            const clean_rhs = if (std.ascii.indexOfIgnoreCase(rhs, " instead of ")) |inst|
                rhs[0..inst]
            else if (std.ascii.indexOfIgnoreCase(rhs, " rather than ")) |rt|
                rhs[0..rt]
            else
                rhs;
            if (try normalizeOutcomeValue(arena, clean_rhs)) |no| {
                outcome_out.* = no;
                break;
            }
        }
    }

    // 3. Natural-language condition clauses across sentence segments.
    var clauses = std.mem.tokenizeAny(u8, text, ".;\n");
    while (clauses.next()) |raw_clause| {
        const clause = std.mem.trim(u8, raw_clause, " \t\r");
        if (clause.len == 0) continue;

        // If clause has an arrow (`->` or `=>`), only extract input factors from the LHS!
        const factor_part = if (std.mem.indexOf(u8, clause, "->")) |arr|
            std.mem.trim(u8, clause[0..arr], " \t")
        else if (std.mem.indexOf(u8, clause, "=>")) |arr2|
            std.mem.trim(u8, clause[0..arr2], " \t")
        else
            clause;

        // `"without <X>"` (ignoring outcome phrases like `"without fault"` / `"without error"`).
        if (std.ascii.indexOfIgnoreCase(factor_part, "without ")) |wo_pos| {
            const after_wo = factor_part[wo_pos + "without ".len ..];
            var wo_end: usize = 0;
            while (wo_end < after_wo.len and after_wo[wo_end] != ',' and after_wo[wo_end] != ')') : (wo_end += 1) {}
            const wo_phrase = std.mem.trim(u8, after_wo[0..wo_end], " \t(");
            const wo_words = try tokenizeLowerWords(arena, wo_phrase);
            const is_outcome_phrase = wo_words.len > 0 and (isBinaryFaultWord(wo_words[0]) or isBinaryOkWord(wo_words[0]));
            if (!is_outcome_phrase) {
                try appendFactorListPhrase(arena, wo_phrase, negated);
            }
        }

        // Parse `<NP_list> enabled/active/on` and `<NP_list> disabled/inactive/off`
        // across the full clause BEFORE splitting Oxford-comma factor lists!
        const before_state_len = active.items.len + negated.items.len;
        try parseNaturalStateClause(arena, factor_part, active, negated);

        // Also handle bare `"with <NP_list>"` / `"using <NP_list>"` when `"enabled"` / `"active"`
        // was omitted (e.g. `"Ran batch with boron-catalyst and argon-purge; chamber faulted"`).
        if (active.items.len + negated.items.len == before_state_len) {
            try parseBareWithFactors(arena, factor_part, active, negated);
        }

        // Look for `"under <X>"` / `"in <X> mode"` / `"using <X>"` condition modifiers.
        for ([_][]const u8{ "under ", "in ", "using ", "during " }) |prep| {
            if (std.ascii.indexOfIgnoreCase(factor_part, prep)) |p_pos| {
                if (p_pos == 0 or !std.ascii.isAlphanumeric(factor_part[p_pos - 1])) {
                    const rest = factor_part[p_pos + prep.len ..];
                    for ([_][]const u8{ " mode", " condition", " override", " guard", " bypass", " fallback", " policy", " configuration", " regime", " path" }) |qual| {
                        if (std.ascii.indexOfIgnoreCase(rest, qual)) |q_pos| {
                            if (q_pos > 0 and q_pos <= 40) {
                                if (try normalizeFactorName(arena, rest[0..q_pos])) |nf| {
                                    try appendUniqueStr(arena, active, nf);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Subject extraction for empirical laws (`"running <subject> ..."` or `"<subject> -> <outcome>"`),
        // always extracted even when an `"under <E> mode"` modifier is also present!
        var found_verb_subject = false;
        for ([_][]const u8{ "running ", "executing ", "calling ", "invoking ", "operation ", "policy ", "endpoint ", "workflow " }) |verb| {
            if (std.ascii.indexOfIgnoreCase(factor_part, verb)) |v_pos| {
                if (v_pos == 0 or !std.ascii.isAlphanumeric(factor_part[v_pos - 1])) {
                    const rest = std.mem.trimStart(u8, factor_part[v_pos + verb.len ..], " \t");
                    var end: usize = 0;
                    while (end < rest.len and !std.ascii.isWhitespace(rest[end]) and rest[end] != ',' and rest[end] != ':') : (end += 1) {}
                    if (end >= 3) {
                        if (try normalizeFactorName(arena, rest[0..end])) |nf| {
                            try appendUniqueStr(arena, active, nf);
                            found_verb_subject = true;
                        }
                    }
                }
            }
        }
        if (!found_verb_subject and active.items.len == 0 and factor_part.len < clause.len) {
            // Arrow LHS without an explicit verb (`"ledger-sync -> quorum_commit"`).
            var lhs_clean = factor_part;
            for ([_][]const u8{ " under ", " in ", " with ", " during " }) |mod_sep| {
                if (std.ascii.indexOfIgnoreCase(lhs_clean, mod_sep)) |mp| {
                    lhs_clean = lhs_clean[0..mp];
                }
            }
            if (try normalizeFactorName(arena, lhs_clean)) |nf| {
                try appendUniqueStr(arena, active, nf);
            }
        }

        // Fallback binary outcome detection on the main result clause if not yet set.
        if (outcome_out.* == null) {
            if (try normalizeOutcomeValueMode(arena, clause, false)) |no| {
                outcome_out.* = no;
            }
        }
    }
}

fn parseNaturalStateClause(
    arena: std.mem.Allocator,
    clause: []const u8,
    active: *std.ArrayList([]const u8),
    negated: *std.ArrayList([]const u8),
) !void {
    const Marker = struct { text: []const u8, positive: bool };
    const markers = [_]Marker{
        .{ .text = " disabled", .positive = false },
        .{ .text = " inactive", .positive = false },
        .{ .text = " bypassed", .positive = false },
        .{ .text = " turned off", .positive = false },
        .{ .text = " switched off", .positive = false },
        .{ .text = " is off", .positive = false },
        .{ .text = " are off", .positive = false },
        .{ .text = " was off", .positive = false },
        .{ .text = " were off", .positive = false },
        .{ .text = " enabled", .positive = true },
        .{ .text = " active", .positive = true },
        .{ .text = " engaged", .positive = true },
        .{ .text = " turned on", .positive = true },
        .{ .text = " switched on", .positive = true },
        .{ .text = " is on", .positive = true },
        .{ .text = " are on", .positive = true },
        .{ .text = " was on", .positive = true },
        .{ .text = " were on", .positive = true },
    };

    // Walk left-to-right finding each earliest state marker in `remaining` so
    // `"With A, B, and C enabled"` keeps A, B, C together before `" enabled"`,
    // while `"With A enabled and B disabled"` splits cleanly at `" enabled"`!
    var cursor: usize = 0;
    while (cursor < clause.len) {
        const remaining = clause[cursor..];
        var earliest_pos: ?usize = null;
        var chosen: ?Marker = null;

        for (markers) |m| {
            if (std.ascii.indexOfIgnoreCase(remaining, m.text)) |pos| {
                const end_pos = pos + m.text.len;
                const word_boundary = end_pos == remaining.len or !std.ascii.isAlphanumeric(remaining[end_pos]);
                if (!word_boundary) continue;
                if (earliest_pos == null or pos < earliest_pos.? or (pos == earliest_pos.? and m.text.len > chosen.?.text.len)) {
                    earliest_pos = pos;
                    chosen = m;
                }
            }
        }

        const pos = earliest_pos orelse break;
        const m = chosen.?;
        var lead = std.mem.trim(u8, remaining[0..pos], " \t,");
        if (std.ascii.startsWithIgnoreCase(lead, "and ")) {
            lead = std.mem.trim(u8, lead[4..], " \t,");
        }
        const subjects = extractClauseLeadSubjects(lead);
        try appendFactorListPhrase(arena, subjects, if (m.positive) active else negated);
        cursor += pos + m.text.len;
    }
}

fn parseBareWithFactors(
    arena: std.mem.Allocator,
    clause: []const u8,
    active: *std.ArrayList([]const u8),
    negated: *std.ArrayList([]const u8),
) !void {
    for ([_][]const u8{ "with ", "using " }) |prep| {
        const pos = std.ascii.indexOfIgnoreCase(clause, prep) orelse continue;
        if (pos > 0 and std.ascii.isAlphanumeric(clause[pos - 1])) continue;
        const rest = std.mem.trimStart(u8, clause[pos + prep.len ..], " \t");
        if (rest.len == 0) continue;

        // Cut at the first predicate/outcome verb or parenthetical boundary.
        var end = rest.len;
        const stop_markers = [_][]const u8{
            " (",         " ->",        " =>",       " caused",
            " causes",    " triggered", " triggers", " produced",
            " produces",  " resulted",  " results",  " yielded",
            " yields",    " returned",  " returns",  " completed",
            " succeeded", " passed",    " failed",   " faulted",
            " crashed",   " tripped",   " aborted",  " routed",
            " routes",    " gave",      " led to",
        };
        for (stop_markers) |sm| {
            if (std.ascii.indexOfIgnoreCase(rest, sm)) |sp| {
                if (sp < end) end = sp;
            }
        }
        const span = std.mem.trim(u8, rest[0..end], " \t,");
        if (span.len == 0 or span.len > 96) continue;

        const span_words = try tokenizeLowerWords(arena, span);
        if (span_words.len == 0) continue;
        // Skip outcome phrases like `"failed with fault"` or `"completed with zero errors"`.
        var has_outcome_word = false;
        for (span_words) |w| {
            if (isBinaryFaultWord(w) or isBinaryOkWord(w)) {
                has_outcome_word = true;
                break;
            }
        }
        if (has_outcome_word) continue;

        if (std.ascii.startsWithIgnoreCase(span, "no ")) {
            try appendFactorListPhrase(arena, span[3..], negated);
        } else {
            try appendFactorListPhrase(arena, span, active);
        }
        return;
    }
}

fn extractClauseLeadSubjects(prefix: []const u8) []const u8 {
    var slice = std.mem.trim(u8, prefix, " \t\r\n");
    const intros = [_][]const u8{ "with ", "when ", "while ", "where ", "having ", "if " };
    for (intros) |intro| {
        if (std.ascii.indexOfIgnoreCase(slice, intro)) |pos| {
            if (pos == 0 or !std.ascii.isAlphanumeric(slice[pos - 1])) {
                slice = slice[pos + intro.len ..];
                break;
            }
        }
    }
    // Strip trailing auxiliary verb `"is"`, `"are"`, `"was"`, `"were"`
    for ([_][]const u8{ " is", " are", " was", " were" }) |aux| {
        if (slice.len > aux.len and std.ascii.eqlIgnoreCase(slice[slice.len - aux.len ..], aux)) {
            slice = slice[0 .. slice.len - aux.len];
            break;
        }
    }
    return std.mem.trim(u8, slice, " \t");
}

pub fn extractOutcomeEpisodes(arena: std.mem.Allocator, turns: []const TurnEpisode) ![]OutcomeEpisode {
    var out = std.ArrayList(OutcomeEpisode).empty;

    for (turns, 0..) |turn, t_idx| {
        var active = std.ArrayList([]const u8).empty;
        var negated = std.ArrayList([]const u8).empty;
        var tool_names = std.ArrayList([]const u8).empty;
        var evidence = std.ArrayList([]const u8).empty;
        var outcome: ?[]const u8 = null;
        var tool_outcome: ?[]const u8 = null;
        var migration = false;
        var privacy = turn.privacy_class;
        var ts = turn.timestamp;

        for (turn.items) |item| {
            const before_active = active.items.len;
            const before_neg = negated.items.len;
            const before_outcome = outcome;

            if (item.kind == .tool_call) {
                if (hasOpenHypothesisCue(item.text) or hasFalsificationCue(item.text)) continue;
                if (item.tool_name) |tname| {
                    if (try normalizeFactorName(arena, tname)) |nt| {
                        try appendUniqueStr(arena, &tool_names, try std.fmt.allocPrint(arena, "tool_{s}", .{nt}));
                    }
                }
                if (item.input_json) |inp| {
                    if (std.json.parseFromSliceLeaky(std.json.Value, arena, inp, .{})) |val| {
                        if (val == .object) {
                            try extractFactorsFromJsonObject(arena, val.object, &active, &negated, &outcome, 0);
                        }
                    } else |_| {}
                }
                if (item.output_json) |outp| {
                    if (std.json.parseFromSliceLeaky(std.json.Value, arena, outp, .{})) |val| {
                        if (val == .object) {
                            var dummy_a = std.ArrayList([]const u8).empty;
                            var dummy_n = std.ArrayList([]const u8).empty;
                            try extractFactorsFromJsonObject(arena, val.object, &dummy_a, &dummy_n, &outcome, 0);
                        }
                    } else |_| {}
                }
                if (item.error_text) |err_txt| {
                    if (std.mem.trim(u8, err_txt, " \t\r\n").len > 0) {
                        tool_outcome = (try normalizeOutcomeValue(arena, err_txt)) orelse "fault";
                    }
                }
                if (tool_outcome == null) {
                    if (item.status) |st| {
                        if (std.ascii.eqlIgnoreCase(st, "error") or std.ascii.eqlIgnoreCase(st, "failed")) {
                            tool_outcome = "fault";
                        } else if (std.ascii.eqlIgnoreCase(st, "success") or std.ascii.eqlIgnoreCase(st, "ok")) {
                            tool_outcome = "ok";
                        }
                    }
                }
            } else {
                // Filter out speculative open-hypothesis or falsification clauses per sentence so
                // multi-sentence logs ("Ruled out H1. With X enabled, run passed ok.") keep empirical trials!
                const item_clauses = try splitClausesForHypotheses(arena, item.text);
                var empirical_buf = std.ArrayList(u8).empty;
                for (item_clauses) |cl| {
                    if (hasOpenHypothesisCue(cl) or hasFalsificationCue(cl)) continue;
                    if (empirical_buf.items.len > 0) try empirical_buf.appendSlice(arena, ". ");
                    try empirical_buf.appendSlice(arena, cl);
                }
                if (empirical_buf.items.len == 0) continue;
                if (hasMigrationCue(empirical_buf.items)) migration = true;
                try extractFactorsAndOutcomeFromText(arena, empirical_buf.items, &active, &negated, &outcome);
            }

            const contributed = active.items.len > before_active or
                negated.items.len > before_neg or
                (outcome != null and before_outcome == null) or
                item.kind == .tool_call or
                item.kind == .observation;
            if (contributed) {
                try appendUniqueStr(arena, &evidence, item.qid);
                privacy = PrivacyClass.strictest(privacy, item.privacy_class);
                if (ts == null) ts = item.timestamp;
            }
        }

        const final_outcome = outcome orelse tool_outcome orelse continue;
        for (tool_names.items) |tn| try appendUniqueStr(arena, &active, tn);
        if (active.items.len == 0 or evidence.items.len == 0) continue;

        // Remove any factor that was simultaneously placed in both active and negated (active wins).
        var clean_neg = std.ArrayList([]const u8).empty;
        for (negated.items) |nf| {
            if (!sliceContains(active.items, nf)) try clean_neg.append(arena, nf);
        }
        std.mem.sort([]const u8, active.items, {}, strLessThan);
        std.mem.sort([]const u8, clean_neg.items, {}, strLessThan);

        try out.append(arena, .{
            .turn_seq = t_idx,
            .timestamp = ts,
            .factors = try active.toOwnedSlice(arena),
            .negated_factors = try clean_neg.toOwnedSlice(arena),
            .outcome = final_outcome,
            .has_migration_cue = migration,
            .privacy_class = privacy,
            .evidence_qids = try evidence.toOwnedSlice(arena),
        });
    }

    // Sort chronologically by timestamp, breaking ties by turn sequence.
    std.sort.insertion(OutcomeEpisode, out.items, {}, struct {
        fn before(_: void, left: OutcomeEpisode, right: OutcomeEpisode) bool {
            if (left.timestamp != null and right.timestamp != null) {
                const cmp = std.mem.order(u8, left.timestamp.?, right.timestamp.?);
                if (cmp != .eq) return cmp == .lt;
            }
            return left.turn_seq < right.turn_seq;
        }
    }.before);

    return out.toOwnedSlice(arena);
}

fn episodeHasFactor(ep: OutcomeEpisode, factor: []const u8) bool {
    return sliceContains(ep.factors, factor);
}

fn episodeHasAllFactors(ep: OutcomeEpisode, antecedent: []const []const u8) bool {
    for (antecedent) |f| {
        if (!sliceContains(ep.factors, f)) return false;
    }
    return true;
}

/// Induces contrastive 2-factor causal rules, 1-factor empirical/contrastive
/// rules, `ANOMALY_OF` boundary exceptions, and bitemporal `SUPERSEDES` regime
/// shifts from chronological `episodes`.
pub fn induceCausalRules(arena: std.mem.Allocator, episodes: []const OutcomeEpisode) ![]InducedCausalRule {
    var rules = std.ArrayList(InducedCausalRule).empty;
    if (episodes.len < 3) return rules.toOwnedSlice(arena);

    // Collect distinct factors appearing in >= 2 episodes as candidate base variables.
    var factor_counts = std.StringHashMap(usize).init(arena);
    for (episodes) |ep| {
        for (ep.factors) |f| {
            const entry = try factor_counts.getOrPut(f);
            if (entry.found_existing) entry.value_ptr.* += 1 else entry.value_ptr.* = 1;
        }
    }

    var candidate_factors = std.ArrayList([]const u8).empty;
    var fc_it = factor_counts.iterator();
    while (fc_it.next()) |entry| {
        if (entry.value_ptr.* >= 2) {
            try candidate_factors.append(arena, entry.key_ptr.*);
        }
    }
    std.mem.sort([]const u8, candidate_factors.items, {}, strLessThan);

    var subsumed_in_pair = std.StringHashMap(void).init(arena);

    // Pass A: 2-Factor Contrastive Conjunctive Rules (A ^ B => Y), requiring
    // explicit marginal contrasts (A ^ ~B => ~Y) and (~A ^ B => ~Y).
    // Skip synthetic `tool_*` fallback names in 2-factor pairings.
    for (candidate_factors.items, 0..) |fa, i| {
        if (std.mem.startsWith(u8, fa, "tool_")) continue;
        for (candidate_factors.items[i + 1 ..]) |fb| {
            if (std.mem.startsWith(u8, fb, "tool_")) continue;
            const pair = try arena.alloc([]const u8, 2);
            pair[0] = fa;
            pair[1] = fb;
            if (try evaluateAntecedent(arena, episodes, pair, true, &rules)) {
                try subsumed_in_pair.put(fa, {});
                try subsumed_in_pair.put(fb, {});
            }
        }
    }

    // Pass B: 1-Factor Contrastive or Consistent Empirical Rules (A => Y),
    // including non-monotonic regime shifts (R_1 -> R_2). Evaluate real domain
    // factors before synthetic `tool_*` fallback subjects.
    for (candidate_factors.items) |fa| {
        if (std.mem.startsWith(u8, fa, "tool_")) continue;
        if (subsumed_in_pair.contains(fa)) continue;
        const single = try arena.alloc([]const u8, 1);
        single[0] = fa;
        _ = try evaluateAntecedent(arena, episodes, single, false, &rules);
    }
    if (rules.items.len == 0) {
        for (candidate_factors.items) |fa| {
            if (!std.mem.startsWith(u8, fa, "tool_")) continue;
            const single = try arena.alloc([]const u8, 1);
            single[0] = fa;
            _ = try evaluateAntecedent(arena, episodes, single, false, &rules);
        }
    }

    try applyMigrationEraSupersession(arena, episodes, rules.items);
    return rules.toOwnedSlice(arena);
}

/// Closes `valid_to` and marks `state = "superseded"` on pre-migration 1-factor
/// rules when an explicit migration/cutover (`ep.has_migration_cue`) introduces
/// a distinct post-migration regime (`r_post`) and the pre-migration factor or
/// outcome never recurs at or after the migration timestamp.
fn applyMigrationEraSupersession(
    arena: std.mem.Allocator,
    episodes: []const OutcomeEpisode,
    rules: []InducedCausalRule,
) !void {
    if (rules.len < 2) return;

    // Identify post-migration rules whose very first episode began at an explicit
    // migration/cutover (`first_ep.has_migration_cue`) with a specific non-background outcome.
    var post_rule_idx: ?usize = null;
    var cutover_ts: ?[]const u8 = null;

    for (rules, 0..) |r, r_idx| {
        if (!std.mem.eql(u8, r.state, "current") or r.antecedent_factors.len != 1) continue;
        if (std.mem.eql(u8, r.outcome, "ok")) continue;
        const vf = r.valid_from orelse continue;
        var first_ep_has_mig = false;
        var min_ts: ?[]const u8 = null;
        for (episodes) |ep| {
            if (!episodeHasAllFactors(ep, r.antecedent_factors)) continue;
            const ts = ep.timestamp orelse vf;
            if (min_ts == null or std.mem.order(u8, ts, min_ts.?) == .lt) {
                min_ts = ts;
                first_ep_has_mig = ep.has_migration_cue;
            } else if (std.mem.eql(u8, ts, min_ts.?) and ep.has_migration_cue) {
                first_ep_has_mig = true;
            }
        }
        if (!first_ep_has_mig or min_ts == null) continue;
        if (cutover_ts == null or std.mem.order(u8, min_ts.?, cutover_ts.?) == .gt) {
            post_rule_idx = r_idx;
            cutover_ts = min_ts.?;
        }
    }

    const p_idx = post_rule_idx orelse return;
    const mig_ts = cutover_ts orelse return;
    const post_outcome = rules[p_idx].outcome;

    // Ensure no episode at or after `mig_ts` exhibits a pre-migration outcome != `post_outcome`.
    var first_superseded_idx: ?usize = null;
    var superseded_outcome_name: ?[]const u8 = null;

    for (rules, 0..) |*cand, c_idx| {
        if (c_idx == p_idx) continue;
        if (!std.mem.eql(u8, cand.state, "current") or cand.valid_to != null) continue;
        if (cand.antecedent_factors.len != 1) continue;
        if (std.mem.eql(u8, cand.outcome, post_outcome)) continue;
        const cand_vf = cand.valid_from orelse continue;
        if (std.mem.order(u8, cand_vf, mig_ts) != .lt) continue;

        // Verify ALL episodes carrying `cand`'s antecedent factor (and any episode
        // producing `cand.outcome`) occurred strictly before `mig_ts`.
        var seen_at_or_after_mig = false;
        for (episodes) |ep| {
            const ts = ep.timestamp orelse continue;
            if (std.mem.order(u8, ts, mig_ts) != .lt) {
                if (episodeHasAllFactors(ep, cand.antecedent_factors) or
                    std.mem.eql(u8, ep.outcome, cand.outcome))
                {
                    seen_at_or_after_mig = true;
                    break;
                }
            }
        }
        if (seen_at_or_after_mig) continue;

        cand.state = "superseded";
        cand.valid_to = mig_ts;
        cand.rule_key = try std.fmt.allocPrint(arena, "{s}=>{s}:superseded:{s}", .{
            cand.antecedent_factors[0],
            cand.outcome,
            cand_vf,
        });
        if (first_superseded_idx == null) {
            first_superseded_idx = c_idx;
            superseded_outcome_name = cand.outcome;
        }
    }

    if (first_superseded_idx) |sup_idx| {
        if (rules[p_idx].supersedes_rule_index == null) {
            rules[p_idx].supersedes_rule_index = sup_idx;
            if (superseded_outcome_name) |prev_out| {
                const note = try std.fmt.allocPrint(
                    arena,
                    " Regime shift at {s}: superseded prior outcome '{s}'.",
                    .{ mig_ts, prev_out },
                );
                rules[p_idx].base_text = try std.fmt.allocPrint(arena, "{s}{s}", .{ rules[p_idx].base_text, note });
                rules[p_idx].text = try std.fmt.allocPrint(arena, "{s}{s}", .{ rules[p_idx].text, note });
            }
        }
    }
}

fn evaluateAntecedent(
    arena: std.mem.Allocator,
    episodes: []const OutcomeEpisode,
    antecedent: []const []const u8,
    is_conjunctive_pair: bool,
    rules_out: *std.ArrayList(InducedCausalRule),
) !bool {
    var matching = std.ArrayList(usize).empty;
    for (episodes, 0..) |ep, idx| {
        if (episodeHasAllFactors(ep, antecedent)) {
            try matching.append(arena, idx);
        }
    }
    if (matching.items.len < (if (is_conjunctive_pair) @as(usize, 2) else @as(usize, 3))) return false;

    // Check for a chronological regime shift on `matching` episodes:
    // Pre-shift segment [0..split] establishes Y1 (>= 3 episodes of Y1,
    // allowing <= 2 extra-factor boundary outliers), and post-shift tail
    // [split..end] establishes Y2 != Y1 across >= 3 consecutive normal
    // episodes (or >= 2 consecutive episodes with an explicit migration cue).
    if (try detectRegimeShift(arena, episodes, matching.items, antecedent)) |shift| {
        const pre_built = (try buildSegmentRule(
            arena,
            episodes,
            matching.items[0..shift.split_pos],
            antecedent,
            shift.pre_outcome,
            is_conjunctive_pair,
            "superseded",
            shift.valid_from,
            shift.shift_time,
            null,
        )) orelse return false;

        const post_built = (try buildSegmentRule(
            arena,
            episodes,
            matching.items[shift.split_pos..],
            antecedent,
            shift.post_outcome,
            false, // Post-migration tail establishes the new regime on `antecedent` directly
            "current",
            shift.shift_time,
            null,
            shift.pre_outcome,
        )) orelse return false;

        const r1_index = rules_out.items.len;
        try rules_out.append(arena, pre_built);
        var r2 = post_built;
        r2.supersedes_rule_index = r1_index;
        try rules_out.append(arena, r2);
        return true;
    }

    // Single-regime evaluation across all `matching` episodes.
    const dominant = dominantOutcome(arena, episodes, matching.items) orelse return false;
    const valid_from = firstTimestamp(episodes, matching.items);
    const built = (try buildSegmentRule(
        arena,
        episodes,
        matching.items,
        antecedent,
        dominant,
        is_conjunctive_pair,
        "current",
        valid_from,
        null,
        null,
    )) orelse return false;

    // For 1-factor single-regime rules, reject trivial background status rules
    // (`outcome == "ok"` or `"fault"`) that merely track high-base-rate routine
    // background turns or have zero observed contrast where `~A => ~Y`.
    if (!is_conjunctive_pair and antecedent.len == 1) {
        const generic_binary = std.mem.eql(u8, dominant, "ok") or std.mem.eql(u8, dominant, "fault");
        if (generic_binary) {
            var total_dominant: usize = 0;
            for (episodes) |ep| {
                if (std.mem.eql(u8, ep.outcome, dominant)) total_dominant += 1;
            }
            if (episodes.len >= 8 and total_dominant * 2 >= episodes.len and built.contrast_count == 0 and built.boundary_exceptions.len == 0) return false;
            if (episodes.len >= 10 and total_dominant * 10 >= episodes.len * 7) return false;
            if (built.boundary_exceptions.len == 0) {
                var non_a_contrasts: usize = 0;
                for (episodes) |ep| {
                    if (!episodeHasFactor(ep, antecedent[0]) and !std.mem.eql(u8, ep.outcome, dominant)) {
                        non_a_contrasts += 1;
                    }
                }
                if (non_a_contrasts < 2) return false;
            }
        }
    }

    try rules_out.append(arena, built);
    return true;
}

const RegimeShiftPlan = struct {
    split_pos: usize,
    pre_outcome: []const u8,
    post_outcome: []const u8,
    valid_from: ?[]const u8,
    shift_time: ?[]const u8,
};

fn detectRegimeShift(
    arena: std.mem.Allocator,
    episodes: []const OutcomeEpisode,
    matching_indices: []const usize,
    antecedent: []const []const u8,
) !?RegimeShiftPlan {
    if (matching_indices.len < 5) return null;

    // Walk backwards from the end of `matching_indices` to find a pure tail of
    // a single outcome `post_outcome` under normal base conditions (not an
    // isolated extra-factor exception).
    const last_ep = episodes[matching_indices[matching_indices.len - 1]];
    const post_outcome = last_ep.outcome;

    var tail_start = matching_indices.len;
    var tail_has_migration = false;
    while (tail_start > 0) {
        const ep = episodes[matching_indices[tail_start - 1]];
        if (!std.mem.eql(u8, ep.outcome, post_outcome)) break;
        tail_start -= 1;
        if (ep.has_migration_cue) tail_has_migration = true;
    }
    var tail_len = matching_indices.len - tail_start;
    if (tail_len == 0 or tail_start < 3) return null;

    // Crucial distinction: if the first episode of this tail had an extra
    // outlier condition `E` that NONE of the subsequent tail episodes carry
    // (such as Track 4 Session 9 outlier `E` right before Session 10 migration!),
    // keep that extra-condition episode in the pre-shift segment as an
    // `ANOMALY_OF` outlier so `T_shift` lands precisely on the true migration!
    if (tail_len >= 4) {
        const lead_ep = episodes[matching_indices[tail_start]];
        if (lead_ep.factors.len > antecedent.len and !lead_ep.has_migration_cue) {
            var unique_extra = false;
            for (lead_ep.factors) |f| {
                if (sliceContains(antecedent, f)) continue;
                var seen_in_rest_of_tail = false;
                for (matching_indices[tail_start + 1 ..]) |later_idx| {
                    if (sliceContains(episodes[later_idx].factors, f)) {
                        seen_in_rest_of_tail = true;
                        break;
                    }
                }
                if (!seen_in_rest_of_tail) {
                    unique_extra = true;
                    break;
                }
            }
            if (unique_extra) {
                tail_start += 1;
                tail_len -= 1;
            }
        }
    }

    // Also reject a 2-episode tail that is purely explained by a shared extra
    // boundary-exception factor `C` without any migration cue (e.g. Track 1
    // ingesting 2 anomaly episodes `(A, B, C -> ok)` at the end of the timeline!).
    const min_tail: usize = if (tail_has_migration) 2 else 3;
    if (tail_len < min_tail) return null;

    if (!tail_has_migration) {
        // Check if every episode in the tail carries the exact same extra
        // factor `C` absent from the pre-shift episodes: if so, `C` is a
        // boundary exception (`ANOMALY_OF`), NOT an unconditional regime shift!
        const first_tail_ep = episodes[matching_indices[tail_start]];
        for (first_tail_ep.factors) |extra_cand| {
            if (sliceContains(antecedent, extra_cand)) continue;
            var in_all_tail = true;
            for (matching_indices[tail_start + 1 ..]) |ti| {
                if (!sliceContains(episodes[ti].factors, extra_cand)) {
                    in_all_tail = false;
                    break;
                }
            }
            if (!in_all_tail) continue;
            var in_any_pre = false;
            for (matching_indices[0..tail_start]) |pi| {
                if (sliceContains(episodes[pi].factors, extra_cand)) {
                    in_any_pre = true;
                    break;
                }
            }
            if (!in_any_pre) return null;
        }
    }

    const pre_outcome = dominantOutcome(arena, episodes, matching_indices[0..tail_start]) orelse return null;
    if (std.mem.eql(u8, pre_outcome, post_outcome)) return null;

    var pre_support: usize = 0;
    for (matching_indices[0..tail_start]) |pi| {
        if (std.mem.eql(u8, episodes[pi].outcome, pre_outcome)) pre_support += 1;
    }
    if (pre_support < 3) return null;

    return .{
        .split_pos = tail_start,
        .pre_outcome = pre_outcome,
        .post_outcome = post_outcome,
        .valid_from = firstTimestamp(episodes, matching_indices[0..tail_start]),
        .shift_time = episodes[matching_indices[tail_start]].timestamp,
    };
}

fn dominantOutcome(
    arena: std.mem.Allocator,
    episodes: []const OutcomeEpisode,
    indices: []const usize,
) ?[]const u8 {
    var counts = std.StringHashMap(usize).init(arena);
    var best_outcome: ?[]const u8 = null;
    var best_count: usize = 0;
    for (indices) |idx| {
        const out = episodes[idx].outcome;
        const entry = counts.getOrPut(out) catch return null;
        if (entry.found_existing) entry.value_ptr.* += 1 else entry.value_ptr.* = 1;
        if (entry.value_ptr.* > best_count) {
            best_count = entry.value_ptr.*;
            best_outcome = out;
        }
    }
    return best_outcome;
}

fn firstTimestamp(episodes: []const OutcomeEpisode, indices: []const usize) ?[]const u8 {
    for (indices) |idx| {
        if (episodes[idx].timestamp) |ts| return ts;
    }
    return null;
}

fn buildSegmentRule(
    arena: std.mem.Allocator,
    episodes: []const OutcomeEpisode,
    segment_indices: []const usize,
    antecedent: []const []const u8,
    target_outcome: []const u8,
    require_marginal_contrasts: bool,
    state: []const u8,
    valid_from: ?[]const u8,
    valid_to: ?[]const u8,
    superseded_outcome: ?[]const u8,
) !?InducedCausalRule {
    var support_indices = std.ArrayList(usize).empty;
    var contrary_indices = std.ArrayList(usize).empty;
    var privacy: PrivacyClass = .normal;

    for (segment_indices) |idx| {
        const ep = episodes[idx];
        privacy = PrivacyClass.strictest(privacy, ep.privacy_class);
        if (std.mem.eql(u8, ep.outcome, target_outcome)) {
            try support_indices.append(arena, idx);
        } else {
            try contrary_indices.append(arena, idx);
        }
    }

    const min_support: usize = if (superseded_outcome != null or require_marginal_contrasts) 2 else 3;
    if (support_indices.items.len < min_support) return null;

    // Identify boundary exceptions (`ANOMALY_OF`): up to 2 contrary episodes
    // explained by an extra factor `C` absent from the supporting episodes!
    var exceptions = std.ArrayList(BoundaryException).empty;
    var anomaly_qids = std.ArrayList([]const u8).empty;
    var unexplained_contrary: usize = 0;

    if (contrary_indices.items.len > 0) {
        if (contrary_indices.items.len > 2) return null;
        // Group contrary episodes by distinguishing extra factor `C`.
        var claimed_contrary = try arena.alloc(bool, contrary_indices.items.len);
        @memset(claimed_contrary, false);

        for (contrary_indices.items, 0..) |c_idx, pos| {
            if (claimed_contrary[pos]) continue;
            const c_ep = episodes[c_idx];
            var found_extra: ?[]const u8 = null;
            for ([_]bool{ false, true }) |allow_tool_prefix| {
                if (found_extra != null) break;
                for (c_ep.factors) |cand_f| {
                    if (!allow_tool_prefix and std.mem.startsWith(u8, cand_f, "tool_")) continue;
                    if (sliceContains(antecedent, cand_f)) continue;
                    var in_support = false;
                    for (support_indices.items) |s_idx| {
                        if (sliceContains(episodes[s_idx].factors, cand_f)) {
                            in_support = true;
                            break;
                        }
                    }
                    if (!in_support) {
                        found_extra = cand_f;
                        break;
                    }
                }
            }
            if (found_extra) |extra_cond| {
                var exc_ev = std.ArrayList([]const u8).empty;
                var earliest_exc_ts: ?[]const u8 = c_ep.timestamp;
                for (contrary_indices.items[pos..], pos..) |other_idx, other_pos| {
                    const other_ep = episodes[other_idx];
                    if (sliceContains(other_ep.factors, extra_cond) and std.mem.eql(u8, other_ep.outcome, c_ep.outcome)) {
                        claimed_contrary[other_pos] = true;
                        if (earliest_exc_ts == null) earliest_exc_ts = other_ep.timestamp;
                        for (other_ep.evidence_qids) |q| {
                            try appendUniqueStr(arena, &exc_ev, q);
                            try appendUniqueStr(arena, &anomaly_qids, q);
                        }
                    }
                }
                try exceptions.append(arena, .{
                    .condition = extra_cond,
                    .outcome = c_ep.outcome,
                    .observed_at = earliest_exc_ts,
                    .evidence_qids = try exc_ev.toOwnedSlice(arena),
                });
            } else {
                unexplained_contrary += 1;
            }
        }
    }

    // Reject noisy candidates whose unexplained contrary rate exceeds 20%.
    if (unexplained_contrary * 4 > support_indices.items.len) return null;

    // Verify marginal contrasts when required (for 2-factor conjunctive laws).
    var contrast_indices = std.ArrayList(usize).empty;
    if (require_marginal_contrasts and antecedent.len == 2) {
        const fa = antecedent[0];
        const fb = antecedent[1];
        var contrast_a_not_b: usize = 0;
        var contrast_not_a_b: usize = 0;
        var false_positive_a_only: usize = 0;
        var false_positive_b_only: usize = 0;

        for (episodes, 0..) |ep, idx| {
            const has_a = episodeHasFactor(ep, fa);
            const has_b = episodeHasFactor(ep, fb);
            if (has_a and !has_b) {
                if (!std.mem.eql(u8, ep.outcome, target_outcome)) {
                    contrast_a_not_b += 1;
                    try contrast_indices.append(arena, idx);
                } else {
                    false_positive_a_only += 1;
                }
            } else if (!has_a and has_b) {
                if (!std.mem.eql(u8, ep.outcome, target_outcome)) {
                    contrast_not_a_b += 1;
                    try contrast_indices.append(arena, idx);
                } else {
                    false_positive_b_only += 1;
                }
            }
        }
        // Both marginal contrasts must hold so neither A nor B alone explains Y.
        if (contrast_a_not_b == 0 or contrast_not_a_b == 0) return null;
        if (false_positive_a_only > contrast_a_not_b or false_positive_b_only > contrast_not_a_b) return null;
    } else if (antecedent.len == 1) {
        const fa = antecedent[0];
        for (episodes, 0..) |ep, idx| {
            if (!episodeHasFactor(ep, fa) and sliceContains(ep.negated_factors, fa)) {
                if (!std.mem.eql(u8, ep.outcome, target_outcome)) {
                    try contrast_indices.append(arena, idx);
                }
            }
        }
    }

    // Collect full provenance evidence QIDs:
    // 1. All positive supporting episodes in this regime segment
    // 2. Representative marginal contrast episodes (up to 2 per marginal side so
    //    `item.evidence` cites the minimal contrast evidence set without bloating!)
    // 3. All boundary exception (`ANOMALY_OF`) episodes (so forgetting the
    //    exception episodes triggers clean invalidation & re-induction!)
    var all_evidence = std.ArrayList([]const u8).empty;
    for (support_indices.items) |s_idx| {
        for (episodes[s_idx].evidence_qids) |q| try appendUniqueStr(arena, &all_evidence, q);
    }
    if (require_marginal_contrasts and antecedent.len == 2) {
        var added_a: usize = 0;
        var added_b: usize = 0;
        for (contrast_indices.items) |c_idx| {
            const ep = episodes[c_idx];
            if (episodeHasFactor(ep, antecedent[0]) and added_a < 2) {
                for (ep.evidence_qids) |q| try appendUniqueStr(arena, &all_evidence, q);
                added_a += 1;
            } else if (episodeHasFactor(ep, antecedent[1]) and added_b < 2) {
                for (ep.evidence_qids) |q| try appendUniqueStr(arena, &all_evidence, q);
                added_b += 1;
            }
        }
    }
    for (anomaly_qids.items) |aq| try appendUniqueStr(arena, &all_evidence, aq);

    // Format rule key, base_text, full text (with boundary exceptions / regime note), and search_text.
    var ant_str = std.ArrayList(u8).empty;
    for (antecedent, 0..) |f, idx| {
        if (idx > 0) try ant_str.appendSlice(arena, " AND ");
        try ant_str.appendSlice(arena, f);
    }

    const rule_key = try std.fmt.allocPrint(arena, "{s}=>{s}:{s}:{s}", .{
        ant_str.items,
        target_outcome,
        state,
        valid_from orelse "0",
    });

    var base_buf = std.ArrayList(u8).empty;
    if (antecedent.len == 2) {
        try base_buf.print(
            arena,
            "Induced causal rule: When {s} causes outcome '{s}' ({d} supporting episodes, contrasted against {d} single-factor control episodes where {s} alone or {s} alone did not produce '{s}').",
            .{ ant_str.items, target_outcome, support_indices.items.len, contrast_indices.items.len, antecedent[0], antecedent[1], target_outcome },
        );
    } else {
        try base_buf.print(
            arena,
            "Induced causal rule: Under {s}, outcome is '{s}' ({d} supporting episodes).",
            .{ ant_str.items, target_outcome, support_indices.items.len },
        );
    }
    if (superseded_outcome) |prev_out| {
        try base_buf.print(
            arena,
            " Regime shift at {s}: superseded prior outcome '{s}'.",
            .{ valid_from orelse "cutover", prev_out },
        );
    }
    const base_text = try base_buf.toOwnedSlice(arena);

    var full_buf = std.ArrayList(u8).empty;
    try full_buf.appendSlice(arena, base_text);
    for (exceptions.items) |exc| {
        try full_buf.print(
            arena,
            " Boundary exception (ANOMALY_OF): when '{s}' is also present/active, outcome flips to '{s}'.",
            .{ exc.condition, exc.outcome },
        );
    }
    const full_text = try full_buf.toOwnedSlice(arena);

    var search_buf = std.ArrayList(u8).empty;
    try search_buf.appendSlice(arena, "causal rule law outcome boundary exception ");
    for (antecedent) |f| {
        try search_buf.appendSlice(arena, f);
        try search_buf.append(arena, ' ');
        // Also index space-separated sub-words of snake_case factors (`alpha_mode` -> `alpha mode`)
        for (f) |ch| try search_buf.append(arena, if (ch == '_') ' ' else ch);
        try search_buf.append(arena, ' ');
    }
    try search_buf.appendSlice(arena, target_outcome);
    for (exceptions.items) |exc| {
        try search_buf.append(arena, ' ');
        try search_buf.appendSlice(arena, exc.condition);
        try search_buf.append(arena, ' ');
        for (exc.condition) |ch| try search_buf.append(arena, if (ch == '_') ' ' else ch);
        try search_buf.append(arena, ' ');
        try search_buf.appendSlice(arena, exc.outcome);
    }

    return InducedCausalRule{
        .rule_key = rule_key,
        .antecedent_factors = antecedent,
        .outcome = target_outcome,
        .state = state,
        .valid_from = valid_from,
        .valid_to = valid_to,
        .base_text = base_text,
        .text = full_text,
        .search_text = try search_buf.toOwnedSlice(arena),
        .support_count = support_indices.items.len,
        .contrast_count = contrast_indices.items.len,
        .boundary_exceptions = try exceptions.toOwnedSlice(arena),
        .anomaly_qids = try anomaly_qids.toOwnedSlice(arena),
        .evidence_qids = try all_evidence.toOwnedSlice(arena),
        .privacy_class = privacy,
    };
}

// ---------------------------------------------------------------------------
// 4. Cross-Cluster MMR & Constraint Salience Scoring (`thinkingMode: "expansive"`)

pub const MmrCandidate = struct {
    index: usize,
    session_key: ?[]const u8 = null,
    text: []const u8,
    base_score: f32,
    tokens: usize,
    is_non_speaker: bool = false,
};

pub const MmrOptions = struct {
    non_speaker_token_cap: ?usize = null,
    sim_penalty: f32 = 0.42,
    cluster_penalty: f32 = 0.48,
};

const constraint_keywords = [_][]const u8{
    "must",          "never",         "cannot",     "sla",
    "compliance",    "invariant",     "ceiling",    "limit",
    "cap",           "caps",          "capped",     "maximum",
    "minimum",       "prohibit",      "forbid",     "forbidden",
    "mandat",        "require",       "erasure",    "retention",
    "cryptographic", "amplification", "fanout",     "overhead",
    "isolation",     "speculative",   "violat",     "deadline",
    "budget",        "quota",         "threshold",  "bound",
    "constraint",    "guarantee",     "policy",     "uncompacted",
    "directive",     "covenant",      "revocation", "purge",
    "unpurgeable",   "immutable",     "enclave",    "blinded",
};

/// Scores architectural/operational constraint density in `[0.0, 1.0]`.
pub fn constraintSalienceScore(arena: std.mem.Allocator, text: []const u8) !f32 {
    const words = try tokenizeLowerWords(arena, text);
    if (words.len == 0) return 0;

    var hits: usize = 0;
    var matched_distinct: usize = 0;
    for (constraint_keywords) |kw| {
        var found = false;
        for (words) |w| {
            if (std.mem.startsWith(u8, w, kw)) {
                hits += 1;
                found = true;
            }
        }
        if (found) matched_distinct += 1;
    }
    if (matched_distinct == 0) return 0;

    // Numeric limits/SLAs (e.g. "60 seconds", "16x", "4 layers", "100ms") add signal
    // when paired with at least one constraint keyword.
    var has_number = false;
    for (text) |ch| {
        if (std.ascii.isDigit(ch)) {
            has_number = true;
            break;
        }
    }
    const num_bonus: f32 = if (has_number) 0.15 else 0.0;
    const density_bonus: f32 = if (matched_distinct >= 3) 0.16 else 0.0;
    const raw = @as(f32, @floatFromInt(matched_distinct)) * 0.22 + @as(f32, @floatFromInt(hits)) * 0.04 + num_bonus + density_bonus;
    return std.math.clamp(raw, 0.0, 1.0);
}

/// Non-stopword stemmed token set for Jaccard similarity & clustering.
pub fn contentTokenSet(arena: std.mem.Allocator, text: []const u8) ![][]const u8 {
    const words = try tokenizeLowerWords(arena, text);
    var set = std.ArrayList([]const u8).empty;
    for (words) |w| {
        if (w.len < 3 or isHypothesisStopword(w)) continue;
        const stem = stemSimple(w);
        if (stem.len < 3 or isHypothesisStopword(stem)) continue;
        try appendUniqueStr(arena, &set, stem);
    }
    std.mem.sort([]const u8, set.items, {}, strLessThan);
    return set.toOwnedSlice(arena);
}

pub fn jaccardSortedSets(left: []const []const u8, right: []const []const u8) f32 {
    if (left.len == 0 or right.len == 0) return 0;
    var common: usize = 0;
    var i: usize = 0;
    var j: usize = 0;
    while (i < left.len and j < right.len) {
        switch (std.mem.order(u8, left[i], right[j])) {
            .eq => {
                common += 1;
                i += 1;
                j += 1;
            },
            .lt => i += 1,
            .gt => j += 1,
        }
    }
    const union_len = left.len + right.len - common;
    if (union_len == 0) return 0;
    return @as(f32, @floatFromInt(common)) / @as(f32, @floatFromInt(union_len));
}

/// Groups `candidates` into topic/session clusters (same `session_key` OR
/// lexical Jaccard >= 0.20) and greedily selects items within `budget_tokens`
/// maximizing `score - sim_penalty * max_sim_to_selected - cluster_penalty * cluster_selected_count`.
/// Returns the selected `MmrCandidate.index` values in selection order.
pub fn selectCrossClusterMmr(
    arena: std.mem.Allocator,
    candidates: []const MmrCandidate,
    budget_tokens: usize,
) ![]usize {
    return selectCrossClusterMmrWithOptions(arena, candidates, budget_tokens, .{});
}

pub fn selectCrossClusterMmrWithOptions(
    arena: std.mem.Allocator,
    candidates: []const MmrCandidate,
    budget_tokens: usize,
    options: MmrOptions,
) ![]usize {
    var selected_out = std.ArrayList(usize).empty;
    if (candidates.len == 0 or budget_tokens == 0) return selected_out.toOwnedSlice(arena);

    const n = candidates.len;
    const token_sets = try arena.alloc([][]const u8, n);
    for (candidates, 0..) |cand, i| {
        token_sets[i] = try contentTokenSet(arena, cand.text);
    }

    // Union-Find clustering by session_key or lexical similarity >= 0.20.
    const parent = try arena.alloc(usize, n);
    for (parent, 0..) |*p, i| p.* = i;
    const findRoot = struct {
        fn call(par: []usize, x: usize) usize {
            var cur = x;
            while (par[cur] != cur) {
                par[cur] = par[par[cur]];
                cur = par[cur];
            }
            return cur;
        }
    }.call;

    for (0..n) |i| {
        for (i + 1..n) |j| {
            const same_session = if (candidates[i].session_key != null and candidates[j].session_key != null)
                std.mem.eql(u8, candidates[i].session_key.?, candidates[j].session_key.?)
            else
                false;
            const sim = if (same_session) 1.0 else jaccardSortedSets(token_sets[i], token_sets[j]);
            if (same_session or sim >= 0.20) {
                const ri = findRoot(parent, i);
                const rj = findRoot(parent, j);
                if (ri != rj) parent[ri] = rj;
            }
        }
    }

    const cluster_of = try arena.alloc(usize, n);
    for (0..n) |i| cluster_of[i] = findRoot(parent, i);

    const picked = try arena.alloc(bool, n);
    @memset(picked, false);
    const cluster_picks = try arena.alloc(usize, n);
    @memset(cluster_picks, 0);
    const speaker_cluster_picks = try arena.alloc(usize, n);
    @memset(speaker_cluster_picks, 0);
    var picked_positions = std.ArrayList(usize).empty;

    var used_tokens: usize = 0;
    var non_speaker_tokens: usize = 0;
    const passes: usize = if (options.non_speaker_token_cap != null) 2 else 1;
    for (0..passes) |pass_idx| {
        const enforce_ns_cap = pass_idx == 0 and options.non_speaker_token_cap != null;
        while (used_tokens < budget_tokens) {
            var best_pos: ?usize = null;
            var best_mmr: f32 = -1e9;

            for (candidates, 0..) |cand, pos| {
                if (picked[pos]) continue;
                if (used_tokens + cand.tokens > budget_tokens) continue;
                if (enforce_ns_cap and cand.is_non_speaker) {
                    if (non_speaker_tokens + cand.tokens > options.non_speaker_token_cap.?) continue;
                }

                var max_sim: f32 = 0;
                for (picked_positions.items) |prev_pos| {
                    const sim = jaccardSortedSets(token_sets[pos], token_sets[prev_pos]);
                    if (sim > max_sim) max_sim = sim;
                }
                const raw_c_count = if (options.non_speaker_token_cap != null and !cand.is_non_speaker)
                    speaker_cluster_picks[cluster_of[pos]]
                else
                    cluster_picks[cluster_of[pos]];
                const c_count: f32 = @floatFromInt(raw_c_count);
                const mmr = cand.base_score - options.sim_penalty * max_sim - options.cluster_penalty * c_count;
                if (best_pos == null or mmr > best_mmr) {
                    best_mmr = mmr;
                    best_pos = pos;
                }
            }

            const chosen = best_pos orelse break;
            picked[chosen] = true;
            cluster_picks[cluster_of[chosen]] += 1;
            if (!candidates[chosen].is_non_speaker) {
                speaker_cluster_picks[cluster_of[chosen]] += 1;
            } else {
                non_speaker_tokens += candidates[chosen].tokens;
            }
            used_tokens += candidates[chosen].tokens;
            try picked_positions.append(arena, chosen);
            try selected_out.append(arena, candidates[chosen].index);
        }
    }

    return selected_out.toOwnedSlice(arena);
}

// ---------------------------------------------------------------------------
// Utility Helpers

fn appendUniqueStr(arena: std.mem.Allocator, list: *std.ArrayList([]const u8), item: []const u8) !void {
    for (list.items) |existing| {
        if (std.mem.eql(u8, existing, item)) return;
    }
    try list.append(arena, item);
}

fn sliceContains(list: []const []const u8, needle: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, needle)) return true;
    }
    return false;
}

fn countSharedStrings(left: []const []const u8, right: []const []const u8) usize {
    var count: usize = 0;
    for (left) |l| {
        if (sliceContains(right, l)) count += 1;
    }
    return count;
}

fn sameStringSet(left: []const []const u8, right: []const []const u8) bool {
    if (left.len != right.len) return false;
    return countSharedStrings(left, right) == left.len;
}

fn strLessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

// ---------------------------------------------------------------------------
// Unit Tests

test "de-lexicalized structural signature matches isomorphic mechanisms with zero shared domain nouns" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // Domain A: Audio DSP ring buffer
    const dsp_source =
        "Audio ring-buffer glitch caused by advancing the read watermark before downstream frame validation completes during backpressure retry; fixed via two-phase lease commit.";
    const dsp_sig = try extractStructuralSignature(arena, dsp_source);
    try std.testing.expect(sliceContains(dsp_sig.composite_tags, "premature_progress_advance_before_ack"));
    try std.testing.expect(sliceContains(dsp_sig.composite_tags, "retry_amplification_duplicate_effect"));
    try std.testing.expect(sliceContains(dsp_sig.composite_tags, "two_phase_commit_ack_gate"));
    // Verify de-lexicalized searchText strips domain nouns ("audio", "ring", "invoice", "webhook").
    try std.testing.expect(std.ascii.indexOfIgnoreCase(dsp_sig.search_text, "audio") == null);
    try std.testing.expect(std.ascii.indexOfIgnoreCase(dsp_sig.search_text, "ring") == null);

    // Domain B: Billing webhook processor (0% domain noun overlap with DSP)
    const billing_query =
        "Invoice webhook processor double-charging under downstream gateway timeouts because the stream cursor advances prior to idempotency confirmation.";
    const billing_sig = try extractStructuralSignature(arena, billing_query);
    const match_score = scoreAnalogicalMatch(billing_sig, dsp_sig.composite_tags, dsp_sig.op_mask);
    try std.testing.expect(match_score >= 0.85);

    // Domain C (Non-software!): Automated lab titration carousel
    const lab_query =
        "Automated titration carousel overdosed wells during pneumatic stall recovery because the tray stepper indexed forward ahead of optical meniscus verification.";
    const lab_sig = try extractStructuralSignature(arena, lab_query);
    try std.testing.expect(scoreAnalogicalMatch(lab_sig, dsp_sig.composite_tags, dsp_sig.op_mask) >= 0.80);

    // Unrelated mechanism (delayed feedback oscillation) scores low against cursor-advance query.
    const osc_source =
        "Thermal chamber heater oscillated wildly because controller reacted to lagged 60s window telemetry; stabilized by adding a deadband holdoff filter.";
    const osc_sig = try extractStructuralSignature(arena, osc_source);
    try std.testing.expect(sliceContains(osc_sig.composite_tags, "delayed_feedback_oscillation"));
    try std.testing.expect(sliceContains(osc_sig.composite_tags, "deadband_holdoff_stabilizer"));
    try std.testing.expect(scoreAnalogicalMatch(billing_sig, osc_sig.composite_tags, osc_sig.op_mask) < 0.25);
}

test "epistemic frontier extracts falsified and open hypotheses and matches zero-symptom prospective clue" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const turns = [_]TurnEpisode{
        .{
            .turn_qid = "q_turn_1",
            .timestamp = "2026-01-05T10:00:00Z",
            .seq = 0,
            .items = &.{.{
                .qid = "q_msg_1",
                .kind = .message,
                .text = "Investigating intermittent state corruption. Tested and falsified Hypothesis H1 (network framing) and Hypothesis H2 (allocator alignment). Suspect background compactor races with snapshot reader if component `X` drops read locks early - cannot reproduce yet.",
            }},
        },
        .{
            .turn_qid = "q_turn_2",
            .timestamp = "2026-01-08T10:00:00Z",
            .seq = 1,
            .items = &.{.{
                .qid = "q_msg_2",
                .kind = .message,
                .text = "Updated CSS typography tokens for the marketing landing page.",
            }},
        },
        .{
            .turn_qid = "q_turn_3",
            .timestamp = "2026-01-14T15:30:00Z",
            .seq = 2,
            .items = &.{.{
                .qid = "q_obs_11",
                .kind = .observation,
                .text = "[component-X] releasing shared read guard prior to page flush on fast-path",
            }},
        },
    };

    const hyps = try extractAndMatchHypotheses(arena, &turns);
    var falsified_count: usize = 0;
    var open_count: usize = 0;
    for (hyps) |h| {
        if (h.state == .falsified) {
            falsified_count += 1;
        } else if (h.state == .open) {
            open_count += 1;
            try std.testing.expectEqual(@as(usize, 1), h.illuminated_by_qids.len);
            try std.testing.expectEqualStrings("q_obs_11", h.illuminated_by_qids[0]);
            try std.testing.expect(sliceContains(h.evidence_qids, "q_msg_1"));
            try std.testing.expect(sliceContains(h.evidence_qids, "q_obs_11"));
        }
    }
    try std.testing.expectEqual(@as(usize, 2), falsified_count);
    try std.testing.expectEqual(@as(usize, 1), open_count);
}

test "contrastive 2-factor causal rule induction, boundary exception, and clean forgetting unlearning" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // 10 base episodes (3 A&~B -> ok, 3 ~A&B -> ok, 4 A&B -> fault) + 2 anomaly episodes (A&B&C -> ok)
    const turns = [_]TurnEpisode{
        .{ .turn_qid = "t1", .timestamp = "2026-01-01T10:00:00Z", .items = &.{.{ .qid = "m1", .kind = .message, .text = "With alpha-flux enabled and beta-valve disabled, batch completed ok." }} },
        .{ .turn_qid = "t2", .timestamp = "2026-01-02T10:00:00Z", .items = &.{.{ .qid = "m2", .kind = .message, .text = "With alpha-flux enabled and beta-valve disabled, run passed cleanly." }} },
        .{ .turn_qid = "t3", .timestamp = "2026-01-03T10:00:00Z", .items = &.{.{ .qid = "m3", .kind = .tool_call, .text = "run_trial", .input_json = "{\"alpha_flux\":true,\"beta_valve\":false}", .status = "success" }} },
        .{ .turn_qid = "t4", .timestamp = "2026-01-04T10:00:00Z", .items = &.{.{ .qid = "m4", .kind = .message, .text = "With beta-valve enabled and alpha-flux disabled, batch completed ok." }} },
        .{ .turn_qid = "t5", .timestamp = "2026-01-05T10:00:00Z", .items = &.{.{ .qid = "m5", .kind = .tool_call, .text = "run_trial", .input_json = "{\"alpha_flux\":false,\"beta_valve\":true}", .status = "success" }} },
        .{ .turn_qid = "t6", .timestamp = "2026-01-06T10:00:00Z", .items = &.{.{ .qid = "m6", .kind = .message, .text = "When only beta-valve was active, run succeeded." }} },
        .{ .turn_qid = "t7", .timestamp = "2026-01-07T10:00:00Z", .items = &.{.{ .qid = "m7", .kind = .message, .text = "With alpha-flux and beta-valve enabled, batch faulted." }} },
        .{ .turn_qid = "t8", .timestamp = "2026-01-08T10:00:00Z", .items = &.{.{ .qid = "m8", .kind = .tool_call, .text = "run_trial", .input_json = "{\"alpha_flux\":true,\"beta_valve\":true}", .status = "error", .error_text = "fault" }} },
        .{ .turn_qid = "t9", .timestamp = "2026-01-09T10:00:00Z", .items = &.{.{ .qid = "m9", .kind = .message, .text = "With alpha_flux=on, beta_valve=on -> outcome=fault" }} },
        .{ .turn_qid = "t10", .timestamp = "2026-01-10T10:00:00Z", .items = &.{.{ .qid = "m10", .kind = .message, .text = "When alpha-flux and beta-valve were active, verification failed with fault." }} },
        .{ .turn_qid = "t11", .timestamp = "2026-01-11T10:00:00Z", .items = &.{.{ .qid = "m11", .kind = .message, .text = "With alpha-flux, beta-valve, and cryo-dampener enabled, batch succeeded without fault." }} },
        .{ .turn_qid = "t12", .timestamp = "2026-01-12T10:00:00Z", .items = &.{.{ .qid = "m12", .kind = .tool_call, .text = "run_trial", .input_json = "{\"alpha_flux\":true,\"beta_valve\":true,\"cryo_dampener\":true}", .status = "success" }} },
    };

    const all_episodes = try extractOutcomeEpisodes(arena, &turns);
    try std.testing.expectEqual(@as(usize, 12), all_episodes.len);
    const rules_with_exc = try induceCausalRules(arena, all_episodes);
    try std.testing.expectEqual(@as(usize, 1), rules_with_exc.len);
    const rule = rules_with_exc[0];
    try std.testing.expectEqualStrings("current", rule.state);
    try std.testing.expectEqualStrings("fault", rule.outcome);
    try std.testing.expectEqual(@as(usize, 2), rule.antecedent_factors.len);
    try std.testing.expectEqualStrings("alpha_flux", rule.antecedent_factors[0]);
    try std.testing.expectEqualStrings("beta_valve", rule.antecedent_factors[1]);
    try std.testing.expectEqual(@as(usize, 1), rule.boundary_exceptions.len);
    try std.testing.expectEqualStrings("cryo_dampener", rule.boundary_exceptions[0].condition);
    try std.testing.expectEqualStrings("ok", rule.boundary_exceptions[0].outcome);
    try std.testing.expect(sliceContains(rule.anomaly_qids, "m11"));
    try std.testing.expect(sliceContains(rule.anomaly_qids, "m12"));

    // Forgetting t11 & t12 and re-inducing retains the clean base law with zero mention of cryo_dampener!
    const base_episodes = try extractOutcomeEpisodes(arena, turns[0..10]);
    const rules_after_forget = try induceCausalRules(arena, base_episodes);
    try std.testing.expectEqual(@as(usize, 1), rules_after_forget.len);
    try std.testing.expectEqual(@as(usize, 0), rules_after_forget[0].boundary_exceptions.len);
    try std.testing.expect(std.mem.indexOf(u8, rules_after_forget[0].text, "cryo_dampener") == null);
    try std.testing.expect(std.mem.indexOf(u8, rules_after_forget[0].search_text, "cryo") == null);
}

test "bitemporal belief revision separates single outlier from sustained regime shift" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const turns = [_]TurnEpisode{
        .{ .turn_qid = "s1", .timestamp = "2026-01-01T10:00:00Z", .items = &.{.{ .qid = "e1", .kind = .message, .text = "Running ledger-sync -> quorum_commit" }} },
        .{ .turn_qid = "s2", .timestamp = "2026-01-02T10:00:00Z", .items = &.{.{ .qid = "e2", .kind = .message, .text = "Running ledger-sync -> quorum_commit" }} },
        .{ .turn_qid = "s3", .timestamp = "2026-01-03T10:00:00Z", .items = &.{.{ .qid = "e3", .kind = .message, .text = "Running ledger-sync -> quorum_commit" }} },
        .{ .turn_qid = "s4", .timestamp = "2026-01-04T10:00:00Z", .items = &.{.{ .qid = "e4", .kind = .message, .text = "Running ledger-sync -> quorum_commit" }} },
        // Session 5: single outlier under edge condition `dr_drill`
        .{ .turn_qid = "s5", .timestamp = "2026-01-05T10:00:00Z", .items = &.{.{ .qid = "e5", .kind = .message, .text = "Running ledger-sync under dr-drill mode -> strict_quarantine" }} },
        // Phase 2 check: before sessions 6..9 arrive, R1 stays current with dr_drill as ANOMALY_OF!
        .{ .turn_qid = "s6", .timestamp = "2026-02-01T10:00:00Z", .items = &.{.{ .qid = "e6", .kind = .message, .text = "After v2 migration, running ledger-sync -> strict_quarantine" }} },
        .{ .turn_qid = "s7", .timestamp = "2026-02-02T10:00:00Z", .items = &.{.{ .qid = "e7", .kind = .message, .text = "Running ledger-sync -> strict_quarantine" }} },
        .{ .turn_qid = "s8", .timestamp = "2026-02-03T10:00:00Z", .items = &.{.{ .qid = "e8", .kind = .message, .text = "Running ledger-sync -> strict_quarantine" }} },
        .{ .turn_qid = "s9", .timestamp = "2026-02-04T10:00:00Z", .items = &.{.{ .qid = "e9", .kind = .message, .text = "Running ledger-sync -> strict_quarantine" }} },
    };

    // Check at Session 5 (outlier only):
    const ep_phase2 = try extractOutcomeEpisodes(arena, turns[0..5]);
    const rules_phase2 = try induceCausalRules(arena, ep_phase2);
    try std.testing.expectEqual(@as(usize, 1), rules_phase2.len);
    try std.testing.expectEqualStrings("current", rules_phase2[0].state);
    try std.testing.expectEqualStrings("quorum_commit", rules_phase2[0].outcome);
    try std.testing.expectEqual(@as(usize, 1), rules_phase2[0].boundary_exceptions.len);
    try std.testing.expectEqualStrings("dr_drill", rules_phase2[0].boundary_exceptions[0].condition);

    // Check at Session 9 (sustained regime shift starting at 2026-02-01T10:00:00Z!):
    const ep_phase3 = try extractOutcomeEpisodes(arena, &turns);
    const rules_phase3 = try induceCausalRules(arena, ep_phase3);
    try std.testing.expectEqual(@as(usize, 2), rules_phase3.len);
    const r1 = rules_phase3[0];
    const r2 = rules_phase3[1];
    try std.testing.expectEqualStrings("superseded", r1.state);
    try std.testing.expectEqualStrings("quorum_commit", r1.outcome);
    try std.testing.expectEqualStrings("2026-01-01T10:00:00Z", r1.valid_from.?);
    try std.testing.expectEqualStrings("2026-02-01T10:00:00Z", r1.valid_to.?);

    try std.testing.expectEqualStrings("current", r2.state);
    try std.testing.expectEqualStrings("strict_quarantine", r2.outcome);
    try std.testing.expectEqualStrings("2026-02-01T10:00:00Z", r2.valid_from.?);
    try std.testing.expect(r2.valid_to == null);
    try std.testing.expectEqual(@as(?usize, 0), r2.supersedes_rule_index);
    try std.testing.expect(!sliceContains(r2.evidence_qids, "e5"));
    try std.testing.expect(sliceContains(r2.evidence_qids, "e6"));
}

test "cross-cluster MMR bridges 3 independent constraint clusters amidst 25 noisy distractors" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var candidates = std.ArrayList(MmrCandidate).empty;
    // 25 high-lexical-overlap distractor items all talking about speculative agent forks
    for (0..25) |idx| {
        try candidates.append(arena, .{
            .index = idx,
            .session_key = try std.fmt.allocPrint(arena, "sess_dist_{d}", .{idx / 3}),
            .text = "Speculative subagent workspace fork benchmark log showing fast local branch startup.",
            .base_score = 0.88 - @as(f32, @floatFromInt(idx)) * 0.005,
            .tokens = 90,
        });
    }
    // 3 distinct constraint clusters (indices 100, 101, 102)
    try candidates.append(arena, .{
        .index = 100,
        .session_key = "sess_compliance_a",
        .text = "Compliance SLA invariant: hard deletion must complete cryptographic erasure within 60 seconds with zero retained snapshot copies.",
        .base_score = 0.82,
        .tokens = 110,
    });
    try candidates.append(arena, .{
        .index = 101,
        .session_key = "sess_storage_b",
        .text = "Storage page fanout ceiling caps uncompacted delta layers at 4 maximum before write amplification exceeds 16x.",
        .base_score = 0.79,
        .tokens = 110,
    });
    try candidates.append(arena, .{
        .index = 102,
        .session_key = "sess_isolation_c",
        .text = "Multi-agent speculative isolation policy requires each subagent branch to avoid mutating shared parent index pages.",
        .base_score = 0.91,
        .tokens = 110,
    });

    const selected = try selectCrossClusterMmr(arena, candidates.items, 650);
    var has_a = false;
    var has_b = false;
    var has_c = false;
    for (selected) |id| {
        if (id == 100) has_a = true;
        if (id == 101) has_b = true;
        if (id == 102) has_c = true;
    }
    try std.testing.expect(has_a and has_b and has_c);
}

test "era-cutover migration supersedes distinct pre-migration version factor rules" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // Pre-migration uses factor `engine_v1` (Jan 1..4 -> stale_fallback), outlier on Jan 5,
    // and post-migration switches to `engine_v2` (`has_migration_cue = true`, Feb 1..4 -> strict_reject).
    const episodes = [_]OutcomeEpisode{
        .{ .turn_seq = 0, .timestamp = "2026-01-01T10:00:00Z", .factors = &.{"engine_v1"}, .negated_factors = &.{}, .outcome = "stale_fallback", .has_migration_cue = false, .privacy_class = .normal, .evidence_qids = &.{"q1"} },
        .{ .turn_seq = 1, .timestamp = "2026-01-02T10:00:00Z", .factors = &.{"engine_v1"}, .negated_factors = &.{}, .outcome = "stale_fallback", .has_migration_cue = false, .privacy_class = .normal, .evidence_qids = &.{"q2"} },
        .{ .turn_seq = 2, .timestamp = "2026-01-03T10:00:00Z", .factors = &.{"engine_v1"}, .negated_factors = &.{}, .outcome = "stale_fallback", .has_migration_cue = false, .privacy_class = .normal, .evidence_qids = &.{"q3"} },
        .{ .turn_seq = 3, .timestamp = "2026-01-04T10:00:00Z", .factors = &.{"engine_v1"}, .negated_factors = &.{}, .outcome = "stale_fallback", .has_migration_cue = false, .privacy_class = .normal, .evidence_qids = &.{"q4"} },
        .{ .turn_seq = 4, .timestamp = "2026-01-05T10:00:00Z", .factors = &.{ "engine_v1", "debug_override" }, .negated_factors = &.{}, .outcome = "local_warn", .has_migration_cue = false, .privacy_class = .normal, .evidence_qids = &.{"q5"} },
        .{ .turn_seq = 5, .timestamp = "2026-02-01T10:00:00Z", .factors = &.{"engine_v2"}, .negated_factors = &.{}, .outcome = "strict_reject", .has_migration_cue = true, .privacy_class = .normal, .evidence_qids = &.{"q6"} },
        .{ .turn_seq = 6, .timestamp = "2026-02-02T10:00:00Z", .factors = &.{"engine_v2"}, .negated_factors = &.{}, .outcome = "strict_reject", .has_migration_cue = false, .privacy_class = .normal, .evidence_qids = &.{"q7"} },
        .{ .turn_seq = 7, .timestamp = "2026-02-03T10:00:00Z", .factors = &.{"engine_v2"}, .negated_factors = &.{}, .outcome = "strict_reject", .has_migration_cue = false, .privacy_class = .normal, .evidence_qids = &.{"q8"} },
        .{ .turn_seq = 8, .timestamp = "2026-02-04T10:00:00Z", .factors = &.{"engine_v2"}, .negated_factors = &.{}, .outcome = "strict_reject", .has_migration_cue = false, .privacy_class = .normal, .evidence_qids = &.{"q9"} },
    };

    const rules = try induceCausalRules(arena, &episodes);
    try std.testing.expectEqual(@as(usize, 2), rules.len);

    var saw_v1_superseded = false;
    var saw_v2_current = false;
    for (rules) |r| {
        if (std.mem.eql(u8, r.antecedent_factors[0], "engine_v1")) {
            try std.testing.expectEqualStrings("superseded", r.state);
            try std.testing.expectEqualStrings("2026-02-01T10:00:00Z", r.valid_to.?);
            saw_v1_superseded = true;
        } else if (std.mem.eql(u8, r.antecedent_factors[0], "engine_v2")) {
            try std.testing.expectEqualStrings("current", r.state);
            try std.testing.expectEqualStrings("2026-02-01T10:00:00Z", r.valid_from.?);
            try std.testing.expect(r.valid_to == null);
            try std.testing.expect(r.supersedes_rule_index != null);
            try std.testing.expect(std.mem.indexOf(u8, r.text, "superseded prior outcome 'stale_fallback'") != null);
            saw_v2_current = true;
        }
    }
    try std.testing.expect(saw_v1_superseded and saw_v2_current);
}

test "open structural similarity matches out-of-taxonomy priority inversion mechanism" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const rover_delex =
        "[MediumPriorityContender] --(preempt_low_priority_resource_holder)--> [UnboundedPriorityInversionStarvation]; [TransitivePriorityInheritance] priority_inversion resource_lock_starvation scheduling_elevation";
    const oltp_query_delex =
        "[MediumPriorityWorkload] --(preempts_low_priority_token_holder)--> [HighPriorityWaiterStarvation] priority_inversion exclusive_resource_starvation priority_inheritance";
    const unrelated_stampede =
        "[SynchronizedEntryExpiry] --(concurrent_miss_storm)--> [OriginOverloadStampede] thundering_herd request_coalescing expiration_jitter";

    const match_sim = try scoreOpenStructuralSimilarity(arena, oltp_query_delex, rover_delex);
    const mismatch_sim = try scoreOpenStructuralSimilarity(arena, oltp_query_delex, unrelated_stampede);
    try std.testing.expect(match_sim >= 0.45);
    try std.testing.expect(mismatch_sim < 0.22);
}

test "cross-cluster MMR speaker cap prevents verbose assistant replies from poisoning user turns" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const cands = [_]MmrCandidate{
        .{
            .index = 0,
            .session_key = "s10",
            .text = "Here is a comprehensive parenting guide with ten resources for supporting Alex.",
            .base_score = 0.88,
            .tokens = 180,
            .is_non_speaker = true,
        },
        .{
            .index = 1,
            .session_key = "s12",
            .text = "Here are twelve detailed career transition strategies and resume frameworks.",
            .base_score = 0.85,
            .tokens = 260,
            .is_non_speaker = true,
        },
        .{
            .index = 2,
            .session_key = "s10",
            .text = "Thanks for those resources. Alex just turned twenty-one last month.",
            .base_score = 0.72,
            .tokens = 60,
            .is_non_speaker = false,
        },
        .{
            .index = 3,
            .session_key = "s21",
            .text = "I am thirty-two years old now and considering switching careers.",
            .base_score = 0.68,
            .tokens = 60,
            .is_non_speaker = false,
        },
    };

    const selected = try selectCrossClusterMmrWithOptions(arena, &cands, 500, .{
        .non_speaker_token_cap = 180,
        .sim_penalty = 0.22,
        .cluster_penalty = 0.20,
    });
    var has_user_s10 = false;
    var has_user_s21 = false;
    for (selected) |idx| {
        if (idx == 2) has_user_s10 = true;
        if (idx == 3) has_user_s21 = true;
    }
    try std.testing.expect(has_user_s10 and has_user_s21);
}

// ---------------------------------------------------------------------------
// 5. Sleep-Time Rumination: Procedural Playbook Compilation & Contradiction Discovery

fn isPositiveToolOrEpisodeStatus(status_opt: ?[]const u8, err_opt: ?[]const u8) bool {
    if (err_opt) |err| {
        if (std.mem.trim(u8, err, " \t\r\n").len > 0) return false;
    }
    const st = std.mem.trim(u8, status_opt orelse return true, " \t\r\n");
    if (st.len == 0) return true;
    return std.ascii.eqlIgnoreCase(st, "ok") or
        std.ascii.eqlIgnoreCase(st, "success") or
        std.ascii.eqlIgnoreCase(st, "passed") or
        std.ascii.eqlIgnoreCase(st, "completed");
}

fn isFailedToolOrEpisodeStatus(status_opt: ?[]const u8, err_opt: ?[]const u8) bool {
    if (err_opt) |err| {
        if (std.mem.trim(u8, err, " \t\r\n").len > 0) return true;
    }
    const st = std.mem.trim(u8, status_opt orelse return false, " \t\r\n");
    if (st.len == 0) return false;
    return std.ascii.eqlIgnoreCase(st, "error") or
        std.ascii.eqlIgnoreCase(st, "failed") or
        std.ascii.eqlIgnoreCase(st, "fault") or
        std.ascii.eqlIgnoreCase(st, "timeout") or
        std.ascii.eqlIgnoreCase(st, "aborted");
}

fn hasPositiveResolutionPhrase(text: []const u8) bool {
    return containsPhraseIgnoreCase(text, "passed") or
        containsPhraseIgnoreCase(text, "succeeded") or
        containsPhraseIgnoreCase(text, "solved") or
        containsPhraseIgnoreCase(text, "unlocked") or
        containsPhraseIgnoreCase(text, "resolved") or
        containsPhraseIgnoreCase(text, "verified") or
        containsPhraseIgnoreCase(text, "fixed") or
        containsPhraseIgnoreCase(text, "stabilized") or
        containsPhraseIgnoreCase(text, "0 issues") or
        containsPhraseIgnoreCase(text, "zero errors") or
        containsPhraseIgnoreCase(text, "completed cleanly") or
        containsPhraseIgnoreCase(text, "all tests green");
}

fn summarizeToolCallAction(arena: std.mem.Allocator, tool_name: []const u8, input_json: ?[]const u8) ![]const u8 {
    if (input_json) |inp_raw| {
        const trimmed = std.mem.trim(u8, inp_raw, " \t\r\n");
        if (trimmed.len > 0 and !std.mem.eql(u8, trimmed, "{}")) {
            if (std.json.parseFromSliceLeaky(std.json.Value, arena, trimmed, .{})) |val| {
                if (val == .object) {
                    const primary_keys = [_][]const u8{
                        "command", "cmd", "script", "action", "query", "path", "file", "target", "args",
                    };
                    for (primary_keys) |k| {
                        if (val.object.get(k)) |v| {
                            if (v == .string and std.mem.trim(u8, v.string, " \t\r\n").len > 0) {
                                const arg = std.mem.trim(u8, v.string, " \t\r\n");
                                const clamped = if (arg.len > 140) arg[0..140] else arg;
                                return std.fmt.allocPrint(arena, "{s} ({s})", .{ tool_name, clamped });
                            }
                        }
                    }
                }
            } else |_| {}
            const clamped_inp = if (trimmed.len > 120) trimmed[0..120] else trimmed;
            return std.fmt.allocPrint(arena, "{s} {s}", .{ tool_name, clamped_inp });
        }
    }
    return arena.dupe(u8, tool_name);
}

fn isVerificationToolOrText(tool_name: ?[]const u8, text: []const u8) bool {
    if (tool_name) |tn| {
        if (containsPhraseIgnoreCase(tn, "test") or
            containsPhraseIgnoreCase(tn, "verify") or
            containsPhraseIgnoreCase(tn, "check") or
            containsPhraseIgnoreCase(tn, "health") or
            containsPhraseIgnoreCase(tn, "validate"))
        {
            return true;
        }
    }
    return containsPhraseIgnoreCase(text, "zig build test") or
        containsPhraseIgnoreCase(text, "pytest") or
        containsPhraseIgnoreCase(text, "npm test") or
        containsPhraseIgnoreCase(text, "just test") or
        containsPhraseIgnoreCase(text, "verify") or
        containsPhraseIgnoreCase(text, "passed") or
        containsPhraseIgnoreCase(text, "0 issues") or
        containsPhraseIgnoreCase(text, "unlocked");
}

/// Compiles verified multi-step / tool trajectories from chronological `turns`
/// into reusable `Playbook` nodes, folding earlier failed tool invocations and
/// falsified hypotheses in the scope into `avoidance_notes`.
pub fn compilePlaybooks(
    arena: std.mem.Allocator,
    turns: []const TurnEpisode,
    hypotheses: []const InducedHypothesis,
) ![]InducedPlaybook {
    var out = std.ArrayList(InducedPlaybook).empty;
    if (turns.len == 0) return out.toOwnedSlice(arena);

    const PriorFailure = struct {
        note: []const u8,
        tokens: []const []const u8,
        qid: []const u8,
        privacy: PrivacyClass,
    };
    var prior_failures = std.ArrayList(PriorFailure).empty;

    // Pre-collect falsified hypotheses and failed tool calls / error observations across the scope.
    for (hypotheses) |hyp| {
        if (hyp.state != .falsified or hyp.evidence_qids.len == 0) continue;
        const toks = try contentTokenSet(arena, hyp.text);
        const note = try std.fmt.allocPrint(arena, "Avoid dead-end hypothesis: {s}", .{hyp.text});
        try prior_failures.append(arena, .{
            .note = note,
            .tokens = toks,
            .qid = hyp.evidence_qids[0],
            .privacy = hyp.privacy_class,
        });
    }

    for (turns) |t| {
        for (t.items) |it| {
            if (it.kind == .tool_call and isFailedToolOrEpisodeStatus(it.status, it.error_text)) {
                const action_desc = try summarizeToolCallAction(arena, it.tool_name orelse "tool", it.input_json);
                const reason = if (it.error_text) |et|
                    (if (std.mem.trim(u8, et, " \t\r\n").len > 0) std.mem.trim(u8, et, " \t\r\n") else (it.status orelse "error"))
                else
                    (it.status orelse "error");
                const note = try std.fmt.allocPrint(arena, "Avoid {s}: triggered {s}", .{ action_desc, reason });
                const toks = try contentTokenSet(arena, it.text);
                try prior_failures.append(arena, .{
                    .note = note,
                    .tokens = toks,
                    .qid = it.qid,
                    .privacy = PrivacyClass.strictest(t.privacy_class, it.privacy_class),
                });
            } else if (it.kind == .observation) {
                const is_err_obs = if (it.obs_type) |ot|
                    (containsPhraseIgnoreCase(ot, "error") or containsPhraseIgnoreCase(ot, "fail"))
                else
                    false;
                if (is_err_obs) {
                    const clamped = if (it.text.len > 140) it.text[0..140] else it.text;
                    const note = try std.fmt.allocPrint(arena, "Avoid pitfall: {s}", .{clamped});
                    const toks = try contentTokenSet(arena, it.text);
                    try prior_failures.append(arena, .{
                        .note = note,
                        .tokens = toks,
                        .qid = it.qid,
                        .privacy = PrivacyClass.strictest(t.privacy_class, it.privacy_class),
                    });
                }
            }
        }
    }

    var claimed = try arena.alloc(bool, turns.len);
    @memset(claimed, false);

    for (turns, 0..) |first_turn, i| {
        if (claimed[i]) continue;
        const sess_key = first_turn.session_id orelse first_turn.session_qid;
        var group = std.ArrayList(usize).empty;
        try group.append(arena, i);
        claimed[i] = true;

        if (sess_key) |sk| {
            if (sk.len > 0) {
                for (turns[i + 1 ..], i + 1..) |later, j| {
                    if (claimed[j]) continue;
                    const lsk = later.session_id orelse later.session_qid orelse continue;
                    if (std.mem.eql(u8, sk, lsk)) {
                        try group.append(arena, j);
                        claimed[j] = true;
                    }
                }
            }
        }

        var goal_text: ?[]const u8 = null;
        var preconditions = std.ArrayList([]const u8).empty;
        var steps = std.ArrayList([]const u8).empty;
        var avoidance = std.ArrayList([]const u8).empty;
        var evidence = std.ArrayList([]const u8).empty;
        var verification: ?[]const u8 = null;
        var privacy: PrivacyClass = .normal;
        var created_at: ?[]const u8 = null;
        var saw_positive_tool = false;
        var saw_positive_resolution = false;
        var saw_explicit_steps = false;
        var last_step_succeeded = false;
        var combined_text = std.ArrayList(u8).empty;

        for (group.items) |t_idx| {
            const t = turns[t_idx];
            privacy = PrivacyClass.strictest(privacy, t.privacy_class);
            if (created_at == null) created_at = t.timestamp;

            for (t.items) |it| {
                const trimmed = std.mem.trim(u8, it.text, " \t\r\n");
                if (trimmed.len == 0) continue;
                if (combined_text.items.len > 0) try combined_text.append(arena, ' ');
                try combined_text.appendSlice(arena, trimmed);
                if (created_at == null) created_at = it.timestamp;

                switch (it.kind) {
                    .tool_call => {
                        const action_desc = try summarizeToolCallAction(arena, it.tool_name orelse "tool", it.input_json);
                        if (isFailedToolOrEpisodeStatus(it.status, it.error_text)) {
                            const reason = if (it.error_text) |et|
                                (if (std.mem.trim(u8, et, " \t\r\n").len > 0) std.mem.trim(u8, et, " \t\r\n") else (it.status orelse "error"))
                            else
                                (it.status orelse "error");
                            const note = try std.fmt.allocPrint(arena, "Avoid {s}: triggered {s}", .{ action_desc, reason });
                            try appendUniqueStr(arena, &avoidance, note);
                            try appendUniqueStr(arena, &evidence, it.qid);
                            privacy = PrivacyClass.strictest(privacy, it.privacy_class);
                            last_step_succeeded = false;
                        } else if (isPositiveToolOrEpisodeStatus(it.status, it.error_text)) {
                            const step_line = try std.fmt.allocPrint(arena, "Execute {s}", .{action_desc});
                            try appendUniqueStr(arena, &steps, step_line);
                            try appendUniqueStr(arena, &evidence, it.qid);
                            privacy = PrivacyClass.strictest(privacy, it.privacy_class);
                            saw_positive_tool = true;
                            last_step_succeeded = true;
                            if (isVerificationToolOrText(it.tool_name, it.text)) {
                                verification = try std.fmt.allocPrint(arena, "Verify {s} completes with status=ok", .{action_desc});
                            }
                        }
                    },
                    .observation => {
                        if (goal_text == null and !hasPositiveResolutionPhrase(trimmed)) {
                            goal_text = if (trimmed.len > 140) trimmed[0..140] else trimmed;
                            try appendUniqueStr(arena, &evidence, it.qid);
                            privacy = PrivacyClass.strictest(privacy, it.privacy_class);
                        }
                        if (hasPositiveResolutionPhrase(trimmed)) {
                            saw_positive_resolution = true;
                            if (verification == null) {
                                verification = if (trimmed.len > 160) trimmed[0..160] else trimmed;
                            }
                            try appendUniqueStr(arena, &evidence, it.qid);
                            privacy = PrivacyClass.strictest(privacy, it.privacy_class);
                        }
                    },
                    .message => {
                        if (goal_text == null and std.mem.eql(u8, it.role, "user")) {
                            const first_line_end = std.mem.indexOfAny(u8, trimmed, "\r\n") orelse trimmed.len;
                            const fl = std.mem.trim(u8, trimmed[0..first_line_end], " \t");
                            if (fl.len > 0) {
                                goal_text = if (fl.len > 140) fl[0..140] else fl;
                                try appendUniqueStr(arena, &evidence, it.qid);
                                privacy = PrivacyClass.strictest(privacy, it.privacy_class);
                            }
                        }
                        if (hasPositiveResolutionPhrase(trimmed)) {
                            saw_positive_resolution = true;
                            if (verification == null and saw_positive_tool) {
                                verification = if (trimmed.len > 160) trimmed[0..160] else trimmed;
                            }
                        }
                        // Support explicit procedural steps logged in messages ("Step 1:", "1) ", "Fixed by ... then ...")
                        if (containsPhraseIgnoreCase(trimmed, "step 1") or
                            containsPhraseIgnoreCase(trimmed, "playbook:") or
                            containsPhraseIgnoreCase(trimmed, "procedure:"))
                        {
                            var lines = std.mem.tokenizeAny(u8, trimmed, "\r\n;");
                            while (lines.next()) |raw_ln| {
                                const ln = std.mem.trim(u8, raw_ln, " \t-");
                                if (ln.len < 6) continue;
                                if (std.ascii.startsWithIgnoreCase(ln, "step ") or
                                    (ln.len > 3 and std.ascii.isDigit(ln[0]) and (ln[1] == '.' or ln[1] == ')')))
                                {
                                    try appendUniqueStr(arena, &steps, if (ln.len > 160) ln[0..160] else ln);
                                    saw_explicit_steps = true;
                                } else if (std.ascii.startsWithIgnoreCase(ln, "avoid ") or
                                    std.ascii.startsWithIgnoreCase(ln, "do not "))
                                {
                                    try appendUniqueStr(arena, &avoidance, if (ln.len > 160) ln[0..160] else ln);
                                } else if (std.ascii.startsWithIgnoreCase(ln, "precondition:") or
                                    std.ascii.startsWithIgnoreCase(ln, "requires:"))
                                {
                                    try appendUniqueStr(arena, &preconditions, if (ln.len > 160) ln[0..160] else ln);
                                }
                            }
                            if (saw_explicit_steps) {
                                try appendUniqueStr(arena, &evidence, it.qid);
                                privacy = PrivacyClass.strictest(privacy, it.privacy_class);
                            }
                        }
                    },
                }
            }
        }

        // Qualification gate:
        // Require >= 1 concrete step, >= 1 live evidence node, AND a verified positive
        // outcome (either a successful tool trajectory ending cleanly + resolution/multi-step
        // or recovery from failure, OR explicit procedural steps with positive verification).
        const qualifies = steps.items.len > 0 and
            evidence.items.len > 0 and
            ((saw_positive_tool and last_step_succeeded and (saw_positive_resolution or steps.items.len >= 2 or avoidance.items.len >= 1)) or
                (saw_explicit_steps and saw_positive_resolution));
        if (!qualifies) continue;

        // Enrich `avoidanceNotes` with matching prior failures from earlier sessions in the same scope!
        const traj_tokens = try contentTokenSet(arena, combined_text.items);
        for (prior_failures.items) |pf| {
            if (avoidance.items.len >= 6) break;
            if (sliceContains(avoidance.items, pf.note)) continue;
            const shared = countSharedStrings(traj_tokens, pf.tokens);
            if (shared >= 2 or (pf.tokens.len > 0 and pf.tokens.len <= 3 and shared >= 1)) {
                try appendUniqueStr(arena, &avoidance, pf.note);
                try appendUniqueStr(arena, &evidence, pf.qid);
                privacy = PrivacyClass.strictest(privacy, pf.privacy);
            }
        }

        const raw_trigger = goal_text orelse steps.items[0];
        const title = try std.fmt.allocPrint(arena, "Playbook: {s}", .{raw_trigger});
        const ver_check = verification orelse "Confirm final step completes with status=ok and zero errors.";

        // Extract lightweight preconditions from active flags/factors mentioned in the goal/trajectory.
        if (preconditions.items.len == 0) {
            for (traj_tokens[0..@min(traj_tokens.len, 4)]) |tok| {
                if (std.mem.indexOfScalar(u8, tok, '_') != null) {
                    try appendUniqueStr(arena, &preconditions, tok);
                }
            }
        }

        // Canonical key for deterministic upsert across sleep passes.
        var key_buf = std.ArrayList(u8).empty;
        const trig_tokens = try contentTokenSet(arena, raw_trigger);
        if (trig_tokens.len > 0) {
            for (trig_tokens[0..@min(trig_tokens.len, 6)], 0..) |tk, k_idx| {
                if (k_idx > 0) try key_buf.append(arena, '_');
                try key_buf.appendSlice(arena, tk);
            }
        } else {
            try key_buf.appendSlice(arena, raw_trigger);
        }

        var text_buf = std.ArrayList(u8).empty;
        try text_buf.print(arena, "{s}. Trigger: {s}. Steps: ", .{ title, raw_trigger });
        for (steps.items, 0..) |st, s_idx| {
            if (s_idx > 0) try text_buf.appendSlice(arena, "; ");
            try text_buf.print(arena, "({d}) {s}", .{ s_idx + 1, st });
        }
        if (avoidance.items.len > 0) {
            try text_buf.appendSlice(arena, ". Avoidance notes: ");
            for (avoidance.items, 0..) |av, a_idx| {
                if (a_idx > 0) try text_buf.appendSlice(arena, "; ");
                try text_buf.appendSlice(arena, av);
            }
        }
        try text_buf.print(arena, ". Verification: {s}", .{ver_check});

        var search_buf = std.ArrayList(u8).empty;
        try search_buf.appendSlice(arena, "playbook procedure ");
        try search_buf.appendSlice(arena, text_buf.items);
        for (preconditions.items) |pc| {
            try search_buf.append(arena, ' ');
            try search_buf.appendSlice(arena, pc);
        }

        try out.append(arena, .{
            .playbook_key = try key_buf.toOwnedSlice(arena),
            .title = title,
            .text = try text_buf.toOwnedSlice(arena),
            .search_text = try search_buf.toOwnedSlice(arena),
            .trigger_pattern = raw_trigger,
            .preconditions = try preconditions.toOwnedSlice(arena),
            .steps = try steps.toOwnedSlice(arena),
            .avoidance_notes = try avoidance.toOwnedSlice(arena),
            .verification_check = ver_check,
            .evidence_qids = try evidence.toOwnedSlice(arena),
            .created_at = created_at,
            .privacy_class = privacy,
        });
    }

    return out.toOwnedSlice(arena);
}

fn hasNegativeDirectivePolarity(text: []const u8) bool {
    return containsPhraseIgnoreCase(text, "never ") or
        containsPhraseIgnoreCase(text, "do not ") or
        containsPhraseIgnoreCase(text, "don't ") or
        containsPhraseIgnoreCase(text, "must not ") or
        containsPhraseIgnoreCase(text, "forbid") or
        containsPhraseIgnoreCase(text, "prohibit") or
        containsPhraseIgnoreCase(text, "disable ") or
        containsPhraseIgnoreCase(text, "avoid ");
}

fn hasAffirmativeDirectivePolarity(text: []const u8) bool {
    if (hasNegativeDirectivePolarity(text)) return false;
    return containsPhraseIgnoreCase(text, "always ") or
        containsPhraseIgnoreCase(text, "must ") or
        containsPhraseIgnoreCase(text, "enable ") or
        containsPhraseIgnoreCase(text, "require ") or
        containsPhraseIgnoreCase(text, "use ");
}

fn hasExplicitSupersessionCue(text: []const u8) bool {
    return containsPhraseIgnoreCase(text, "migrated") or
        containsPhraseIgnoreCase(text, "switched from") or
        containsPhraseIgnoreCase(text, "replaced ") or
        containsPhraseIgnoreCase(text, "updated from") or
        containsPhraseIgnoreCase(text, "no longer") or
        containsPhraseIgnoreCase(text, "instead of");
}

fn formatFactorJoin(arena: std.mem.Allocator, factors: []const []const u8) ![]const u8 {
    var buf = std.ArrayList(u8).empty;
    for (factors, 0..) |f, idx| {
        if (idx > 0) try buf.appendSlice(arena, " + ");
        try buf.appendSlice(arena, f);
    }
    return buf.toOwnedSlice(arena);
}

/// Discovers unresolved contradictions across active claims and empirical outcomes
/// in one scope, and marks previously open contradictions as `resolved` once a
/// `SUPERSEDES` rule/claim, `ANOMALY_OF` boundary exception, or `Update` explains them.
pub fn discoverContradictions(
    arena: std.mem.Allocator,
    turns: []const TurnEpisode,
    claims: []const ScopedClaimInput,
    existing: []const ExistingContradictionInput,
) ![]InducedContradiction {
    var results = std.ArrayList(InducedContradiction).empty;
    var seen_keys = std.StringHashMap(usize).init(arena);

    // Map claim QID -> ScopedClaimInput for quick lookup during resolution.
    var claim_by_qid = std.StringHashMap(ScopedClaimInput).init(arena);
    for (claims) |cl| {
        try claim_by_qid.put(cl.qid, cl);
    }

    // Helper to check if an active CausalRule already resolves a factor-set conflict
    // via ANOMALY_OF (`boundary_exception_evidence_qids` / conditions) or SUPERSEDES.
    const findResolvingCausalRule = struct {
        fn call(
            all_claims: []const ScopedClaimInput,
            factors: []const []const u8,
            ev_a: []const []const u8,
            ev_b: []const []const u8,
        ) ?[]const u8 {
            for (all_claims) |cl| {
                if (!std.mem.eql(u8, cl.label, "CausalRule")) continue;
                if (!std.mem.eql(u8, cl.state, "current")) continue;
                if (cl.antecedent_factors.len > 0) {
                    var covers_all = true;
                    for (cl.antecedent_factors) |af| {
                        if (!sliceContains(factors, af)) {
                            covers_all = false;
                            break;
                        }
                    }
                    if (covers_all) {
                        if (cl.supersedes_qids.len > 0) return cl.qid;
                        if (countSharedStrings(cl.boundary_exception_evidence_qids, ev_a) > 0 or
                            countSharedStrings(cl.boundary_exception_evidence_qids, ev_b) > 0)
                        {
                            return cl.qid;
                        }
                    }
                }
                if (cl.supersedes_qids.len > 0 and
                    (countSharedStrings(cl.evidence_qids, ev_a) > 0 or countSharedStrings(cl.evidence_qids, ev_b) > 0))
                {
                    return cl.qid;
                }
            }
            return null;
        }
    }.call;

    // 1. Evaluate existing contradictions first for resolution!
    for (existing) |ex| {
        if (ex.evidence_qids.len == 0) continue;
        const tkey = ex.tension_key orelse ex.qid;
        var resolved_by: ?[]const u8 = if (std.mem.eql(u8, ex.resolution_state, "resolved")) ex.resolution_qid else null;

        if (resolved_by == null) {
            if (ex.claim_a_qid) |ca| {
                if (claim_by_qid.get(ca)) |cla| {
                    if (cla.superseded_by_qid) |sup| resolved_by = sup;
                }
            }
        }
        if (resolved_by == null) {
            if (ex.claim_b_qid) |cb| {
                if (claim_by_qid.get(cb)) |clb| {
                    if (clb.superseded_by_qid) |sup| resolved_by = sup;
                }
            }
        }
        if (resolved_by == null) {
            // Check if any current CausalRule now explains the conflicting evidence via SUPERSEDES or ANOMALY_OF.
            for (claims) |cl| {
                if (!std.mem.eql(u8, cl.label, "CausalRule") or !std.mem.eql(u8, cl.state, "current")) continue;
                if (countSharedStrings(cl.boundary_exception_evidence_qids, ex.evidence_qids) > 0) {
                    resolved_by = cl.qid;
                    break;
                }
                if (cl.supersedes_qids.len > 0 and countSharedStrings(cl.evidence_qids, ex.evidence_qids) > 0) {
                    resolved_by = cl.qid;
                    break;
                }
            }
        }

        if (resolved_by != null) {
            const text = try std.fmt.allocPrint(
                arena,
                "Resolved contradiction ({s}): {s}",
                .{ resolved_by.?, ex.tension_summary },
            );
            const idx = results.items.len;
            try results.append(arena, .{
                .tension_key = tkey,
                .resolved = true,
                .resolution_qid = resolved_by,
                .claim_a_qid = ex.claim_a_qid,
                .claim_b_qid = ex.claim_b_qid,
                .tension_summary = ex.tension_summary,
                .disambiguation_question = ex.disambiguation_question,
                .text = text,
                .search_text = ex.tension_summary,
                .evidence_qids = ex.evidence_qids,
                .created_at = ex.created_at,
                .privacy_class = ex.privacy_class,
            });
            try seen_keys.put(tkey, idx);
        }
    }

    // 2. Active claim-vs-claim contradictions (same slotKey or subject+attribute or opposing directive polarity without SUPERSEDES).
    for (claims, 0..) |ca, i| {
        if (!std.mem.eql(u8, ca.state, "current") or ca.superseded_by_qid != null) continue;
        if (ca.evidence_qids.len == 0) continue;

        for (claims[i + 1 ..]) |cb| {
            if (!std.mem.eql(u8, cb.state, "current") or cb.superseded_by_qid != null) continue;
            if (cb.evidence_qids.len == 0) continue;
            if (sliceContains(ca.supersedes_qids, cb.qid) or sliceContains(cb.supersedes_qids, ca.qid)) continue;

            var conflict_topic: ?[]const u8 = null;
            var val_a: []const u8 = ca.value orelse ca.outcome orelse ca.text;
            var val_b: []const u8 = cb.value orelse cb.outcome orelse cb.text;

            if (ca.slot_key != null and cb.slot_key != null and
                ca.slot_key.?.len > 0 and std.mem.eql(u8, ca.slot_key.?, cb.slot_key.?))
            {
                if (!std.ascii.eqlIgnoreCase(val_a, val_b)) {
                    conflict_topic = ca.slot_key.?;
                }
            } else if (ca.subject != null and cb.subject != null and ca.attribute != null and cb.attribute != null and
                std.ascii.eqlIgnoreCase(ca.subject.?, cb.subject.?) and
                std.ascii.eqlIgnoreCase(ca.attribute.?, cb.attribute.?))
            {
                if (!std.ascii.eqlIgnoreCase(val_a, val_b)) {
                    conflict_topic = try std.fmt.allocPrint(arena, "{s}.{s}", .{ ca.subject.?, ca.attribute.? });
                }
            } else if (ca.antecedent_factors.len > 0 and sameStringSet(ca.antecedent_factors, cb.antecedent_factors)) {
                const oa = ca.outcome orelse "";
                const ob = cb.outcome orelse "";
                if (oa.len > 0 and ob.len > 0 and !std.ascii.eqlIgnoreCase(oa, ob)) {
                    conflict_topic = try formatFactorJoin(arena, ca.antecedent_factors);
                    val_a = oa;
                    val_b = ob;
                }
            } else {
                // Check opposing affirmative vs negative directive polarity on shared domain anchors (>= 2 shared content stems).
                const a_neg = hasNegativeDirectivePolarity(ca.text);
                const b_neg = hasNegativeDirectivePolarity(cb.text);
                const a_aff = hasAffirmativeDirectivePolarity(ca.text);
                const b_aff = hasAffirmativeDirectivePolarity(cb.text);
                if ((a_neg and b_aff) or (a_aff and b_neg)) {
                    const toks_a = try contentTokenSet(arena, ca.text);
                    const toks_b = try contentTokenSet(arena, cb.text);
                    var shared = std.ArrayList([]const u8).empty;
                    for (toks_a) |ta| {
                        if (sliceContains(toks_b, ta)) try shared.append(arena, ta);
                    }
                    if (shared.items.len >= 2) {
                        conflict_topic = try formatFactorJoin(arena, shared.items[0..@min(shared.items.len, 3)]);
                    }
                }
            }

            const topic = conflict_topic orelse continue;
            const first_q = if (std.mem.order(u8, ca.qid, cb.qid) == .lt) ca.qid else cb.qid;
            const second_q = if (std.mem.order(u8, ca.qid, cb.qid) == .lt) cb.qid else ca.qid;
            const tkey = try std.fmt.allocPrint(arena, "claims:{s}:{s}:{s}", .{ topic, first_q, second_q });
            if (seen_keys.contains(tkey)) continue;

            var ev = std.ArrayList([]const u8).empty;
            for (ca.evidence_qids) |q| try appendUniqueStr(arena, &ev, q);
            for (cb.evidence_qids) |q| try appendUniqueStr(arena, &ev, q);

            const summary = try std.fmt.allocPrint(
                arena,
                "Unresolved contradiction on '{s}': [{s}] asserts '{s}', whereas [{s}] asserts '{s}'.",
                .{ topic, ca.qid, if (val_a.len > 120) val_a[0..120] else val_a, cb.qid, if (val_b.len > 120) val_b[0..120] else val_b },
            );
            const question = try std.fmt.allocPrint(
                arena,
                "Which belief holds for '{s}' ('{s}' vs '{s}'), or under what boundary condition does each apply?",
                .{ topic, if (val_a.len > 60) val_a[0..60] else val_a, if (val_b.len > 60) val_b[0..60] else val_b },
            );
            const full_txt = try std.fmt.allocPrint(arena, "{s} Disambiguation needed: {s}", .{ summary, question });
            const search_txt = try std.fmt.allocPrint(arena, "contradiction epistemic tension {s} {s} {s}", .{ topic, val_a, val_b });

            const idx = results.items.len;
            try results.append(arena, .{
                .tension_key = tkey,
                .resolved = false,
                .resolution_qid = null,
                .claim_a_qid = ca.qid,
                .claim_b_qid = cb.qid,
                .tension_summary = summary,
                .disambiguation_question = question,
                .text = full_txt,
                .search_text = search_txt,
                .evidence_qids = try ev.toOwnedSlice(arena),
                .created_at = cb.timestamp orelse ca.timestamp,
                .privacy_class = PrivacyClass.strictest(ca.privacy_class, cb.privacy_class),
            });
            try seen_keys.put(tkey, idx);
        }
    }

    // 3. Empirical outcome contradictions & belief-violation observations across TurnEpisodes!
    const episodes = try extractOutcomeEpisodes(arena, turns);
    for (episodes, 0..) |epa, i| {
        for (episodes[i + 1 ..]) |epb| {
            if (std.ascii.eqlIgnoreCase(epa.outcome, epb.outcome)) continue;
            if (epa.has_migration_cue or epb.has_migration_cue) continue;
            if (!sameStringSet(epa.factors, epb.factors)) continue;
            // Ignore synthetic `tool_*`-only single-factor pairs (routine tool calls succeeding vs failing on different commands).
            if (epa.factors.len == 1 and std.mem.startsWith(u8, epa.factors[0], "tool_")) continue;

            const factor_label = try formatFactorJoin(arena, epa.factors);
            const tkey = try std.fmt.allocPrint(arena, "factors:{s}", .{factor_label});
            if (seen_keys.contains(tkey)) continue;

            if (findResolvingCausalRule(claims, epa.factors, epa.evidence_qids, epb.evidence_qids)) |resolving_rule_qid| {
                // Only emit resolved if an existing unresolved contradiction matched this key
                for (existing) |ex| {
                    if (ex.tension_key != null and std.mem.eql(u8, ex.tension_key.?, tkey) and
                        !std.mem.eql(u8, ex.resolution_state, "resolved"))
                    {
                        var ev = std.ArrayList([]const u8).empty;
                        for (ex.evidence_qids) |q| try appendUniqueStr(arena, &ev, q);
                        const idx = results.items.len;
                        try results.append(arena, .{
                            .tension_key = tkey,
                            .resolved = true,
                            .resolution_qid = resolving_rule_qid,
                            .claim_a_qid = ex.claim_a_qid,
                            .claim_b_qid = ex.claim_b_qid,
                            .tension_summary = ex.tension_summary,
                            .disambiguation_question = ex.disambiguation_question,
                            .text = try std.fmt.allocPrint(arena, "Resolved contradiction ({s}): {s}", .{ resolving_rule_qid, ex.tension_summary }),
                            .search_text = ex.tension_summary,
                            .evidence_qids = try ev.toOwnedSlice(arena),
                            .created_at = ex.created_at,
                            .privacy_class = ex.privacy_class,
                        });
                        try seen_keys.put(tkey, idx);
                        break;
                    }
                }
                continue;
            }

            var ev = std.ArrayList([]const u8).empty;
            for (epa.evidence_qids) |q| try appendUniqueStr(arena, &ev, q);
            for (epb.evidence_qids) |q| try appendUniqueStr(arena, &ev, q);
            if (ev.items.len == 0) continue;

            const ca_qid = epa.evidence_qids[0];
            const cb_qid = epb.evidence_qids[0];
            const summary = try std.fmt.allocPrint(
                arena,
                "Opposing outcomes under '{s}': episode [{s}] produced '{s}', whereas episode [{s}] produced '{s}' without a disambiguating boundary condition or regime shift.",
                .{ factor_label, ca_qid, epa.outcome, cb_qid, epb.outcome },
            );
            const question = try std.fmt.allocPrint(
                arena,
                "What unlogged factor or state distinguishes '{s}' from '{s}' when running '{s}'?",
                .{ epa.outcome, epb.outcome, factor_label },
            );
            const full_txt = try std.fmt.allocPrint(arena, "{s} Disambiguation question: {s}", .{ summary, question });
            const search_txt = try std.fmt.allocPrint(arena, "contradiction conflict {s} {s} {s}", .{ factor_label, epa.outcome, epb.outcome });

            const idx = results.items.len;
            try results.append(arena, .{
                .tension_key = tkey,
                .resolved = false,
                .resolution_qid = null,
                .claim_a_qid = ca_qid,
                .claim_b_qid = cb_qid,
                .tension_summary = summary,
                .disambiguation_question = question,
                .text = full_txt,
                .search_text = search_txt,
                .evidence_qids = try ev.toOwnedSlice(arena),
                .created_at = epb.timestamp orelse epa.timestamp,
                .privacy_class = PrivacyClass.strictest(epa.privacy_class, epb.privacy_class),
            });
            try seen_keys.put(tkey, idx);
        }
    }

    // 4. Raw directive polarity tensions across distinct turns (e.g. "Always enable X on Y" vs "Never enable X on Y / X caused panic on Y").
    const RawDirective = struct {
        qid: []const u8,
        negative: bool,
        text: []const u8,
        tokens: []const []const u8,
        timestamp: ?[]const u8,
        privacy: PrivacyClass,
    };
    var directives = std.ArrayList(RawDirective).empty;
    for (turns) |t| {
        for (t.items) |it| {
            if (it.kind == .tool_call) continue;
            if (hasExplicitSupersessionCue(it.text)) continue;
            const is_neg = hasNegativeDirectivePolarity(it.text);
            const is_aff = hasAffirmativeDirectivePolarity(it.text);
            if (!is_neg and !is_aff) continue;
            const toks = try contentTokenSet(arena, it.text);
            if (toks.len < 2) continue;
            try directives.append(arena, .{
                .qid = it.qid,
                .negative = is_neg,
                .text = it.text,
                .tokens = toks,
                .timestamp = it.timestamp orelse t.timestamp,
                .privacy = PrivacyClass.strictest(t.privacy_class, it.privacy_class),
            });
        }
    }
    for (directives.items, 0..) |da, i| {
        for (directives.items[i + 1 ..]) |db| {
            if (da.negative == db.negative) continue;
            if (std.mem.eql(u8, da.qid, db.qid)) continue;
            var shared = std.ArrayList([]const u8).empty;
            for (da.tokens) |ta| {
                if (sliceContains(db.tokens, ta)) try shared.append(arena, ta);
            }
            if (shared.items.len < 2) continue;
            const sim = jaccardSortedSets(da.tokens, db.tokens);
            if (sim < 0.25 and shared.items.len < 3) continue;

            const topic = try formatFactorJoin(arena, shared.items[0..@min(shared.items.len, 3)]);
            const tkey = try std.fmt.allocPrint(arena, "directive:{s}", .{topic});
            if (seen_keys.contains(tkey)) continue;

            // Check if a current Fact/Procedure/CausalRule with SUPERSEDES already resolved one side.
            var superseded = false;
            for (claims) |cl| {
                if (std.mem.eql(u8, cl.state, "current") and cl.supersedes_qids.len > 0) {
                    if (sliceContains(cl.evidence_qids, da.qid) or sliceContains(cl.evidence_qids, db.qid)) {
                        superseded = true;
                        break;
                    }
                }
            }
            if (superseded) continue;

            var ev = std.ArrayList([]const u8).empty;
            try appendUniqueStr(arena, &ev, da.qid);
            try appendUniqueStr(arena, &ev, db.qid);

            const ca_txt = if (da.text.len > 110) da.text[0..110] else da.text;
            const cb_txt = if (db.text.len > 110) db.text[0..110] else db.text;
            const summary = try std.fmt.allocPrint(
                arena,
                "Conflicting operational guidance on '{s}': [{s}] states \"{s}\", whereas [{s}] states \"{s}\".",
                .{ topic, da.qid, ca_txt, db.qid, cb_txt },
            );
            const question = try std.fmt.allocPrint(
                arena,
                "Should '{s}' be enabled or avoided, or does a specific environment/version condition govern this rule?",
                .{topic},
            );
            const full_txt = try std.fmt.allocPrint(arena, "{s} Disambiguation question: {s}", .{ summary, question });
            const search_txt = try std.fmt.allocPrint(arena, "contradiction directive conflict {s} {s} {s}", .{ topic, ca_txt, cb_txt });

            const idx = results.items.len;
            try results.append(arena, .{
                .tension_key = tkey,
                .resolved = false,
                .resolution_qid = null,
                .claim_a_qid = da.qid,
                .claim_b_qid = db.qid,
                .tension_summary = summary,
                .disambiguation_question = question,
                .text = full_txt,
                .search_text = search_txt,
                .evidence_qids = try ev.toOwnedSlice(arena),
                .created_at = db.timestamp orelse da.timestamp,
                .privacy_class = PrivacyClass.strictest(da.privacy, db.privacy),
            });
            try seen_keys.put(tkey, idx);
        }
    }

    return results.toOwnedSlice(arena);
}

test "compilePlaybooks synthesizes multi-step recovery playbook with avoidance notes from prior failed tools" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const turns = [_]TurnEpisode{
        .{
            .turn_qid = "t1",
            .session_id = "s_mig",
            .timestamp = "2026-03-01T10:00:00Z",
            .items = &.{
                .{ .qid = "m1", .kind = .message, .role = "user", .text = "Unlock stuck WAL checkpoint migration on shard-4" },
                .{ .qid = "tc1", .kind = .tool_call, .tool_name = "db_admin", .input_json = "{\"command\":\"force_truncate_wal --hot\"}", .status = "error", .error_text = "LATTICE_ERROR_LOCK_TIMEOUT active reader", .text = "db_admin force_truncate_wal LATTICE_ERROR_LOCK_TIMEOUT" },
                .{ .qid = "tc2", .kind = .tool_call, .tool_name = "db_admin", .input_json = "{\"command\":\"quiesce_readers --shard 4\"}", .status = "ok", .text = "db_admin quiesce_readers shard 4 ok" },
                .{ .qid = "tc3", .kind = .tool_call, .tool_name = "db_admin", .input_json = "{\"command\":\"checkpoint_passive_then_truncate\"}", .status = "ok", .text = "db_admin checkpoint_passive_then_truncate ok" },
                .{ .qid = "obs1", .kind = .observation, .text = "Shard-4 WAL migration unlocked and passed verification with 0 issues." },
            },
        },
    };

    const playbooks = try compilePlaybooks(arena, &turns, &.{});
    try std.testing.expectEqual(@as(usize, 1), playbooks.len);
    const pb = playbooks[0];
    try std.testing.expect(pb.steps.len >= 2);
    try std.testing.expect(pb.avoidance_notes.len >= 1);
    try std.testing.expect(std.mem.indexOf(u8, pb.avoidance_notes[0], "Avoid db_admin") != null);
    try std.testing.expect(sliceContains(pb.evidence_qids, "tc1"));
    try std.testing.expect(sliceContains(pb.evidence_qids, "tc2"));
    try std.testing.expect(sliceContains(pb.evidence_qids, "obs1"));
}

test "discoverContradictions detects opposing outcomes and resolves when ANOMALY_OF rule explains conflict" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const turns = [_]TurnEpisode{
        .{ .turn_qid = "t1", .timestamp = "2026-03-01T10:00:00Z", .items = &.{.{ .qid = "m1", .kind = .message, .text = "With zero_copy_dma enabled, storage soak passed ok." }} },
        .{ .turn_qid = "t2", .timestamp = "2026-03-02T10:00:00Z", .items = &.{.{ .qid = "m2", .kind = .message, .text = "With zero_copy_dma enabled, storage soak crashed with fault." }} },
    };

    const opened = try discoverContradictions(arena, &turns, &.{}, &.{});
    try std.testing.expectEqual(@as(usize, 1), opened.len);
    try std.testing.expect(!opened[0].resolved);
    try std.testing.expect(sliceContains(opened[0].evidence_qids, "m1"));
    try std.testing.expect(sliceContains(opened[0].evidence_qids, "m2"));

    // Now supply a CausalRule explaining `m2` via `boundary_exception_evidence_qids` (ANOMALY_OF):
    const existing = [_]ExistingContradictionInput{.{
        .qid = "q_cntr_test",
        .tension_key = opened[0].tension_key,
        .resolution_state = "unresolved",
        .claim_a_qid = opened[0].claim_a_qid,
        .claim_b_qid = opened[0].claim_b_qid,
        .evidence_qids = opened[0].evidence_qids,
        .tension_summary = opened[0].tension_summary,
        .disambiguation_question = opened[0].disambiguation_question,
    }};
    const rules = [_]ScopedClaimInput{.{
        .qid = "q_rule_resolved",
        .label = "CausalRule",
        .state = "current",
        .text = "Under zero_copy_dma, outcome is ok; ANOMALY_OF kernel_iommu_strict -> fault",
        .antecedent_factors = &.{"zero_copy_dma"},
        .outcome = "ok",
        .boundary_exception_conditions = &.{"kernel_iommu_strict"},
        .boundary_exception_evidence_qids = &.{"m2"},
        .evidence_qids = &.{ "m1", "m2" },
    }};

    const after_rule = try discoverContradictions(arena, &turns, &rules, &existing);
    try std.testing.expectEqual(@as(usize, 1), after_rule.len);
    try std.testing.expect(after_rule[0].resolved);
    try std.testing.expectEqualStrings("q_rule_resolved", after_rule[0].resolution_qid.?);
}
