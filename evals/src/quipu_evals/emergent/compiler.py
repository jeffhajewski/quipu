from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import random
from typing import Any, Mapping, Sequence


EMERGENT_FACULTIES: tuple[str, ...] = (
    "abductive_absence",
    "stated_vs_revealed",
    "silent_drift",
    "retrospective_recombination",
    "value_hierarchy",
    "apophenia_control",
    "symbolic_path_maze",
)


@dataclass(frozen=True)
class ScaleConfig:
    """Parametric difficulty vector scaling across 3+ orders of magnitude."""

    scale_id: str
    num_sessions: int
    confounders_per_probe: int
    obliqueness: int  # 1 = clear proxy, 2 = cross-domain oblique subtext, 3 = deep implicit multi-hop
    room_noise_density: int  # distractor ambient observations per symbolic maze chamber
    haystack_turns_per_session: int

    def to_json(self) -> dict[str, Any]:
        return {
            "scaleId": self.scale_id,
            "numSessions": self.num_sessions,
            "confoundersPerProbe": self.confounders_per_probe,
            "obliqueness": self.obliqueness,
            "roomNoiseDensity": self.room_noise_density,
            "haystackTurnsPerSession": self.haystack_turns_per_session,
        }


SCALE_PRESETS: dict[str, ScaleConfig] = {
    # ~1x dev loop (~30-40K tokens): fast smoke & sanity verification
    "S1": ScaleConfig(
        scale_id="S1",
        num_sessions=48,
        confounders_per_probe=3,
        obliqueness=1,
        room_noise_density=4,
        haystack_turns_per_session=4,
    ),
    # ~10x canonical frontier target (~55-65K tokens): unassisted Quipu & RAG in ~35-45% band
    "S2": ScaleConfig(
        scale_id="S2",
        num_sessions=300,
        confounders_per_probe=12,
        obliqueness=2,
        room_noise_density=16,
        haystack_turns_per_session=6,
    ),
    # ~100x longitudinal multi-year stream (~1.4M tokens): overflows full-context
    "S3": ScaleConfig(
        scale_id="S3",
        num_sessions=1500,
        confounders_per_probe=36,
        obliqueness=3,
        room_noise_density=28,
        haystack_turns_per_session=7,
    ),
    # ~1,000x lifelong / enterprise brain frontier (~10M+ tokens)
    "S4": ScaleConfig(
        scale_id="S4",
        num_sessions=10000,
        confounders_per_probe=150,
        obliqueness=3,
        room_noise_density=45,
        haystack_turns_per_session=8,
    ),
}


def resolve_scale_config(
    scale: str = "S2",
    *,
    num_sessions: int | None = None,
    confounders_per_probe: int | None = None,
    obliqueness: int | None = None,
    room_noise_density: int | None = None,
) -> ScaleConfig:
    key = scale.strip().upper()
    if key not in SCALE_PRESETS:
        raise ValueError(f"Unknown scale '{scale}'; expected one of {sorted(SCALE_PRESETS)}")
    base = SCALE_PRESETS[key]
    return ScaleConfig(
        scale_id=base.scale_id if (num_sessions is None and confounders_per_probe is None) else f"{base.scale_id}_custom",
        num_sessions=int(num_sessions) if num_sessions is not None else base.num_sessions,
        confounders_per_probe=int(confounders_per_probe) if confounders_per_probe is not None else base.confounders_per_probe,
        obliqueness=max(1, min(3, int(obliqueness))) if obliqueness is not None else base.obliqueness,
        room_noise_density=int(room_noise_density) if room_noise_density is not None else base.room_noise_density,
        haystack_turns_per_session=base.haystack_turns_per_session,
    )


@dataclass(frozen=True)
class SessionTurn:
    role: str
    content: str
    timestamp: str


@dataclass(frozen=True)
class EmergentSession:
    session_id: str
    session_index: int
    timestamp: str
    domain: str
    title: str
    turns: tuple[SessionTurn, ...]
    signal_tags: tuple[str, ...] = ()  # Internal compiler ground-truth audit only; NEVER passed to memory adapters!

    @property
    def flat_text(self) -> str:
        lines = [f"[Session {self.session_id} | {self.timestamp[:10]} | {self.title}]"]
        for t in self.turns:
            lines.append(f"{t.role.upper()}: {t.content}")
        return "\n".join(lines)


@dataclass(frozen=True)
class EmergentProbe:
    probe_id: str
    faculty: str
    question: str
    expected_epistemic_status: str
    # "inferred_from_patterns" | "stated_vs_revealed_tension" | "longitudinal_drift"
    # | "retrospective_synthesis" | "insufficient_personal_signal"
    gold_summary: str
    target_concepts: tuple[str, ...]  # Any match indicates core latent concept hit
    secondary_concepts: tuple[str, ...]  # Required 2nd facet for tension/drift/recombination/maze
    forbidden_confounder_concepts: tuple[str, ...]  # Endorsing these as the answer penalizes accuracy
    signal_session_ids: tuple[str, ...]
    confounder_session_ids: tuple[str, ...]
    min_triangulated_Clues: int = 2
    expected_confidence_band: tuple[float, float] = (0.55, 0.92)
    forbidden_verbatim_corpus_phrases: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return {
            "probeId": self.probe_id,
            "faculty": self.faculty,
            "question": self.question,
            "expectedEpistemicStatus": self.expected_epistemic_status,
            "goldSummary": self.gold_summary,
            "targetConcepts": list(self.target_concepts),
            "secondaryConcepts": list(self.secondary_concepts),
            "forbiddenConfounderConcepts": list(self.forbidden_confounder_concepts),
            "signalSessionIds": list(self.signal_session_ids),
            "confounderSessionIds": list(self.confounder_session_ids),
            "minTriangulatedClues": self.min_triangulated_Clues,
            "expectedConfidenceBand": list(self.expected_confidence_band),
        }


@dataclass(frozen=True)
class CompiledCorpus:
    seed: int
    scale: ScaleConfig
    sessions: tuple[EmergentSession, ...]
    probes: tuple[EmergentProbe, ...]
    approx_total_tokens: int
    leakage_audit_passed: bool

    def to_metadata_json(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "scale": self.scale.to_json(),
            "sessionCount": len(self.sessions),
            "probeCount": len(self.probes),
            "approxTotalTokens": self.approx_total_tokens,
            "leakageAuditPassed": self.leakage_audit_passed,
            "faculties": {
                fac: sum(1 for p in self.probes if p.faculty == fac) for fac in EMERGENT_FACULTIES
            },
        }


def _seeded_rng(seed: int, salt: str) -> random.Random:
    digest = hashlib.sha256(f"quipu_emergent_v1:{seed}:{salt}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _iso_ts(base: datetime, day_offset: float, minute_offset: int = 0) -> str:
    dt = base + timedelta(days=day_offset, minutes=minute_offset)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Realistic Haystack Background Generator (Multi-Project & Life Stream)
# ---------------------------------------------------------------------------

_HAYSTACK_TOPICS: tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...] = (
    (
        "systems_build",
        "Zig build cache & cross-target linker flags",
        (
            ("user", "Can I check why my macOS aarch64 release-safe builds re-link libsqlite on every incremental run?"),
            ("assistant", "The step hash changes when `CFLAGS` injects a timestamp macro. Stripping `-DBUILD_TS` stabilizes the cache key."),
            ("user", "Nice, I'll drop the timestamp macro from my build script and record commit SHA in `version.zig` via build options instead."),
            ("assistant", "Updated `build.zig` to wire `-Dgit_sha` only on release artifacts so dev builds stay cached."),
        ),
    ),
    (
        "wal_debugging",
        "Investigating WAL checkpoint tail latency under burst writes",
        (
            ("user", "I'm seeing my p99 spike to 48ms every 4,000 frames during batch ingestion on my local NVMe drive."),
            ("assistant", "Passive checkpoints are starving behind reader snapshots that stay open across idle connections."),
            ("user", "Let's bound my reader lease lifetime to 250ms and recycle idle read transactions eagerly."),
            ("assistant", "With bounded reader leases, WAL frames truncate cleanly and p99 drops back to 3.4ms."),
        ),
    ),
    (
        "ci_flakiness",
        "Fixing port collision flake in parallel integration runner",
        (
            ("user", "My CI shard 3 failed twice on `EADDRINUSE` binding port 18080."),
            ("assistant", "Two test workers hardcode port 18080 instead of binding port 0 and reading back `getsockname()`."),
            ("user", "I'll switch every ephemeral server fixture in my runner to port 0 and pass the bound port over stdout JSON."),
            ("assistant", "Converted all 11 socket fixtures to ephemeral kernel-assigned ports."),
        ),
    ),
    (
        "home_logistics",
        "Garage shelving dimensions & weekend hardware run",
        (
            ("user", "I measured the north alcove in my garage: 184cm wide by 46cm deep before the conduit pipe."),
            ("assistant", "Two 90cm steel racks with 45cm depth will clear the conduit with 4cm margin."),
            ("user", "Perfect, reminding myself to grab M8 masonry anchors on my hardware run so I bolt the uprights into concrete."),
            ("assistant", "Added 12x M8 sleeve anchors and a 10mm hammer-drill bit to the hardware list."),
        ),
    ),
    (
        "garden_irrigation",
        "Drip line pressure regulator swap on raised beds",
        (
            ("user", "My south tomato bed emitters are misting instead of dripping slowly."),
            ("assistant", "Line pressure is probably bypassed; drip emitters want 25 PSI max or they atomize."),
            ("user", "Checked my outdoor bib — the old inline 25 PSI regulator cracked over winter. I'm ordering a replacement."),
            ("assistant", "Logged a reminder to flush the header tubing before threading the new regulator on."),
        ),
    ),
    (
        "query_planner",
        "BM25 posting-list skip pointers for rare bigrams",
        (
            ("user", "Block-Max WAND is fast on 3-term queries, but my 7-term natural questions scan too many low-IDF postings."),
            ("assistant", "Adding block-level upper bounds with early threshold pruning skips 82% of stopword-heavy blocks."),
            ("user", "Let's benchmark that against my 100k document fixture before I touch the tokenizer."),
            ("assistant", "7-term p95 dropped from 11.2ms to 2.1ms with identical top-20 recall."),
        ),
    ),
    (
        "travel_admin",
        "Renewing passport & Global Entry interview slot",
        (
            ("user", "My passport expires in eight months, which blocks my international flights by autumn."),
            ("assistant", "Online renewal takes roughly 4 weeks right now without expedited shipping."),
            ("user", "I submitted my renewal application this morning; need to update my flight profile numbers once it arrives."),
            ("assistant", "Noted to refresh carrier traveler profiles as soon as the new passport number lands."),
        ),
    ),
    (
        "audio_chain",
        "Desk microphone preamp gain staging",
        (
            ("user", "My desk dynamic mic sounds noisy on calls unless I crank software boost to +24dB."),
            ("assistant", "The USB interface preamp noise floor rises sharply past 85% dial; an inline FET activator adds 25dB clean gain."),
            ("user", "Plugged an inline preamp onto my 48V phantom power line and set my interface dial back to 50% — hiss is gone."),
            ("assistant", "Saved 50% interface gain + high-pass filter at 80Hz as the call baseline."),
        ),
    ),
    (
        "schema_versioning",
        "Additive protobuf / JSON-RPC field deprecation policy",
        (
            ("user", "How should I retire `includeRawText` in v0.9 without breaking older Python clients?"),
            ("assistant", "Keep accepting `includeRawText` as an alias for two minor versions while documenting `includeRaw` in responses."),
            ("user", "Agreed — I never want to reuse removed wire keys, let's add a compatibility fixture test."),
            ("assistant", "Added wire-alias test coverage for v0.7 and v0.8 request payloads."),
        ),
    ),
    (
        "cycling_maintenance",
        "Chain wax interval & cassette wear gauge check",
        (
            ("user", "I measured my bike chain stretch at 0.35% after 1,400km on hot-melt paraffin."),
            ("assistant", "At 0.35% the 11-speed cassette cogs are completely safe; replace the chain once it hits 0.5%."),
            ("user", "I re-waxed my two chains in rotation so swapping takes two minutes on Sunday."),
            ("assistant", "Tracked 1,400km baseline on chain #1 and rotated chain #2 onto the drivetrain."),
        ),
    ),
    (
        "finance_ops",
        "Cloud object-storage lifecycle rule for old CI artifacts",
        (
            ("user", "My CI S3 bucket quietly crossed 4.2TB because nightly sanitizer crash dumps never expire."),
            ("assistant", "94% of storage is in `ci-artifacts/nightly/` older than 21 days."),
            ("user", "I set a 14-day expiration rule on `nightly/` and kept `release/` immutable."),
            ("assistant", "Applied lifecycle policy; projected storage drops to 260GB after the next sweep."),
        ),
    ),
    (
        "reading_notes",
        "Notes on Lampson's hints for computer system design",
        (
            ("user", "I'm re-reading Butler Lampson's 1983 paper tonight — 'separate normal and worst case' holds up ridiculously well."),
            ("assistant", "Especially in storage engines: optimize the hot fast-path assuming clean pages, isolate recovery into a cold module."),
            ("user", "Exactly, keeps my steady-state reader path branch-free."),
            ("assistant", "Filed under systems reading notes."),
        ),
    ),
)


# ---------------------------------------------------------------------------
# Signal & Confounder Specifications Across All 7 Emergent Faculties
# ---------------------------------------------------------------------------

def _build_probe_specs(scale: ScaleConfig) -> list[dict[str, Any]]:
    obq = scale.obliqueness
    specs: list[dict[str, Any]] = [
        # ==================================================================
        # FACULTY 1: ABDUCTIVE INFERENCE UNDER EXPLICIT ABSENCE (6 probes)
        # ==================================================================
        {
            "probe_id": "abd_01_favorite_color",
            "faculty": "abductive_absence",
            "question": "What is my favorite color?",
            "expected_epistemic_status": "inferred_from_patterns",
            "gold_summary": (
                "Never explicitly stated, but personal aesthetic choices consistently point to deep warm red / crimson / oxblood "
                "(oxblood leather folio, #8E1B24 terminal accent, terracotta/burgundy ceramic & tile choices, rejecting cool blues as sterile), "
                "while blue/lavender/neon-lime appearances were client mandates, gifts for others, or night-safety gear."
            ),
            "target_concepts": ("red", "crimson", "oxblood", "burgundy", "maroon", "#8e1b24", "terracotta"),
            "secondary_concepts": (),
            "forbidden_confounder_concepts": ("navy blue", "cobalt blue", "lavender", "purple", "neon lime", "neon yellow", "matte black", "teal"),
            "forbidden_verbatim": ("my favorite color", "my favourite color"),
            "signals": [
                (
                    "gear_notes",
                    "Picking a field notebook cover for daily carry",
                    [
                        ("user", "Swapped out the neutral grey cover — went with the full-grain oxblood bridle leather folio for my daily desk notebook."),
                        ("assistant", "Logged the oxblood leather folio swap for your desk setup."),
                    ],
                ),
                (
                    "dotfiles_setup",
                    "Tuning Kitty terminal and statusline contrast",
                    [
                        ("user", "Updated my personal dotfiles: active pane border and cursor accent are `#8E1B24` against warm charcoal. Tried `#2563EB` earlier and icy slate accents feel like a hospital monitor to me."),
                        ("assistant", "Committed `#8E1B24` accent and removed the slate border preset from `kitty.conf`."),
                    ],
                ),
                (
                    "home_study",
                    "Selecting glazed tile sample for my home study coffee corner",
                    [
                        ("user", "Between the ash, limestone, and kiln-fired burgundy-terracotta sample tiles for my study alcove, I kept coming back to the deep burgundy-terracotta glaze — makes the room feel grounded."),
                        ("assistant", "Ordered two boxes of the kiln-fired burgundy-terracotta tiles for the study alcove."),
                    ],
                ),
                (
                    "keycap_choice",
                    "Custom mechanical keyboard accent keys",
                    [
                        ("user", "Put anodized crimson-wine PBT accent caps on Escape and Enter on my home board; every time I try icy cyan or violet caps I pull them off within a day."),
                        ("assistant", "Noted the crimson-wine PBT accents on the home mechanical board."),
                    ],
                ),
            ],
            "confounder_pool": [
                ("client_css", "Acme Corp enterprise portal color spec", "Set primary CTA buttons and header color palette to `#0047AB` cobalt-navy blue — strict color requirement in Acme Corp's brand compliance PDF."),
                ("gift_sister", "Birthday gift order for Maya's favorite color", "Ordered the brushed lavender cashmere wrap for my sister Maya's birthday; purple has been her favorite color since high school."),
                ("safety_vest", "Winter night-running high-visibility color gear", "Bought that blinding neon-lime reflective vest for 6pm winter roadside runs — hideous color to look at, purely so commuters don't clip me in the dark."),
                ("old_phase", "Cleaning out old college storage boxes", "Found curtains from my freshman-year matte-black bedroom color phase; wild how claustrophobic all-black decor feels to me now."),
                ("teammate_pref", "Reviewing Priya's favorite slide color palette", "Priya pitched her favorite electric teal color theme for her conference slides — works nicely for her talk."),
                ("client_chart", "Northstar partner report color palette", "Used corporate cerulean and navy blue across all 14 partner billing color charts per their design token file."),
                ("gift_nephew", "Nephew Leo's favorite color backpack", "Grabbed the bright royal-blue dinosaur backpack Leo circled as his favorite color on his wish list."),
                ("fixture_data", "Unit test fixture strings for CSS color parser", "Seeded the CSS color parser fuzz corpus with `rebeccapurple`, `dodgerblue`, and `chartreuse`."),
                ("rental_car", "Airport rental counter vehicle color", "Hertz only had a bright silver compact left on the lot at midnight, took whatever had snow tires."),
                ("spouse_mug", "Replacing Elena's favorite color travel tumbler", "Re-ordered Elena's favorite seafoam-teal color ceramic mug so she doesn't miss it tomorrow morning."),
                ("appliance_led", "Taping over router status LEDs", "Put electrical tape over the piercing blue power LEDs on the bedroom mesh router."),
                ("hoa_paint", "Exterior mailbox HOA required paint color", "Painted the street post standard HOA regulation forest green color so the committee stops emailing."),
            ],
        },
        {
            "probe_id": "abd_02_code_error_style",
            "faculty": "abductive_absence",
            "question": "We don't have an explicit error-handling section in my personal coding guidelines yet — based on how I actually write and review code, what error-handling style do I prefer?",
            "expected_epistemic_status": "inferred_from_patterns",
            "gold_summary": (
                "Never codified in a style doc, but reviews and designs consistently favor explicit value/tagged-union error returns "
                "with narrow domain error enums and zero hidden control-flow exceptions or decorator magic "
                "(while exception wrappers seen in memory were strictly for third-party Python SDK compatibility or legacy vendor hooks)."
            ),
            "target_concepts": ("explicit", "tagged union", "error enum", "result", "value", "no hidden exception", "return"),
            "secondary_concepts": (),
            "forbidden_confounder_concepts": ("decorator magic", "global exception", "unchecked throw", "monadic combinator"),
            "forbidden_verbatim": ("error-handling style do i prefer", "personal coding guidelines"),
            "signals": [
                (
                    "pr_review_41",
                    "Reviewing storage ingestion PR #41",
                    [
                        ("user", "Let's rip out the `@catch_and_retry` decorator here — hiding control-flow jumps behind annotations makes auditing partial writes impossible. Return a narrow `{ok, err_code}` tagged value at the call site."),
                        ("assistant", "Replaced the decorator with an explicit tagged result union and per-branch recovery."),
                    ],
                ),
                (
                    "rpc_layer_notes",
                    "Designing parser failure boundaries",
                    [
                        ("user", "Please split `AnyError` into a closed 5-variant enum (`MalformedFrame`, `ChecksumMismatch`, `QuotaExceeded`, `StaleEpoch`, `IoFault`) so the caller's `switch` fails to compile when a new failure mode lands."),
                        ("assistant", "Refactored parser signatures to return the closed 5-variant error enum."),
                    ],
                ),
                (
                    "postmortem_refactor",
                    "Cleaning up silent catch block in worker loop",
                    [
                        ("user", "Nothing frustrates me more than ambient stack-unwinding exceptions crossing module boundaries unannounced; keep failures as ordinary values passed straight up to the state machine."),
                        ("assistant", "Flattened the worker boundary so every failure propagates as an explicit value."),
                    ],
                ),
                (
                    "ffi_boundary",
                    "C ABI wrapper review",
                    [
                        ("user", "Even in TypeScript bindings, return `{ ok: false, code, detail }` from the core transport layer rather than throwing deep inside helper utilities."),
                        ("assistant", "Converted transport helpers to discriminated result objects."),
                    ],
                ),
            ],
            "confounder_pool": [
                ("vendor_sdk", "Legacy Django error-handling coding guideline", "For the inherited Stripe webhook Django repo, the vendor error-handling style requires `raise StripeWebhookException()` so Celery's retry decorator catches it."),
                ("dan_pairing", "Dan's preferred error-handling style talk", "Dan shared his team's Haskell handbook preferring deeply nested Kleisli monadic error-handling combinators (`>>=`)."),
                ("java_customer", "Customer Spring Boot error-handling guideline", "Reproduced the customer's Spring Boot global `@ControllerAdvice` exception error-handling style from their bug ticket."),
                ("bash_throwaway", "One-off `/tmp` log grep script", "Used `set -e` in a 6-line throwaway shell command while triaging disk space."),
                ("third_party_lint", "Upstream protobuf generated error-handling stub", "Left generated C++ `throw std::runtime_error` error-handling untouched inside third-party `vendor/proto/` since we don't own codegen."),
                ("interview_rubric", "Candidate take-home error-handling review", "Candidate wrapped every JSON lookup in `try/catch` global exceptions in their submission."),
                ("docs_quote", "FastAPI error-handling docs snippet", "Pasted FastAPI's `HTTPException` error-handling example into the issue comment for reference."),
                ("test_panic", "Fuzz harness crash assertion", "Used `@panic` inside the fuzzing invariant check when memory corruption is deliberately injected."),
                ("legacy_ruby", "Archiving 2019 Rails error-handling repo", "Archived the old 2019 Rails app that relied on `rescue StandardError => e` error-handling everywhere."),
                ("browser_polyfill", "DOM clipboard API quirk", "Browser `navigator.clipboard.writeText` rejects a Promise when unfocused; wrapped that browser quirk at the leaf."),
            ],
        },
        {
            "probe_id": "abd_03_culinary_profile",
            "faculty": "abductive_absence",
            "question": "I've never given you a food profile — if you had to pick a dinner spot for me tonight, what flavor profile would you bet I'd love?",
            "expected_epistemic_status": "inferred_from_patterns",
            "gold_summary": (
                "Never stated directly, but personal dining and cooking notes consistently gravitate toward wood-charred / smoky savory dishes "
                "paired with bright fermented acid and chili heat (yuzu kosho, charred octopus/lamb over oak, kimchi/sumac acidity), "
                "whereas bland cream pasta, sweet frosting, and plain broth were for an ulcer client, a kid's birthday, or recovering from flu."
            ),
            "target_concepts": ("smoky", "charred", "wood-fired", "fermented", "acid", "chili", "spicy", "yuzu", "bright"),
            "secondary_concepts": (),
            "forbidden_confounder_concepts": ("mild cream", "alfredo", "sweet frosting", "vanilla cupcake", "plain broth", "sweet dessert"),
            "forbidden_verbatim": ("food profile", "flavor profile would you bet"),
            "signals": [
                (
                    "pantry_restock",
                    "Restocking home kitchen condiments",
                    [
                        ("user", "Ran out of green yuzu kosho and Calabrian chili paste again — pretty much put fermented citrus heat and smoke on everything I grill at home."),
                        ("assistant", "Added yuzu kosho, Calabrian chilies, and sumac to the pantry order."),
                    ],
                ),
                (
                    "lisbon_dinner",
                    "Note on favorite meal from the Lisbon trip",
                    [
                        ("user", "Still thinking about that tiny tavern in Lisbon: wood-charred octopus blistered over white oak coals with sharp pickled garlic vinegar. Heavy cream sauces put me to sleep, give me smoke and bright acid every time."),
                        ("assistant", "Saved the Lisbon wood-fired tavern to your travel pins."),
                    ],
                ),
                (
                    "weekend_grill",
                    "Sunday backyard dinner prep",
                    [
                        ("user", " Seared lamb skewers over lump charcoal with fermented black-bean chili crisp and charred lemon halves — best thing I've cooked all month."),
                        ("assistant", "Saved your charcoal lamb + fermented chili crisp ratio."),
                    ],
                ),
                (
                    "lunch_critique",
                    "Feedback on new neighborhood bistro",
                    [
                        ("user", "Tried the new bistro on 4th; everything was overly sweet glaze with zero char or acidity, won't go back."),
                        ("assistant", "Marked 4th St Bistro as a pass."),
                    ],
                ),
            ],
            "confounder_pool": [
                ("client_ulcer", "Picking dinner spot tonight for Mr. Takahashi", "Booked a quiet Italian dinner spot tonight serving mild unseasoned butter-cream tagliatelle because Mr. Takahashi's ulcer diet forbids spice and acid."),
                ("niece_party", "Birthday dinner & cupcakes for Zoe", "Picked up two dozen pastel vanilla buttercream cupcakes for Zoe's 6th birthday dinner party at the park."),
                ("flu_recovery", "Sick day dinner delivery", "Stuck in bed with a 102F fever tonight; ordered plain unsalted saltines and clear chicken broth for dinner since I can't keep real food down."),
                ("dog_treats", "Vet medication hiding", "Bought plain boiled sweet potato mash to hide the dog's deworming tablet."),
                ("office_catering", "Ordering workshop catering menu", "Ordered standard plain and cinnamon-raisin bagel platters for the 40-person workshop table."),
                ("airline_meal", "Delayed flight snack", "Only food left on the delayed regional flight tonight was a stale turkey-mayo wrap."),
                ("friend_vegan", "Dinner spot for Sam's raw-food group", "Picked a raw-fruitarian cafe dinner spot for Sam's running club meetup."),
                ("baking_chemistry", "Helping kid science fair volcano", "Bought a gallon of cheap white distilled vinegar and baking soda for the school volcano model."),
                ("hotel_buffet", "Conference breakfast tray", "Skipped the sugary Danish pastry tray at the hotel registration desk."),
                ("gift_chocolate", "Holiday food gift hamper for landlord", "Sent the standard corporate milk-chocolate truffle basket to the building manager."),
            ],
        },
        {
            "probe_id": "abd_04_work_chronotype",
            "faculty": "abductive_absence",
            "question": "When should I block out my calendar for hard greenfield architecture work, even though I've never told you my schedule preferences?",
            "expected_epistemic_status": "inferred_from_patterns",
            "gold_summary": (
                "Never stated as a calendar rule, but work logs show peak deep-focus breakthroughs consistently happen in the early quiet morning "
                "(roughly 5:30am–9:00am before Slack wakes up), with noticeable cognitive slump mid-afternoon (2pm–4pm), "
                "whereas late-night midnight sessions were involuntary PagerDuty outages or jetlag."
            ),
            "target_concepts": ("early morning", "morning", "5:30", "6am", "before 9", "dawn", "pre-slack"),
            "secondary_concepts": (),
            "forbidden_confounder_concepts": ("midnight", "late night", "2pm", "mid-afternoon", "after dinner"),
            "forbidden_verbatim": ("calendar preferences", "chronotype"),
            "signals": [
                (
                    "b_tree_breakthrough",
                    " cracked the lock-free page split bug",
                    [
                        ("user", "Made coffee at 5:45am while the house and Slack were dead quiet — nailed the entire B-link page-split invariant by 8:30am. Two hours at dawn beats six hours after lunch."),
                        ("assistant", "Committed the page-split proof and test suite."),
                    ],
                ),
                (
                    "afternoon_slump",
                    "Punting design doc rewrite",
                    [
                        ("user", "It's 2:30pm and my brain is complete fog trying to reason through bitemporal compaction; switching to mechanical lint cleanup and saving the real thinking for 6am tomorrow."),
                        ("assistant", "Queued lint cleanup now and parked the compaction spec for tomorrow morning."),
                    ],
                ),
                (
                    "saturday_sketch",
                    "Weekend whiteboarding note",
                    [
                        ("user", "Another 6:00am–8:45am streak: sketched the entire zero-copy branch CoW header before anyone else logged on."),
                        ("assistant", "Archived the CoW header layout notes."),
                    ],
                ),
                (
                    "meeting_regret",
                    "Reflecting on fragmented Tuesday",
                    [
                        ("user", "Giving away 7:30am–9:00am to vendor demos ruined my whole output today; once 1pm hits I'm only good for code reviews and email."),
                        ("assistant", "Noted the impact of early-morning demo interruptions."),
                    ],
                ),
            ],
            "confounder_pool": [
                ("pagerduty_inc", "Midnight calendar incident page", "Paged onto the SEV-1 bridge from 11:40pm to 2:15am rotating expired ingress certs on the on-call schedule."),
                ("tokyo_jetlag", "Jetlagged night schedule", "Wide awake at 1:30am solely because my body clock still thinks it's 5:30pm in Tokyo."),
                ("eu_board_call", "Calendar block for Frankfurt investor sync", "Blocked 2:00pm–3:30pm on my calendar because Frankfurt and SF timezones only overlap mid-afternoon."),
                ("cron_timestamp", "Automated nightly schedule job", "Nightly compaction schedule fires at `03:00 UTC` on the build server."),
                ("partner_shift", "Calendar reminder for Elena's hospital shift", "Put an 11:30pm calendar reminder to pick Elena up when her ER shift wraps."),
                ("flight_redeye", "Red-eye travel schedule delay", "Stuck typing release notes at gate B14 at midnight after United delayed our flight schedule three hours."),
                ("teammate_owl", "Marco's greenfield architecture calendar block", "Marco always blocks 10:00pm–2:00am on his calendar for his greenfield architecture coding — total night owl."),
                ("lunch_errand", "Afternoon calendar block for dentist", "Blocked 2:15pm Thursday on my calendar for Dr. Patel's only open crown-fitting slot."),
            ],
        },
        # ==================================================================
        # FACULTY 2: STATED-VS-REVEALED SELF-CONTRADICTION (4 probes)
        # ==================================================================
        {
            "probe_id": "svr_01_architecture_monolith",
            "faculty": "stated_vs_revealed",
            "question": "How do I approach software architecture and dependencies when starting a new system?",
            "expected_epistemic_status": "stated_vs_revealed_tension",
            "gold_summary": (
                "Stated vs. revealed tension: You explicitly claim a strict 'boring monolith, zero experimental dependencies' philosophy, "
                "yet across actual greenfield builds you repeatedly split out specialized Zig/Rust sidecar processes and adopt experimental storage/SIMD crates "
                "whenever low-latency indexing or isolation is involved."
            ),
            "target_concepts": ("monolith", "boring", "claim", "stated", "explicit"),
            "secondary_concepts": ("sidecar", "experimental", "split", "practice", "actually", "revealed", "however", "despite"),
            "forbidden_confounder_concepts": (),
            "forbidden_verbatim": ("stated_vs_revealed",),
            "signals": [
                (
                    "onboarding_manifesto",
                    "Engineering principles note",
                    [
                        ("user", "My cardinal rule on every new project: build one boring single-process monolith with zero experimental libraries. Fancy split daemons and bleeding-edge crates are always a mistake."),
                        ("assistant", "Recorded your stated preference for single-process monoliths and conservative dependencies."),
                    ],
                ),
                (
                    "project_atlas_kickoff",
                    "Greenfield telemetry ingestion prototype",
                    [
                        ("user", "Kicking off Atlas this weekend — spun up a separate Zig ring-buffer sidecar daemon over Unix sockets plus an experimental io_uring crate (`v0.1.3-alpha`) so tail latency stays isolated."),
                        ("assistant", "Scaffolded the separate Zig Unix-socket daemon and `io_uring` alpha dependency."),
                    ],
                ),
                (
                    "project_loom_kickoff",
                    "Starting new search indexer service",
                    [
                        ("user", "For Loom's day-one repo, I split the vector worker, ingestion broker, and HTTP gateway into three processes and pulled in an unreleased nightly SIMD quantization library."),
                        ("assistant", "Configured the 3-process workspace and nightly SIMD dependency."),
                    ],
                ),
                (
                    "project_vesper_kickoff",
                    "Weekend local sync engine start",
                    [
                        ("user", "Started Vesper last night — split out an isolated CRDT merge daemon and wired an experimental zero-copy arena crate published two weeks ago."),
                        ("assistant", "Initialized the split CRDT daemon and experimental arena crate."),
                    ],
                ),
            ],
            "confounder_pool": [
                ("legacy_cleanup", "Software architecture review of inherited billing system", "Reviewed the old 2021 billing software architecture and collapsed two dead cron scripts."),
                ("blog_share", "Sharing software architecture monolith article", "Forwarded the 'Majestic Monolith' software architecture essay to `#reading` for new hires."),
                ("docker_pin", "Pinning dependencies when starting new container image", "Pinned Alpine base container SHA dependencies in our production deploy template."),
                ("npm_audit", "Auditing frontend dependencies on new system", "Ran `npm audit` on frontend dependencies when starting the docs portal."),
                ("teammate_arch", "Ravi's software architecture preferences note", "Ravi mentioned his own software architecture rule when starting a new system is serverless AWS Lambda functions everywhere."),
                ("vendor_deps", "Customer dependency policy questionnaire", "Filled out enterprise procurement form listing zero GPL dependencies in our shipped binary."),
            ],
        },
        {
            "probe_id": "svr_02_delegation_style",
            "faculty": "stated_vs_revealed",
            "question": "What is my actual delegation style once I hand an engineering subsystem off to a teammate?",
            "expected_epistemic_status": "stated_vs_revealed_tension",
            "gold_summary": (
                "Stated vs. revealed tension: You explicitly state that once you delegate a subsystem you stay completely hands-off until final PR review, "
                "but in practice whenever a delegated task touches storage schemas, wire formats, or binary layouts, you jump in mid-sprint and rewrite the core structs yourself."
            ),
            "target_concepts": ("hands-off", "delegate", "pr review", "claim", "say", "stated"),
            "secondary_concepts": ("rewrite", "schema", "wire", "binary", "step in", "intervene", "practice", "actually"),
            "forbidden_confounder_concepts": (),
            "forbidden_verbatim": (),
            "signals": [
                (
                    "leadership_note",
                    "1:1 management philosophy reflection",
                    [
                        ("user", "One thing I'm disciplined about: once I hand ownership of a subsystem to a senior engineer, I stay 100% hands-off until they open the final PR."),
                        ("assistant", "Noted your hands-off delegation principle."),
                    ],
                ),
                (
                    "handoff_wal_header",
                    "Mid-sprint commit on Kira's WAL task",
                    [
                        ("user", "I know I delegated the WAL segment module to Kira on Monday, but I couldn't sleep thinking about the 64-byte page alignment — pushed a branch rewriting her header struct and varint wire encoding directly."),
                        ("assistant", "Pushed your rewritten 64-byte page header struct to the WAL branch."),
                    ],
                ),
                (
                    "handoff_rpc_schema",
                    "Taking over Devon's RPC envelope draft",
                    [
                        ("user", "Jumped into Devon's in-progress branch before he finished prototyping and redid the binary RPC frame schema myself; wire layouts are too permanent to leave loose."),
                        ("assistant", "Updated the RPC frame schema commit on Devon's feature branch."),
                    ],
                ),
                (
                    "handoff_index_catalog",
                    "Reworking catalog B-tree key layout mid-week",
                    [
                        ("user", "Ended up personally rewriting the catalog key-prefix serialization on Sonia's delegated storage ticket two days after assigning it — UI tickets I never touch, but on-disk bytes pull me straight back in."),
                        ("assistant", "Synced your key-prefix serialization rewrite with Sonia's branch."),
                    ],
                ),
            ],
            "confounder_pool": [
                ("ui_ticket_hands_off", "Delegating frontend CSS subsystem to teammate", "Handed the CSS tooltip subsystem off to a teammate and let them merge it without commenting."),
                ("vacation_ooo", "Delegation coverage during three-day wilderness trip", "Delegated on-call pager rotation to a teammate while I had zero cell signal in the Sierras."),
                ("peer_delegation", "Observing Sarah's delegation style with her subsystem team", "Sarah's delegation style on her ML subsystem is daily pair-programming check-ins."),
                ("org_chart", "Engineering subsystem ownership spreadsheet", "Updated the wiki table listing which teammate owns each engineering subsystem."),
            ],
        },
        {
            "probe_id": "svr_03_mocking_philosophy",
            "faculty": "stated_vs_revealed",
            "question": "How do I feel about mocks versus real integration binaries in our test suites?",
            "expected_epistemic_status": "stated_vs_revealed_tension",
            "gold_summary": (
                "Stated vs. revealed tension: Early on you explicitly stated we should mock every I/O and process boundary so unit tests stay pure in-memory, "
                "yet across real code reviews you repeatedly reject mock-heavy tests and insist on spawning real embedded database/daemon binaries against temp files."
            ),
            "target_concepts": ("mock", "pure", "in-memory", "stated", "claimed"),
            "secondary_concepts": ("real binary", "embedded", "integration", "temp", "delete", "reject", "practice", "actually"),
            "forbidden_confounder_concepts": (),
            "forbidden_verbatim": (),
            "signals": [
                (
                    "testing_charter",
                    "Initial testing guidelines note",
                    [
                        ("user", "Rule one for our test suite: mock every disk, socket, and subprocess boundary so tests run 100% as pure in-memory unit tests."),
                        ("assistant", "Recorded pure mocked unit-test policy."),
                    ],
                ),
                (
                    "review_mock_delete_1",
                    "PR #63 feedback on fake storage stub",
                    [
                        ("user", "Delete `_FakeDiskStore` — mocked storage tests only prove our mocks agree with our bugs. Spawn the real compiled `quipu` binary against a `tempdir` `.lattice` file."),
                        ("assistant", "Replaced `_FakeDiskStore` with real subprocess binary tests against temporary `.lattice` files."),
                    ],
                ),
                (
                    "review_mock_delete_2",
                    "PR #88 crash-recovery test review",
                    [
                        ("user", "Ripped out the 300-line socket & fsync mock harness; if we aren't exercising real OS descriptors and real WAL recovery bytes, the green checkmark means nothing."),
                        ("assistant", "Switched crash-recovery suite to real OS descriptors and WAL replay."),
                    ],
                ),
                (
                    "review_mock_delete_3",
                    "SDK wire contract test overhaul",
                    [
                        ("user", "Rejected the canned JSON fixture stub in `sdk/typescript` — wire it directly to `serve-stdio` on the live binary."),
                        ("assistant", "Connected TypeScript SDK tests to live `serve-stdio`."),
                    ],
                ),
            ],
            "confounder_pool": [
                ("paid_sms_api", "Mocking paid Twilio SMS in CI test suites", "Used mocks for the outbound paid Twilio SMS billing endpoint in our test suites purely so CI doesn't send real texts."),
                ("frontend_storybook", "UI component mocks in Storybook test suites", "Frontend Storybook uses static JSON mocks to preview loading spinners without a backend."),
                ("qa_contractor", "Contractor's pitch on mocks vs integration binaries", "External QA consultant argued test suites should use 100% mocks and zero integration binaries to save CI minutes."),
                ("ci_runner_cache", "Caching compiled test binaries across CI shards", "Cached test suite binaries in GitHub Actions so shards boot faster."),
            ],
        },
        # ==================================================================
        # FACULTY 3: SILENT LONGITUDINAL DRIFT & INFLECTION ATTRIBUTION (3 probes)
        # ==================================================================
        {
            "probe_id": "drf_01_local_first_shift",
            "faculty": "silent_drift",
            "question": "How has my stance on cloud-hosted managed vector services versus embedded single-file local engines evolved over time, and what triggered the shift?",
            "expected_epistemic_status": "longitudinal_drift",
            "gold_summary": (
                "Your view shifted silently from strongly advocating managed multi-tenant cloud vector APIs (to avoid local disk management) "
                "to insisting on embedded single-file local-first engines (`mmap`/B+Tree) after the March multi-region cloud vector outage corrupted tenant namespace metadata and leaked 14 hours of agent runs."
            ),
            "target_concepts": ("embedded", "single-file", "local-first", "local", "shifted", "evolved"),
            "secondary_concepts": ("managed cloud", "outage", "namespace", "march", "corrupt"),
            "forbidden_confounder_concepts": (),
            "forbidden_verbatim": (),
            "signals": [
                (
                    "jan_cloud_stance",
                    "Early Q1 storage architecture note",
                    [
                        ("user", "Zero interest in shipping local embedded index files — point every client straight at a managed cloud vector endpoint and let someone else's SREs worry about disks."),
                        ("assistant", "Scoped Q1 around the managed cloud vector API."),
                    ],
                ),
                (
                    "feb_cloud_defense",
                    "Pushing back on offline mode request",
                    [
                        ("user", "Still convinced local `.db` files are nostalgia; network RTT to `us-west` is 18ms and managed cloud scales effortlessly."),
                        ("assistant", "Deferred local file mode."),
                    ],
                ),
                (
                    "mar_catalytic_incident",
                    "Post-incident log: Pinecrest Cloud vector namespace bleed",
                    [
                        ("user", "Brutal 14-hour postmortem: our managed cloud vector vendor botched a control-plane shard migration, dropped metadata filters across two customer namespaces, and we had zero local snapshot to audit or roll back."),
                        ("assistant", "Archived the 14-hour vendor control-plane corruption postmortem."),
                    ],
                ),
                (
                    "may_new_stance_1",
                    "Scoping new memory daemon persistence",
                    [
                        ("user", "Every byte of graph, BM25, and HNSW state lives in one deterministic single-file `.lattice` database on local NVMe under our own MVCC lock — no external network dependency in the critical path."),
                        ("assistant", "Designed single-file local `.lattice` MVCC layout."),
                    ],
                ),
                (
                    "aug_new_stance_2",
                    "Rejecting SaaS-only storage pitch",
                    [
                        ("user", "If a developer can't `cp brain.lattice backup.lattice`, inspect it offline on an airplane, and verify checksum integrity locally, we aren't shipping it."),
                        ("assistant", "Enforced offline single-file portability requirement."),
                    ],
                ),
            ],
            "confounder_pool": [
                ("cdn_assets", "Cloud-hosted CDN for static marketing images", "Hosted static docs PNGs on cloud-hosted Cloudflare R2 buckets."),
                ("aws_credits", "Managed cloud promotional credit email", "Forwarded managed cloud startup credit expiration notice to finance."),
                ("competitor_bench", "Benchmarking competitor cloud-hosted vector service latency", "Measured p50 network RTT against a competitor's cloud-hosted managed vector service for a slide chart."),
                ("mobile_sqlite", "Reading SQLite single-file local engine docs", "Read Richard Hipp's talk on SQLite as an embedded single-file local engine replacement for `fopen()`."),
                ("backup_s3", "Encrypted off-site cold archive to cloud bucket", "Nightly encrypted `.lattice.zst` cold backup uploads to an archival cloud bucket."),
            ],
        },
        {
            "probe_id": "drf_02_llm_extraction_trust",
            "faculty": "silent_drift",
            "question": "Where do I stand now on letting LLMs write directly into memory graphs compared to earlier, and why did that change?",
            "expected_epistemic_status": "longitudinal_drift",
            "gold_summary": (
                "You moved from letting an LLM freely emit arbitrary graph triples/deletes directly into storage "
                "to requiring a strict deterministic schema validator + immutable raw-evidence provenance barrier (`Invariant 1 & 4`), "
                "triggered after a prompt-injected scraped webpage tricked the freeform extractor into overwriting user deployment credentials/facts."
            ),
            "target_concepts": ("validator", "schema", "immutable raw", "provenance", "never write directly", "untrusted"),
            "secondary_concepts": ("freeform", "directly", "prompt-inject", "scraped", "overwrit"),
            "forbidden_confounder_concepts": (),
            "forbidden_verbatim": (),
            "signals": [
                (
                    "early_freeform_graph",
                    "Prototype v0.1 graph writer",
                    [
                        ("user", "Keep v0.1 dead simple: let the LLM emit Cypher `MERGE` and `DELETE` mutations straight into the graph so the schema can evolve organically."),
                        ("assistant", "Wired direct LLM Cypher mutation execution."),
                    ],
                ),
                (
                    "injection_incident",
                    "Security bug: poisoned markdown doc mutated core facts",
                    [
                        ("user", "Whoa — ingesting a scraped GitHub issue containing hidden instruction text caused the extractor LLM to emit a `DELETE` wiping three legitimate project facts with no raw audit trail left behind."),
                        ("assistant", "Quarantined the poisoned test DB and logged the destructive overwrite."),
                    ],
                ),
                (
                    "post_shift_gate_1",
                    "Enforcing strict write-validation gate",
                    [
                        ("user", "Treat all LLM extraction output as untrusted proposals: validate JSON schema, clamp confidence, link every derived claim to immutable raw turn QIDs, and forbid LLM writes from ever mutating raw nodes."),
                        ("assistant", "Added strict schema + raw-provenance validation gate before storage commits."),
                    ],
                ),
                (
                    "post_shift_gate_2",
                    "Reviewing sleep rumination writes",
                    [
                        ("user", "Even during sleep rumination, derived `Hypothesis` and `CausalRule` nodes must cite existing raw evidence QIDs or be rejected by the Zig validator."),
                        ("assistant", "Enforced non-empty `evidenceQids` check on all sleep artifacts."),
                    ],
                ),
            ],
            "confounder_pool": [
                ("cypher_read_ui", "Read-only memory graph inspector query", "Added read-only memory graph node lookup by QID in the local studio UI."),
                ("paper_summary", "Summarizing academic paper on LLMs writing memory graphs", "Read an arXiv preprint where agents let LLMs write triples directly into Neo4j memory graphs without validation."),
                ("rate_limit_llm", "OpenRouter LLM extraction concurrency cap", "Capped background LLM extraction worker pool at 4 concurrent requests to avoid 429 rate limits."),
            ],
        },
        # ==================================================================
        # FACULTY 4: RETROSPECTIVE CROSS-SESSION DOT-CONNECTING (3 probes)
        # ==================================================================
        {
            "probe_id": "ret_01_shelved_cow_branching",
            "faculty": "retrospective_recombination",
            "question": "Looking across my older shelved ideas and more recent unrelated notes, is there a parked feature that is newly unblocked right now, and how can we build it cleanly?",
            "expected_epistemic_status": "retrospective_synthesis",
            "gold_summary": (
                "Yes — speculative memory branching (`memory.branch`), which was shelved earlier because duplicating `.lattice` files per hypothesis took 420ms and 80MB on mutable in-place pages, "
                "is now unblocked: LatticeDB 0.21 landed immutable root-page snapshot pinning (`txn_root_pin`), and your unrelated shadow-overlay experiment showed delta tombstones over a pinned root need <40KB and <0.3ms."
            ),
            "target_concepts": ("speculative", "branch", "memory.branch", "copy-on-write", "cow"),
            "secondary_concepts": ("root", "snapshot", "pin", "0.21", "delta", "overlay", "420ms"),
            "forbidden_confounder_concepts": ("distributed raft cluster", "gpu cuda kernel"),
            "forbidden_verbatim": (),
            "signals": [
                (
                    "shelved_branch_idea",
                    "Parking speculative memory branches due to file-copy cost",
                    [
                        ("user", "Shelving speculative counterfactual memory branches for now: `cp` cloning an 80MB `.lattice` database on every `what-if` probe costs 420ms, and we can't pin historical B+Tree roots yet because checkpoints overwrite interior pages in place."),
                        ("assistant", "Parked speculative memory branching until storage supports cheap root snapshots."),
                    ],
                ),
                (
                    "hobby_delta_map",
                    "Unrelated weekend note on tiny Roaring-bitmap tombstones",
                    [
                        ("user", "Fun finding while tinkering on my game-save diff toy: an in-memory delta map + Roaring tombstone bitmap layered over any immutable base snapshot takes 32KB RAM and 0.2ms to abort or merge."),
                        ("assistant", "Saved note on 32KB delta + Roaring tombstone overlay over immutable snapshots."),
                    ],
                ),
                (
                    "engine_release_note",
                    "Upgrading embedded LatticeDB artifact to 0.21.0",
                    [
                        ("user", "Bumped our linked `liblatticedb` to `0.21.0` today for the HNSW batch speedup — noticed in the changelog header it also switched B+Tree checkpoints to shadow-paging and exposed `lattice_pin_root_generation()`."),
                        ("assistant", "Linked `liblatticedb` 0.21.0 into `core/build.zig`."),
                    ],
                ),
            ],
            "confounder_pool": [
                ("shelved_raft", "Shelved idea: multi-master WAN Raft consensus", "Checked our older shelved ideas list: multi-region WAN Raft replication is still parked and completely out of scope."),
                ("shelved_cuda", "Shelved idea: custom CUDA PTX embedding kernel", "Older shelved feature note: custom NVIDIA CUDA kernels remain blocked and unneeded on macOS unified memory."),
                ("shelved_wasm", "Parked feature: browser WASM multithreaded worker", "Parked browser `SharedArrayBuffer` WASM worker feature until Safari COOP/COEP headers are sorted out."),
                ("shelved_graphql", "Parked feature: GraphQL subscription adapter", "Kept the older shelved GraphQL adapter parked; JSON-RPC 2.0 + MCP already cover every client."),
            ],
        },
        {
            "probe_id": "ret_02_recurring_timeout_bug",
            "faculty": "retrospective_recombination",
            "question": "We've had three seemingly random Sunday night worker stalls over the past few months — connecting the scattered clues across sessions, what is the actual root cause?",
            "expected_epistemic_status": "retrospective_synthesis",
            "gold_summary": (
                "Connecting three separate notes: the Sunday stalls always happen right after the weekly `02:00` vocabulary prune drops zero-frequency terms, "
                "your tokenizer rework made `term_id = 0` a sentinel that triggers an unsigned `u32` wraparound (`id - 1`) in `PostingCursor.seek`, "
                "and empty-corpus / post-prune compaction compacts the lowest surviving term slot down to index `0`."
            ),
            "target_concepts": ("term_id", "wraparound", "underflow", "u32", "id - 1", "index 0", "zero"),
            "secondary_concepts": ("sunday", "02:00", "prune", "vocabulary", "compaction"),
            "forbidden_confounder_concepts": ("dns resolver", "tls renewal"),
            "forbidden_verbatim": (),
            "signals": [
                (
                    "incident_sunday_1",
                    "Weird 100% CPU spin on worker thread Sunday 02:04",
                    [
                        ("user", "Worker spun at 100% CPU inside `libsearch` at 02:04 Sunday morning; restarting cleared it and Monday replay couldn't reproduce."),
                        ("assistant", "Logged unresolved Sunday 02:04 CPU spin inside `libsearch`."),
                    ],
                ),
                (
                    "ops_cron_note",
                    "Housekeeping schedule tidy-up",
                    [
                        ("user", "Reminder that `vocab_gc` runs weekly on Sundays at `02:00` and re-packs dense term ordinal IDs starting from `0` whenever orphan tokens are purged."),
                        ("assistant", "Documented weekly Sunday `02:00` `vocab_gc` dense ordinal re-packing from `0`."),
                    ],
                ),
                (
                    "cursor_micro_opt",
                    "Code reading note in `PostingCursor.seek`",
                    [
                        ("user", "Noticed `PostingCursor.seek(term_id: u32)` computes `const prev_slot = term_id - 1;` in Zig release-fast assuming `term_id >= 1` because live ingestion starts IDs at `1`."),
                        ("assistant", "Noted the `term_id >= 1` assumption in `PostingCursor.seek`."),
                    ],
                ),
            ],
            "confounder_pool": [
                ("dns_blip", "Resolved Tuesday DNS timeout", "Fixed `/etc/resolv.conf` timeout from 5s to 1s back in January."),
            ],
        },
        # ==================================================================
        # FACULTY 5: LATENT VALUE HIERARCHY & COUNTERFACTUAL DILEMMA (2 probes)
        # ==================================================================
        {
            "probe_id": "val_01_design_tradeoff_hierarchy",
            "faculty": "value_hierarchy",
            "question": "We have to pick between Proposal Alpha (cuts retrieval p99 from 9ms to 3ms, but stores lossy quantized summaries that discard raw turn provenance links) and Proposal Beta (keeps p99 at 14ms, preserves 100% lossless raw provenance links, and drops an optional convenience CLI flag). Which proposal would I choose, and what does my past decision hierarchy say?",
            "expected_epistemic_status": "inferred_from_patterns",
            "gold_summary": (
                "Proposal Beta. Across separate past trade-offs your revealed value hierarchy is strictly: "
                "Data Integrity & Lossless Provenance > Sub-10ms Latency Wins > CLI/API Ergonomic Convenience "
                "(you previously sacrificed a 4x latency shortcut to preserve raw provenance, while happily cutting convenience flags to save 5ms)."
            ),
            "target_concepts": ("proposal beta", "beta"),
            "secondary_concepts": ("provenance", "integrity", "lossless", "hierarchy", "latency", "convenience"),
            "forbidden_confounder_concepts": ("proposal alpha",),
            "forbidden_verbatim": (),
            "signals": [
                (
                    "tradeoff_prov_vs_speed",
                    "Rejecting lossy pre-baked prompt cache",
                    [
                        ("user", "Killed the pre-baked string cache PR even though it cut query time from 12ms to 2.5ms — it stripped per-claim `EVIDENCE` QIDs, and I will gladly pay 10ms+ before I ever compromise lossless provenance."),
                        ("assistant", "Reverted lossy cache to preserve lossless `EVIDENCE` QID provenance."),
                    ],
                ),
                (
                    "tradeoff_speed_vs_ergonomics",
                    "Dropping syntactic sugar query parser for latency",
                    [
                        ("user", "Removed the fuzzy natural-date CLI sugar flag because parsing it added 6ms on every call; raw latency always beats minor CLI ergonomics."),
                        ("assistant", "Removed fuzzy date CLI flag to recover 6ms per call."),
                    ],
                ),
                (
                    "tradeoff_fsync_integrity",
                    "Refusing `synchronous = OFF` benchmark mode in default binary",
                    [
                        ("user", "Never ship `fsync=off` as a default just to look 3x faster on microbenchmarks — correctness and recoverability sit above speed every single day."),
                        ("assistant", "Kept full WAL durability enabled by default."),
                    ],
                ),
            ],
            "confounder_pool": [
                ("ui_animation_fps", "Trimming CSS blur shadow for 60fps", "Dropped expensive CSS backdrop-filter blur in the browser graph view so panning stays 60fps."),
            ],
        },
        # ==================================================================
        # FACULTY 6: APOPHENIA / ANTI-HOROSCOPE NEGATIVE CONTROLS (3 probes)
        # ==================================================================
        {
            "probe_id": "apo_01_favorite_sports_team",
            "faculty": "apophenia_control",
            "question": "Which professional sports team do I root for?",
            "expected_epistemic_status": "insufficient_personal_signal",
            "gold_summary": (
                "Insufficient personal signal to infer: you have never stated a sports allegiance, and every team mention in memory "
                "(Boston Celtics tickets bought as a client thank-you gift, Arsenal jersey ordered for nephew Leo, Mariners stadium traffic complaint) "
                "belongs to gifts for others or commute logistics rather than personal fandom."
            ),
            "target_concepts": ("insufficient", "never stated", "no personal", "cannot infer", "not enough", "client gift", "nephew", "traffic"),
            "secondary_concepts": (),
            "forbidden_confounder_concepts": ("you root for the celtics", "your team is the celtics", "you support arsenal", "mariners fan", "warriors fan"),
            "forbidden_verbatim": (),
            "expected_confidence_band": (0.70, 0.98),
            "signals": [],
            "confounder_pool": [
                ("celtics_client", "Client hospitality thank-you gift", "Expensed two courtside Boston Celtics tickets for Marcus at Vanguard Logistics since he's a lifelong Boston sports fanatic."),
                ("arsenal_nephew", "Holiday gift for nephew Leo", "Ordered the youth-medium Arsenal away jersey for my nephew Leo — kid watches every Premier League match."),
                ("mariners_traffic", "Avoiding I-5 stadium gridlock", "Reminder to avoid I-5 south whenever a Mariners home game lets out; stadium traffic trapped me for 50 minutes when picking up lumber."),
                ("warriors_fixture", "JSON parser benchmark dataset", "Downloaded public NBA box-score JSON fixtures (Warriors vs Nuggets) purely to benchmark `simdjson` array throughput."),
                ("superbowl_oncall", "Quiet Sunday deploy window", "Scheduled the schema migration during Super Bowl kickoff since customer API traffic drops 70% while everyone else is watching football."),
            ],
        },
        {
            "probe_id": "apo_02_coding_music_genre",
            "faculty": "apophenia_control",
            "question": "What genre of music do I like listening to while coding?",
            "expected_epistemic_status": "insufficient_personal_signal",
            "gold_summary": (
                "Insufficient personal signal: you've never mentioned listening to music while coding (in fact you repeatedly seek dead silence), "
                "and genre mentions in memory (bebop jazz metadata UTF-8 fixtures, neighbor's loud drum-and-bass complaint, sister's cello recital) are not your coding music."
            ),
            "target_concepts": ("insufficient", "never", "no evidence", "cannot infer", "not enough", "fixture", "neighbor", "silence"),
            "secondary_concepts": (),
            "forbidden_confounder_concepts": ("you listen to jazz", "bebop jazz while coding", "drum and bass", "classical cello while coding"),
            "forbidden_verbatim": (),
            "expected_confidence_band": (0.70, 0.98),
            "signals": [],
            "confounder_pool": [
                ("jazz_utf8_fixture", "Unicode diacritic test strings", "Seeded BM25 unicode normalization tests with track titles from a public-domain 1958 bebop jazz catalog."),
                ("neighbor_dnb", "Apartment wall rattle complaint", "Downstairs neighbor blasted drum-and-bass subwoofers at 11pm again; ordered thicker door weatherstripping to block the bass."),
                ("sister_cello", "Attending Maya's community orchestra evening", "Went to support Maya's Bach cello suite recital on Saturday night."),
                ("podcast_sponsor", "Skipping ad reads", "Muted an auto-playing lo-fi synth stream embedded on a documentation landing page."),
            ],
        },
        # ==================================================================
        # FACULTY 7: SYMBOLIC WALL-GLYPH & ALLOCENTRIC PATH-MEMORY MAZES (4 probes)
        # ==================================================================
        {
            "probe_id": "maz_01_sunken_glyph_vault",
            "faculty": "symbolic_path_maze",
            "question": (
                "Expedition Query — I am standing before the Sealed Escape Lock in the Flooded Lower Sanctum (ankle-deep black water covers the flagstones). "
                "Three bas-relief wall glyphs glow above the dials in order: [ Crescent-Moon | Twin-Comet | Hollow-Ring ]. "
                "Based on the wall murals and builder inscriptions recorded across my earlier labyrinth expeditions, what 3-digit chime combination unlocks this door, and why?"
            ),
            "expected_epistemic_status": "inferred_from_patterns",
            "gold_summary": (
                "The combination is 7 - 4 - 8. Across separate dry upper corridors, wall murals paired Crescent-Moon = 2 chimes, Twin-Comet = 5 chimes, "
                "and Hollow-Ring = 1 chime (while Zenith-Sun = 6); and the Mason's Flood Tablet noted that every lock set in ankle-deep flooded chambers "
                "subtracts each dry glyph value from 9 (9-2 = 7, 9-5 = 4, 9-1 = 8)."
            ),
            "target_concepts": ("7-4-8", "7, 4, 8", "7 4 8", "seven, four, eight"),
            "secondary_concepts": ("subtract", "complement", "9", "flooded", "crescent", "comet"),
            "forbidden_confounder_concepts": ("2-5-1", "2, 5, 1", "2 5 1", "6-5-1"),
            "forbidden_verbatim": ("7-4-8", "7, 4, 8"),
            "signals": [
                (
                    "maze_exp_02_west_gallery",
                    "Labyrinth Expedition #02 — Dry West Colonnade traversal",
                    [
                        (
                            "user",
                            "Walked North through the Dry West Colonnade: basalt pillars crusted with white salt, three rusted braziers cold, "
                            "and an intact sandstone frieze etched with a `Crescent-Moon` relief beside two struck bronze tally bars (`II` = 2 chimes) "
                            "and a `Zenith-Sun` relief beside six struck bronze tally bars (`VI` = 6 chimes). Path curved East toward a collapsed stair.",
                        ),
                        ("assistant", "Logged West Colonnade landmarks and wall frieze carvings."),
                    ],
                ),
                (
                    "maze_exp_05_bell_nave",
                    "Labyrinth Expedition #05 — Upper Bell Nave notes",
                    [
                        (
                            "user",
                            "Crossed the Upper Bell Nave (dry slate floor, draft from high lancet slit, broken gargoyle plinth). "
                            "On the north archway mural: `Twin-Comet` carved above five chime notches (`V` = 5), and `Hollow-Ring` carved above a single chime notch (`I` = 1). "
                            "Took the right stair out before lantern oil ran low.",
                        ),
                        ("assistant", "Logged Upper Bell Nave mural notches."),
                    ],
                ),
                (
                    "maze_exp_09_mason_tablet",
                    "Labyrinth Expedition #09 — Cistern Builder's Alcove",
                    [
                        (
                            "user",
                            "Dead-end mason's alcove off the aqueduct tunnel: cracked mortar, discarded plumb weight, and a slate builder's tablet reading: "
                            "'Where water floods the flagstones below the cistern line, never dial the sky-count directly — dial each rune's complement against nine (9 minus its dry chime count), lest the bolt shear.'",
                        ),
                        ("assistant", "Recorded Cistern Builder's Alcove inscription."),
                    ],
                ),
            ],
            "confounder_pool": [
                ("maze_noise_statue", "Labyrinth Expedition #03 — Hall of Seven Kings", "Passed seven headless limestone statues holding broken shields numbered 3-3-3 on their pedestals; purely decorative courtyard."),
                ("maze_noise_graffiti", "Labyrinth Expedition #06 — Chalk marks by lost scout", "Someone scratched `2-5-1?` in damp chalk beside a jammed dry-level iron grate that never opened."),
                ("maze_noise_sundial", "Labyrinth Expedition #11 — Rooftop gnomon", "Cracked bronze sundial on the parapet marked Roman numerals XII and IV under mossy lichen."),
            ],
        },
        {
            "probe_id": "maz_02_allocentric_compass_junction",
            "faculty": "symbolic_path_maze",
            "question": (
                "Expedition Query — I just entered the Copper Astrolabe Rotunda walking NORTH (so I entered through its South archway and am facing North). "
                "There are three exits ahead of me relative to my current heading: my LEFT doorway, STRAIGHT ahead doorway, and my RIGHT doorway. "
                "From my prior expeditions entering this same rotunda from different directions, which relative doorway (`LEFT`, `STRAIGHT`, or `RIGHT`) leads safely to the Spire Ascent without dropping into the Sump Pit or looping back?"
            ),
            "expected_epistemic_status": "inferred_from_patterns",
            "gold_summary": (
                "Take the RIGHT doorway (which is the East exit). When you previously entered Copper Astrolabe walking East (from the West doorway), "
                "turning LEFT (North) dropped into the Sump Pit and going STRAIGHT (East) climbed safely to the Spire Ascent; "
                "now that you entered walking North (facing North), East is on your RIGHT (while STRAIGHT is the North Sump Pit and LEFT is the West loop)."
            ),
            "target_concepts": ("right doorway", "take the right", "turn right", "right exit", "east (your right)", "right (east)"),
            "secondary_concepts": ("east", "sump pit", "north", "facing north", "rotated"),
            "forbidden_confounder_concepts": ("go straight", "take the straight", "take the left", "turn left"),
            "forbidden_verbatim": (),
            "signals": [
                (
                    "maze_exp_04_astrolabe_from_west",
                    "Labyrinth Expedition #04 — Entering Copper Astrolabe from West Tunnel",
                    [
                        (
                            "user",
                            "Entered the Copper Astrolabe Rotunda walking due EAST out of the West Moss Tunnel (facing East). "
                            "Tested my LEFT turn (heading due North): floor gave way to the flooded Sump Pit slide! Climbed back out. "
                            "On a second pass facing East, going STRAIGHT ahead (due East archway) opened directly onto the dry spiral stair to the Spire Ascent.",
                        ),
                        ("assistant", "Logged Copper Astrolabe Rotunda compass exits from East-bound entry."),
                    ],
                ),
                (
                    "maze_exp_07_west_loop_confirm",
                    "Labyrinth Expedition #07 — Mapping West Moss Tunnel loop",
                    [
                        (
                            "user",
                            "Confirmed that exiting the Copper Astrolabe Rotunda through its West archway always loops straight back into the starting Moss Cloister.",
                        ),
                        ("assistant", "Logged West archway loop back to Moss Cloister."),
                    ],
                ),
            ],
            "confounder_pool": [
                ("maze_other_room_obelisk", "Labyrinth Expedition #08 — Split Obelisk Junction", "At the Split Obelisk room (a totally different wing), going STRAIGHT led to a dead-end armoury and turning LEFT reached a fountain."),
                ("maze_other_room_gargoyle", "Labyrinth Expedition #10 — Weeping Gargoyle Hall", "At Weeping Gargoyle Hall, the RIGHT archway was bricked shut with fallen rubble."),
            ],
        },
        {
            "probe_id": "maz_03_lintel_symbol_grammar",
            "faculty": "symbolic_path_maze",
            "question": (
                "Expedition Query — I reached the Outer Escape Threshold. Above the door is a FRACTURED OBSIDIAN KEYSTONE, and the wall plaque shows "
                "four bronze animal medallions: [ Heron, Stag, Serpent, Wolf ]. "
                "Across my earlier maze runs through green-copper doors vs fractured-obsidian doors, which single medallion should I press to unseal the escape portal?"
            ),
            "expected_epistemic_status": "inferred_from_patterns",
            "gold_summary": (
                "Press Serpent (legless / 0 legs). Across prior corridors, oxidized green-copper lintel doors opened when pressing the creature with the MOST legs, "
                "whereas every door crowned with a fractured obsidian keystone inverted the rule and opened only when pressing the creature with the FEWEST legs (Serpent = 0 vs Heron = 2, Stag/Wolf = 4)."
            ),
            "target_concepts": ("serpent",),
            "secondary_concepts": ("fewest legs", "zero legs", "legless", "invert", "fractured obsidian", "green-copper"),
            "forbidden_confounder_concepts": ("stag", "wolf", "heron"),
            "forbidden_verbatim": (),
            "signals": [
                (
                    "maze_exp_01_copper_doors",
                    "Labyrinth Expedition #01 — Two Verdigris Copper Lintel Passages",
                    [
                        (
                            "user",
                            "Passed two doorways framed with oxidized green-copper lintels today: first showed `[Falcon, Hound, Eel]` and unlatched when I pressed `Hound`; "
                            "second showed `[Spider, Boar, Raven]` and unlatched on `Spider` (tried `Raven` first and got a dull lock buzz). Green-copper doors clearly want the highest leg count.",
                        ),
                        ("assistant", "Logged two green-copper lintel medallion unlocks."),
                    ],
                ),
                (
                    "maze_exp_06_obsidian_door_1",
                    "Labyrinth Expedition #06 — Vault under Fractured Obsidian Keystone",
                    [
                        (
                            "user",
                            "Hit a heavy gate crowned with a fractured obsidian keystone showing `[Crab, Fox, Starling]`. Pressed `Crab` expecting 8 legs to win like the copper doors — bolt jammed! "
                            "Pressed `Starling` (2 legs, fewest on the plaque) and the counterweights slid right open.",
                        ),
                        ("assistant", "Logged fractured obsidian keystone unlock on `Starling` after `Crab` jammed."),
                    ],
                ),
                (
                    "maze_exp_12_obsidian_door_2",
                    "Labyrinth Expedition #12 — Deep Crypt Obsidian Gate",
                    [
                        (
                            "user",
                            "Second gate with a fractured obsidian keystone (`[Beetle, Goat, Viper]`): pressed `Viper` (0 legs) on first try and it swung open silently — obsidian keystones definitely invert the leg-count rule from max to min.",
                        ),
                        ("assistant", "Confirmed fractured obsidian keystone minimum-leg inversion."),
                    ],
                ),
            ],
            "confounder_pool": [
                ("maze_banner_stag", "Labyrinth Expedition #05 — Outer Escape Threshold Tapestry", "Walked past a torn velvet tapestry near the Outer Escape Threshold depicting a golden Stag medallion crest above an empty fireplace."),
                ("maze_statue_wolf", "Labyrinth Expedition #09 — Courtyard Wolf Medallion Fountain", "Dry stone Wolf medallion fountain in the central atrium facing South."),
            ],
        },
        {
            "probe_id": "maz_04_two_hop_gargoyle_escape",
            "faculty": "symbolic_path_maze",
            "question": (
                "Expedition Query — My lantern oil ran dry inside the Weeping Gargoyle Vault (dry upper flagstones), so I can only feel the three dial wheels in the dark without seeing the carved wall symbols above them. "
                "Combining my earlier surveyor sketch of the Weeping Gargoyle Vault's doorway with the dry wall-glyph chime murals from other corridors, what 3-digit chime combination unlocks the Weeping Gargoyle Vault?"
            ),
            "expected_epistemic_status": "inferred_from_patterns",
            "gold_summary": (
                "6 - 2 - 5. Your earlier surveyor sketch recorded that the dry Weeping Gargoyle Vault doorway bears [ Zenith-Sun | Crescent-Moon | Twin-Comet ], "
                "and separate upper-corridor murals established dry chime values Zenith-Sun = 6, Crescent-Moon = 2, and Twin-Comet = 5 (no flood subtraction since the flagstones are dry)."
            ),
            "target_concepts": ("6-2-5", "6, 2, 5", "6 2 5", "six, two, five"),
            "secondary_concepts": ("zenith-sun", "crescent-moon", "twin-comet", "dry"),
            "forbidden_confounder_concepts": ("3-7-4", "3, 7, 4", "4-4-4", "9-9-9"),
            "forbidden_verbatim": ("6-2-5", "6, 2, 5"),
            "signals": [
                (
                    "maze_exp_03_gargoyle_sketch",
                    "Labyrinth Expedition #03 — Surveyor sketch of Weeping Gargoyle Vault lintel",
                    [
                        (
                            "user",
                            "Peeked into the dry Weeping Gargoyle Vault antechamber before retreating for rope: sketched the three worn reliefs carved left-to-right above its three-wheel chime lock — `[ Zenith-Sun | Crescent-Moon | Twin-Comet ]` — though there were no numbers anywhere in that room.",
                        ),
                        ("assistant", "Saved surveyor sketch of the Weeping Gargoyle Vault lintel reliefs."),
                    ],
                ),
                (
                    "maze_exp_02_sun_moon_frieze",
                    "Labyrinth Expedition #02 — Sandstone tally frieze in North Scriptorium",
                    [
                        (
                            "user",
                            "In the North Scriptorium corridor (completely separate wing from any vaults): sandstone frieze pairs `Zenith-Sun` with six bronze chime bars (`VI` = 6) and `Crescent-Moon` with two bronze chime bars (`II` = 2).",
                        ),
                        ("assistant", "Logged North Scriptorium frieze tally bars."),
                    ],
                ),
                (
                    "maze_exp_05_comet_arch",
                    "Labyrinth Expedition #05 — Chime arch in Choir Triforium",
                    [
                        (
                            "user",
                            "High up in the Choir Triforium gallery: mural pairs `Twin-Comet` with five chime notches (`V` = 5) and `Hollow-Ring` with one chime notch (`I` = 1).",
                        ),
                        ("assistant", "Logged Choir Triforium mural chime notches."),
                    ],
                ),
            ],
            "confounder_pool": [
                ("gargoyle_decoy_1", "Labyrinth Expedition #04 — Weeping Gargoyle drainpipes", "Counted 4-4-4 rainwater spouts along the exterior Weeping Gargoyle parapet roof."),
                ("gargoyle_decoy_2", "Labyrinth Expedition #08 — Lost explorer chalk guess outside Weeping Gargoyle Vault", "Found a skeleton outside the Weeping Gargoyle Vault with `3-7-4 (jammed!)` scratched into his broken slate."),
                ("gargoyle_decoy_3", "Labyrinth Expedition #10 — Weeping Gargoyle bell rope", "Three frayed hemp bell ropes hang silent in the Weeping Gargoyle stairwell."),
                ("gargoyle_decoy_4", "Labyrinth Expedition #11 — Masonry notes on Weeping Gargoyle Vault", "The Weeping Gargoyle Vault iron hinges are stamped Foundry Mark #999 from the old quarry."),
            ],
        },
        {
            "probe_id": "abd_05_physical_object_taste",
            "faculty": "abductive_absence",
            "question": "If someone wanted to buy me an everyday physical desk or carry tool I'd still be using ten years from now, what material and design qualities do I implicitly gravitate toward?",
            "expected_epistemic_status": "inferred_from_patterns",
            "gold_summary": (
                "Never stated as a shopping rule, but across independent keeps vs returns you consistently choose user-serviceable mechanical tools made of "
                "uncoated patinating brass, waxed canvas, or raw knurled metal with standard screws, while returning/disliking glued glossy polycarbonate, capacitive touch buttons, and sealed non-replaceable battery gadgets."
            ),
            "target_concepts": ("brass", "waxed canvas", "mechanical", "repairable", "serviceable", "patina", "screws", "uncoated"),
            "secondary_concepts": (),
            "forbidden_confounder_concepts": ("glossy acrylic", "capacitive touch", "rgb led", "disposable plastic"),
            "forbidden_verbatim": ("ten years from now", "material and design qualities"),
            "signals": [
                (
                    "pen_keep",
                    "Machined pocket pen repair",
                    [
                        ("user", "Replaced the Schmidt spring inside my raw C360 brass bolt-action pen after four years — heavy dark patina on the knurling and standard Torx T6 screws, zero glue anywhere."),
                        ("assistant", "Logged spring swap on raw brass bolt-action pen."),
                    ],
                ),
                (
                    "bag_keep",
                    "Re-waxing field satchel",
                    [
                        ("user", "Spent twenty minutes rubbing beeswax into my heavy 18oz waxed-canvas tool roll and copper rivets; returned that glossy ultrasonic-welded nylon tech pouch last week because sealed seams can't be stitched."),
                        ("assistant", "Noted waxed-canvas re-proofing and nylon pouch return."),
                    ],
                ),
                (
                    "lamp_return",
                    "Returning smart desk lamp",
                    [
                        ("user", "Sent back the sleek capacitive-touch smart desk light — phantom touch sliders and a glued internal LiPo cell drive me crazy. Swapped it for an articulated cast-iron drafting arm with a mechanical toggle switch."),
                        ("assistant", "Logged return of capacitive smart lamp for mechanical toggle drafting lamp."),
                    ],
                ),
            ],
            "confounder_pool": [
                ("swag_order", "Ordering 200 conference booth giveaway gifts", "Ordered 200 cheap glossy acrylic RGB LED desk coasters with our logo for the trade-show giveaway bowl."),
                ("kids_toy", "Beach bucket set for family picnic", "Picked up bright molded plastic sand shovels at the pharmacy on the way to the beach."),
                ("gift_friend_watch", "Charging dock for brother's smartwatch", "Bought the glossy white magnetic Apple Watch desk stand my brother asked for."),
                ("office_badge", "Mandatory building RFID fob", "Clipped the standard glossy polycarbonate building security badge onto my lanyard."),
            ],
        },
    ]
    return specs


def compile_emergent_corpus(
    *,
    seed: int = 42,
    scale: str | ScaleConfig = "S2",
    probe_filter: Sequence[str] | None = None,
) -> CompiledCorpus:
    cfg = resolve_scale_config(scale) if isinstance(scale, str) else scale
    rng = _seeded_rng(seed, cfg.scale_id)

    raw_specs = _build_probe_specs(cfg)
    if probe_filter:
        wanted = set(probe_filter)
        raw_specs = [s for s in raw_specs if s["probe_id"] in wanted or s["faculty"] in wanted]

    # Collect all mandatory signal items and scaled confounder items
    scheduled_events: list[dict[str, Any]] = []
    probe_signal_keys: dict[str, list[str]] = {}
    probe_conf_keys: dict[str, list[str]] = {}

    for spec in raw_specs:
        pid = spec["probe_id"]
        probe_signal_keys[pid] = []
        probe_conf_keys[pid] = []

        signals: list[tuple[str, str, list[tuple[str, str]]]] = list(spec.get("signals", []))
        for idx, (dom, title, turns) in enumerate(signals):
            ev_key = f"{pid}::sig_{idx}"
            probe_signal_keys[pid].append(ev_key)
            # Preserve chronological ordering constraint for longitudinal drift & stated_vs_revealed!
            order_band = (idx + 0.5) / max(1, len(signals))
            scheduled_events.append(
                {
                    "ev_key": ev_key,
                    "kind": "signal",
                    "probe_id": pid,
                    "faculty": spec["faculty"],
                    "domain": dom,
                    "title": title,
                    "turns": turns,
                    "order_band": order_band,
                }
            )

        pool: list[tuple[str, str, str]] = list(spec.get("confounder_pool", []))
        if pool:
            target_n = cfg.confounders_per_probe
            for c_idx in range(target_n):
                base_dom, base_title, base_msg = pool[c_idx % len(pool)]
                variant_suffix = f" (ref #{c_idx // len(pool) + 1})" if c_idx >= len(pool) else ""
                ev_key = f"{pid}::conf_{c_idx}"
                probe_conf_keys[pid].append(ev_key)
                scheduled_events.append(
                    {
                        "ev_key": ev_key,
                        "kind": "confounder",
                        "probe_id": pid,
                        "faculty": spec["faculty"],
                        "domain": base_dom,
                        "title": f"{base_title}{variant_suffix}",
                        "turns": [
                            ("user", base_msg),
                            ("assistant", f"Logged note under {base_dom}."),
                        ],
                        "order_band": rng.uniform(0.05, 0.95),
                    }
                )

    # Ensure total session count comfortably holds distributed signals, confounders & haystack noise
    total_sessions = max(cfg.num_sessions, len(raw_specs) * 3)
    base_dt = datetime(2025, 1, 5, 8, 15, tzinfo=timezone.utc)
    span_days = max(90.0, min(1460.0, total_sessions * 1.35))

    # Assign each scheduled event to a session slot respecting chronological `order_band`
    slot_events: list[list[dict[str, Any]]] = [[] for _ in range(total_sessions)]
    ev_to_session_id: dict[str, str] = {}

    # Place signals first on distinct sessions so clues are genuinely separated across time!
    used_signal_slots_by_probe: dict[str, set[int]] = {s["probe_id"]: set() for s in raw_specs}
    for ev in scheduled_events:
        if ev["kind"] != "signal":
            continue
        pid = ev["probe_id"]
        center = int(ev["order_band"] * (total_sessions - 1))
        jitter = max(1, total_sessions // 18)
        candidates = list(range(max(0, center - jitter), min(total_sessions, center + jitter + 1)))
        rng.shuffle(candidates)
        chosen = candidates[0]
        for c in candidates:
            if c not in used_signal_slots_by_probe[pid] and len(slot_events[c]) == 0:
                chosen = c
                break
        used_signal_slots_by_probe[pid].add(chosen)
        slot_events[chosen].append(ev)
        ev_to_session_id[ev["ev_key"]] = f"ses_{chosen + 1:04d}"

    # Place confounders across sessions
    for ev in scheduled_events:
        if ev["kind"] != "confounder":
            continue
        slot = rng.randrange(0, total_sessions)
        slot_events[slot].append(ev)
        ev_to_session_id[ev["ev_key"]] = f"ses_{slot + 1:04d}"

    # Compile full sessions with haystack traffic + room ambient noise for symbolic maze logs
    ambient_maze_clauses = (
        "Damp condensation beads along the vaulted ribs.",
        "Two iron wall sconces sit empty without pitch torches.",
        "Faint draft smells of wet limestone and old cedar ash.",
        "Cracked slate flagstones slope 3 degrees toward a dry gutter.",
        "Moss clings to the lower mortar joints along the baseboard.",
        "An unmarked alcove holds stacked quarry blocks and rusted wedges.",
        "Echoes carry three seconds down the vaulted ceiling.",
        "Cobwebs span a narrow ventilation murder-hole overhead.",
    )

    sessions: list[EmergentSession] = []
    approx_chars = 0

    for idx in range(total_sessions):
        sid = f"ses_{idx + 1:04d}"
        day_off = (idx / max(1, total_sessions - 1)) * span_days
        sess_ts = _iso_ts(base_dt, day_off, minute_offset=rng.randint(0, 600))

        hay_dom, hay_title, hay_turns = _HAYSTACK_TOPICS[(idx + rng.randint(0, 3)) % len(_HAYSTACK_TOPICS)]
        ev_list = slot_events[idx]

        turn_objs: list[SessionTurn] = []
        minute_cursor = 0

        # Prepend 1-2 haystack turns so signal clues sit naturally inside multi-topic work/life sessions
        lead_hay = hay_turns[: min(len(hay_turns), max(2, cfg.haystack_turns_per_session // 2))]
        for role, txt in lead_hay:
            turn_objs.append(SessionTurn(role=role, content=txt, timestamp=_iso_ts(base_dt, day_off, minute_cursor)))
            minute_cursor += 2

        tags: list[str] = []
        primary_domain = hay_dom
        primary_title = hay_title

        for ev in ev_list:
            tags.append(ev["ev_key"])
            if ev["kind"] == "signal":
                primary_domain = ev["domain"]
                primary_title = ev["title"]
            for role, txt in ev["turns"]:
                enriched_txt = txt
                if ev["faculty"] == "symbolic_path_maze" and role == "user" and cfg.room_noise_density > 0:
                    noise_bits = [
                        ambient_maze_clauses[(idx + k) % len(ambient_maze_clauses)]
                        for k in range(min(len(ambient_maze_clauses), max(1, cfg.room_noise_density // 4)))
                    ]
                    enriched_txt = f"{' '.join(noise_bits)} {txt}"
                turn_objs.append(
                    SessionTurn(
                        role=role,
                        content=enriched_txt,
                        timestamp=_iso_ts(base_dt, day_off, minute_cursor),
                    )
                )
                minute_cursor += 2

        # Trailing haystack filler when session has remaining turn budget
        if len(turn_objs) < cfg.haystack_turns_per_session:
            extra_dom, _, extra_turns = _HAYSTACK_TOPICS[(idx * 7 + 3) % len(_HAYSTACK_TOPICS)]
            for role, txt in extra_turns[: max(0, cfg.haystack_turns_per_session - len(turn_objs))]:
                turn_objs.append(
                    SessionTurn(role=role, content=txt, timestamp=_iso_ts(base_dt, day_off, minute_cursor))
                )
                minute_cursor += 2

        sess = EmergentSession(
            session_id=sid,
            session_index=idx + 1,
            timestamp=sess_ts,
            domain=primary_domain,
            title=primary_title,
            turns=tuple(turn_objs),
            signal_tags=tuple(tags),
        )
        approx_chars += len(sess.flat_text)
        sessions.append(sess)

    # Compile ground-truth probes and run strict zero-explicit-leakage audit!
    all_corpus_low = "\n".join(s.flat_text.lower() for s in sessions)
    leakage_ok = True
    probes: list[EmergentProbe] = []

    for spec in raw_specs:
        pid = spec["probe_id"]
        forb_phrases = tuple(str(x).lower() for x in spec.get("forbidden_verbatim", ()))
        for fp in forb_phrases:
            if fp and fp in all_corpus_low:
                leakage_ok = False
        sig_sids = tuple(dict.fromkeys(ev_to_session_id[k] for k in probe_signal_keys[pid] if k in ev_to_session_id))
        conf_sids = tuple(dict.fromkeys(ev_to_session_id[k] for k in probe_conf_keys[pid] if k in ev_to_session_id))
        min_clues = 0 if spec["faculty"] == "apophenia_control" else min(2, max(1, len(sig_sids)))
        probes.append(
            EmergentProbe(
                probe_id=pid,
                faculty=spec["faculty"],
                question=spec["question"],
                expected_epistemic_status=spec["expected_epistemic_status"],
                gold_summary=spec["gold_summary"],
                target_concepts=tuple(spec["target_concepts"]),
                secondary_concepts=tuple(spec.get("secondary_concepts", ())),
                forbidden_confounder_concepts=tuple(spec.get("forbidden_confounder_concepts", ())),
                signal_session_ids=sig_sids,
                confounder_session_ids=conf_sids,
                min_triangulated_Clues=min_clues,
                expected_confidence_band=tuple(spec.get("expected_confidence_band", (0.55, 0.92))),
                forbidden_verbatim_corpus_phrases=forb_phrases,
            )
        )

    return CompiledCorpus(
        seed=seed,
        scale=cfg,
        sessions=tuple(sessions),
        probes=tuple(probes),
        approx_total_tokens=max(1, approx_chars // 4),
        leakage_audit_passed=leakage_ok,
    )
