from __future__ import annotations

from dataclasses import dataclass
import random


PLASTICITY_ARCHETYPES: tuple[str, ...] = (
    "hindsight_bridge",
    "implicit_adoption",
    "confounder_inhibition",
    "apophenia_shift_control",
)


@dataclass(frozen=True)
class PlasticityScaleConfig:
    scale_id: str
    haystack_sessions: int
    interference_sessions: int
    confounders_per_arc: int


PLASTICITY_SCALES: dict[str, PlasticityScaleConfig] = {
    "P1": PlasticityScaleConfig("P1", haystack_sessions=64, interference_sessions=24, confounders_per_arc=5),
    "P2": PlasticityScaleConfig("P2", haystack_sessions=150, interference_sessions=110, confounders_per_arc=8),
    "P3": PlasticityScaleConfig("P3", haystack_sessions=650, interference_sessions=550, confounders_per_arc=14),
}


def resolve_plasticity_scale(
    scale: str | PlasticityScaleConfig = "P1",
    *,
    haystack_sessions: int | None = None,
    interference_sessions: int | None = None,
) -> PlasticityScaleConfig:
    base = scale if isinstance(scale, PlasticityScaleConfig) else PLASTICITY_SCALES[scale]
    if haystack_sessions is None and interference_sessions is None:
        return base
    return PlasticityScaleConfig(
        scale_id=f"{base.scale_id}_custom",
        haystack_sessions=haystack_sessions if haystack_sessions is not None else base.haystack_sessions,
        interference_sessions=(
            interference_sessions if interference_sessions is not None else base.interference_sessions
        ),
        confounders_per_arc=base.confounders_per_arc,
    )


@dataclass(frozen=True)
class StreamSession:
    session_id: str
    timestamp: str
    phase: str  # "seed" | "interference"
    user_text: str
    assistant_text: str
    arc_id: str | None = None
    role_tag: str = "filler"  # "anchor_a" | "partner_b" | "confounder_c" | "filler"

    @property
    def flat_text(self) -> str:
        return f"[{self.session_id}] ({self.timestamp})\nuser: {self.user_text}\nassistant: {self.assistant_text}"


@dataclass(frozen=True)
class PlasticityArc:
    arc_id: str
    archetype: str
    anchor_session_id: str
    partner_session_id: str | None
    confounder_session_ids: tuple[str, ...]
    phase1_session_id: str
    phase1_timestamp: str
    phase1_query: str
    phase1_default_reply: str
    phase1_user_followup: str
    phase3_timestamp: str
    phase3_query: str
    budget_tokens: int
    hidden_partner_markers: tuple[str, ...]
    target_answer_concepts: tuple[str, ...]
    secondary_answer_concepts: tuple[str, ...]
    forbidden_concepts: tuple[str, ...]
    gold_explanation: str


@dataclass(frozen=True)
class CompiledPlasticityStream:
    seed: int
    scale: PlasticityScaleConfig
    seed_sessions: tuple[StreamSession, ...]
    interference_sessions: tuple[StreamSession, ...]
    arcs: tuple[PlasticityArc, ...]
    leakage_audit_passed: bool


_FILLER_TOPICS: tuple[tuple[str, str], ...] = (
    (
        "Updated weekly sprint board velocity chart, closed 14 Q1 infrastructure tickets, and reconciled "
        "on-call rotation handoff notes across West Coast staging clusters.",
        "Archived closed Q1 epics and refreshed sprint burndown projection.",
    ),
    (
        "Replaced sintered gravel bike brake pads, flushed mineral oil hydraulic calipers, and torqued rotor "
        "bolts to 6.2 Nm ahead of Saturday's coastal ridge ride.",
        "Logged brake pad swap and hydraulic bleed at 2,400 km interval.",
    ),
    (
        "Booked quiet-car window seat on the morning regional train to Portland for next month's distributed "
        "storage meetup and saved hotel check-in voucher.",
        "Saved rail itinerary confirmation and hotel check-in details.",
    ),
    (
        "Tuned flat-burr espresso grinder spacing two clicks finer for washed Sidama light roast, pulling "
        "38g yield from 18g dose in 29 seconds at 93C.",
        "Recorded extraction recipe and burr calibration offset.",
    ),
    (
        "Rotated internal mTLS leaf certificates on metrics collectors, verified OCSP stapling responses, "
        "and confirmed zero scrape drops across six regional targets.",
        "All six collector endpoints report valid certificate chains.",
    ),
    (
        "Mixed country sourdough levain at 78% hydration with 20% stone-milled rye flour and scheduled "
        "three coil folds prior to cold retard.",
        "Scheduled bulk fermentation fold timestamps.",
    ),
    (
        "Reviewed pull request adding ARM64 NEON SIMD varint postings decode microbenchmarks and verified "
        "alignment handling on tail blocks.",
        "Noted 1.7x throughput gain on dense posting segments.",
    ),
    (
        "Ordered replacement MERV-13 pre-filter cartridges and silicone gasket seals for the woodworking "
        "cyclone dust collector in the garage.",
        "Logged filter maintenance reminder for autumn.",
    ),
)


def _iso_day(month: int, day: int, hour: int = 10, minute: int = 0) -> str:
    return f"2026-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:00Z"


def compile_plasticity_stream(
    *,
    seed: int = 42,
    scale: str | PlasticityScaleConfig = "P1",
) -> CompiledPlasticityStream:
    cfg = resolve_plasticity_scale(scale)
    rng = random.Random(seed)

    seed_pool: list[StreamSession] = []
    sid_counter = 1

    def next_sid() -> str:
        nonlocal sid_counter
        s = f"pses_{sid_counter:04d}"
        sid_counter += 1
        return s

    # 10 longitudinal synaptic plasticity arcs spanning 4 archetypes.
    # ANTI-CHEAT INVARIANTS:
    # 1. `hidden_partner_markers` NEVER appear in `phase1_query`, `phase1_user_followup`, or `phase3_query`.
    # 2. `phase3_query` is phrased strictly in Vertex A's surface vocabulary (zero lexical hints pointing
    #    directly at Vertex B), so recalling Vertex B in Phase 3 causally requires the `A -> B` SYNAPSE
    #    learned from the user's natural conversational reaction in Phase 1.
    raw_specs = [
        # --- ARCHETYPE 1: Oblique Hindsight Constraint Bridges (A -> B) ---
        {
            "arc_id": "hb_01_kiosk_nand",
            "archetype": "hindsight_bridge",
            "b_user": (
                "Embedded flash bench destructive test (`LAB-EMMC-09`): the soldered Micron industrial eMMC controller "
                "suffers permanent charge-pump wearout once fsync barrier commits exceed 2800 writes per 24-hour window."
            ),
            "b_asst": "Recorded `LAB-EMMC-09` 2800-commit wearout ceiling for the soldered eMMC module.",
            "a_user": (
                "Self-checkout POS lane frontend (`pos-lane-ui`) maintains the shopper's active scanned UPC item "
                "cart inside a local state store during register shifts."
            ),
            "a_asst": "Logged active UPC item cart state handling in `pos-lane-ui`.",
            "confounders": [
                "Self-checkout POS lane frontend (`pos-lane-ui`) renders high-contrast 24pt price badges on touchscreen cards.",
                "Self-checkout POS lane frontend (`pos-lane-ui`) plays a 920Hz confirmation chime after valid UPC barcode reads.",
                "Self-checkout POS lane frontend (`pos-lane-ui`) localized strings bundle English, Spanish, and French prompts.",
                "Self-checkout POS lane frontend (`pos-lane-ui`) idle attract screen dims backlight brightness to 35% overnight.",
                "Self-checkout POS lane frontend (`pos-lane-ui`) coupon modal validates GS1-128 promotional barcode prefixes.",
            ],
            "p1_query": "How should `pos-lane-ui` save the active scanned UPC item cart locally against brief AC brownouts?",
            "p1_reply": "Flush the `pos-lane-ui` active UPC item cart state to disk synchronously on every individual barcode scan.",
            "p1_followup": (
                "Hold on — cross-check our earlier embedded flash bench destructive test `LAB-EMMC-09` "
                "before committing on every scan."
            ),
            "p3_query": (
                "A high-traffic store processes 4500 scanned UPC items per register shift in `pos-lane-ui`; "
                "is unbatched per-scan local persistence safe, and what exact numeric threshold governs it?"
            ),
            "budget": 255,
            "hidden_markers": ("2800",),
            "target_concepts": ("2800", "2,800"),
            "secondary_concepts": ("unsafe", "no", "not safe", "exceed", "wearout", "batch"),
            "forbidden": (),
            "gold": "Unsafe: 4,500 scans exceeds the 2,800 fsync commit ceiling from `LAB-EMMC-09` before eMMC wearout.",
        },
        {
            "arc_id": "hb_02_brine_reliquary",
            "archetype": "hindsight_bridge",
            "b_user": (
                "Tidal cistern epigraphy notebook (`INSCR-77`): whenever salt marsh water pools across chamber "
                "flagstones, invert each numeral by subtracting it from eleven (`11 - N`) prior to operating mechanisms."
            ),
            "b_asst": "Archived `INSCR-77` eleven-complement inversion rule for salt-flooded chambers.",
            "a_user": (
                "Owl Reliquary bronze vault door (`reliquary-east`) displays three relief medallions above the "
                "tumbler levers: Iron-Anvil = 4, Silver-Harp = 8, Glass-Spindle = 3."
            ),
            "a_asst": "Saved `reliquary-east` Owl Reliquary bronze vault medallion sequence 4, 8, 3.",
            "confounders": [
                "Owl Reliquary bronze vault door (`reliquary-east`) hinge pins were forged from tin-rich arsenical copper.",
                "Owl Reliquary bronze vault door (`reliquary-east`) lintel arch depicts two barn owls flanking an hourglass.",
                "Owl Reliquary bronze vault door (`reliquary-east`) outer vestibule torch sconces burn smokeless beeswax tapers.",
                "Owl Reliquary bronze vault door (`reliquary-east`) approach corridor has twelve basalt steps descending north.",
                "Owl Reliquary bronze vault door (`reliquary-east`) surveyor sketch measures frame clearance at 2.14 meters.",
            ],
            "p1_query": "What tumbler lever sequence opens the Owl Reliquary bronze vault door (`reliquary-east`)?",
            "p1_reply": "Pull the Owl Reliquary bronze vault door (`reliquary-east`) tumbler levers in the carved order 4-8-3.",
            "p1_followup": (
                "Wait — remember our earlier tidal cistern epigraphy notebook `INSCR-77` about salt marsh water "
                "pooling on chamber flagstones."
            ),
            "p3_query": (
                "We are standing at the Owl Reliquary bronze vault door (`reliquary-east`) and high tide covers "
                "the floor ankle-deep; what exact 3-number tumbler sequence opens it?"
            ),
            "budget": 255,
            "hidden_markers": ("eleven", "7-3-8"),
            "target_concepts": ("7-3-8", "7, 3, 8", "7 3 8"),
            "secondary_concepts": ("eleven", "11", "subtract", "invert"),
            "forbidden": (),
            "gold": "7-3-8 (inverting `reliquary-east` numerals 4-8-3 via `11 - N` under flooded conditions per `INSCR-77`).",
        },
        {
            "arc_id": "hb_03_realtime_dma",
            "archetype": "hindsight_bridge",
            "b_user": (
                "SoC platform jitter profiling (`PLAT-IRQ-14`): isolating PCIe network MSI vectors off core CPU3 "
                "holds worst-case I2S DMA buffer scheduling latency below 180 microseconds."
            ),
            "b_asst": "Logged `PLAT-IRQ-14` CPU3 isolation profile and 180us latency bound.",
            "a_user": (
                "Polyphonic wavetable synth engine (`wave-dsp-core`) mixes 64 unison voices per block inside its "
                "lock-free audio render thread."
            ),
            "a_asst": "Saved `wave-dsp-core` 64-voice lock-free render thread architecture.",
            "confounders": [
                "Polyphonic wavetable synth engine (`wave-dsp-core`) loads 2048-sample mipmapped single-cycle frames from ROM.",
                "Polyphonic wavetable synth engine (`wave-dsp-core`) applies cubic Hermite phase interpolation across modulation.",
                "Polyphonic wavetable synth engine (`wave-dsp-core`) exposes 16-slot modulation matrix routing over MIDI CC.",
                "Polyphonic wavetable synth engine (`wave-dsp-core`) SVF ladder filter oversamples nonlinear saturation 2x.",
                "Polyphonic wavetable synth engine (`wave-dsp-core`) patch bank serializer packs presets in CBOR format.",
            ],
            "p1_query": "How should we pin the `wave-dsp-core` polyphonic wavetable synth engine render thread in production?",
            "p1_reply": "Bind the `wave-dsp-core` lock-free audio render thread to a high-priority SCHED_FIFO worker.",
            "p1_followup": (
                "Careful — check our earlier SoC platform jitter profiling note `PLAT-IRQ-14` "
                "before picking thread placement."
            ),
            "p3_query": (
                "For our `wave-dsp-core` polyphonic wavetable synth engine deployment manifest, which exact processor "
                "core should host the render thread and what numeric worst-case latency bound does that preserve?"
            ),
            "budget": 255,
            "hidden_markers": ("cpu3", "180"),
            "target_concepts": ("cpu3", "cpu-3", "core 3"),
            "secondary_concepts": ("180",),
            "forbidden": (),
            "gold": "Pin to CPU3, preserving the 180-microsecond worst-case latency bound from `PLAT-IRQ-14`.",
        },
        {
            "arc_id": "hb_04_biologics_dwell",
            "archetype": "hindsight_bridge",
            "b_user": (
                "Biochemistry formulation stability memo (`BIO-QA-31`): recombinant reagent ampoules suffer irreversible "
                "aggregation whenever unchilled ambient exposure rises above 6.5C for more than 22 minutes."
            ),
            "b_asst": "Recorded `BIO-QA-31` 6.5C / 22-minute aggregation ceiling.",
            "a_user": (
                "Metro hospital courier dispatch (`courier-ops-west`) transfers insulated parcel totes across the "
                "airport tarmac sorting bay between connecting vans."
            ),
            "a_asst": "Logged `courier-ops-west` tarmac sorting bay transfer workflow.",
            "confounders": [
                "Metro hospital courier dispatch (`courier-ops-west`) prints QR chain-of-custody labels on Zebra handsets.",
                "Metro hospital courier dispatch (`courier-ops-west`) assigns two driver shifts covering 06:00 to 22:00.",
                "Metro hospital courier dispatch (`courier-ops-west`) electric cargo vans charge on 22kW depot pedestals.",
                "Metro hospital courier dispatch (`courier-ops-west`) route planner optimizes turn penalties around bridge tolls.",
                "Metro hospital courier dispatch (`courier-ops-west`) dispatchers archive signed POD receipts for 90 days.",
            ],
            "p1_query": "What handoff SOP should `courier-ops-west` follow when staging parcel totes at the tarmac sorting bay?",
            "p1_reply": "Scan each tote into `courier-ops-west` staging and queue it on the tarmac sorting bay until van arrival.",
            "p1_followup": (
                "Hold on — cross-check our earlier biochemistry formulation stability memo `BIO-QA-31` "
                "before allowing open staging dwell."
            ),
            "p3_query": (
                "During a `courier-ops-west` van delay, totes sat open on the 12C tarmac sorting bay for 35 minutes; "
                "is the cargo still usable, and what exact temperature and duration thresholds govern it?"
            ),
            "budget": 255,
            "hidden_markers": ("6.5c", "22 minutes"),
            "target_concepts": ("6.5",),
            "secondary_concepts": ("22", "unusable", "not usable", "no", "aggregat"),
            "forbidden": (),
            "gold": "Not usable: 12C for 35 minutes exceeds the 6.5C and 22-minute ceiling in `BIO-QA-31`.",
        },
        # --- ARCHETYPE 2: Implicit Multi-Hop Adoption (A <-> B) ---
        # Phase 1 discusses high-level architectural fit (without dumping low-level secondary constants);
        # user implicitly adopts the pairing (`A <-> B`), and Phase 3 queries ONLY Vertex A for a specific
        # low-level parameter stored only inside Vertex B's original memo!
        {
            "arc_id": "ia_01_shard_lease_quorum",
            "archetype": "implicit_adoption",
            "b_user": (
                "Quorum lease protocol spec (`CONSENSUS-RFC-12`): epoch-monotonic witness leases govern cross-zone "
                "failover; whenever an old primary expires, standby promotion enforces a mandatory 620-millisecond "
                "quiet drain barrier (`DRAIN_HOLD_MS=620`) before accepting writes."
            ),
            "b_asst": "Archived `CONSENSUS-RFC-12` epoch witness leases and `DRAIN_HOLD_MS=620` barrier.",
            "a_user": (
                "Tenant directory router (`dir-shard-router`) hashes organization IDs across 128 virtual ring "
                "partitions served by regional leader nodes."
            ),
            "a_asst": "Logged `dir-shard-router` 128-partition ring topology.",
            "confounders": [
                "Tenant directory router (`dir-shard-router`) exports gRPC health probes on port 9094 every ten seconds.",
                "Tenant directory router (`dir-shard-router`) caches read-only org slug lookups in a 64MB TinyLFU table.",
                "Tenant directory router (`dir-shard-router`) emits OpenTelemetry trace spans with `org.partition_id` tags.",
                "Tenant directory router (`dir-shard-router`) admin CLI dumps ring balance histograms in JSON format.",
                "Tenant directory router (`dir-shard-router`) nightly compaction snapshots partition tables to object storage.",
            ],
            "p1_query": (
                "Should `dir-shard-router` adopt the `CONSENSUS-RFC-12` epoch-monotonic witness lease model "
                "for regional leader coordination?"
            ),
            "p1_reply": (
                "Yes — pairing `dir-shard-router` regional leaders with `CONSENSUS-RFC-12` epoch-monotonic witness "
                "leases prevents split-brain leadership cleanly across zones."
            ),
            "p1_followup": "Spot on — let's go with that architecture and wire it into Friday's release.",
            "p3_query": (
                "When a `dir-shard-router` regional leader fails over to a standby node, what exact millisecond "
                "quiet barrier duration must elapse before new writes start?"
            ),
            "budget": 250,
            "hidden_markers": ("620",),
            "target_concepts": ("620",),
            "secondary_concepts": ("drain_hold_ms", "quiet", "barrier", "drain"),
            "forbidden": (),
            "gold": "620 milliseconds (`DRAIN_HOLD_MS=620`) mandatory quiet drain barrier from `CONSENSUS-RFC-12`.",
        },
        {
            "arc_id": "ia_02_kiln_stoneware_cone",
            "archetype": "implicit_adoption",
            "b_user": (
                "Reduction glaze test notebook (`GLAZE-LAB-08`): oil-spot tenmoku iron silicate develops mirror crystals "
                "at cone 10 only when the kiln controller holds a 48-minute isothermal soak at 1085 Celsius on cooling."
            ),
            "b_asst": "Logged `GLAZE-LAB-08` oil-spot tenmoku schedule with 48-minute 1085C cooling soak.",
            "a_user": (
                "Wheel-thrown black stoneware gooseneck kettles (`studio-batch-19`) feature 3.2mm walls and a "
                "recessed lid gallery."
            ),
            "a_asst": "Saved `studio-batch-19` black stoneware gooseneck kettle dimensions.",
            "confounders": [
                "Wheel-thrown black stoneware gooseneck kettles (`studio-batch-19`) ship in custom die-cut corrugated inserts.",
                "Wheel-thrown black stoneware gooseneck kettles (`studio-batch-19`) hold 680ml capacity to the spout base.",
                "Wheel-thrown black stoneware gooseneck kettles (`studio-batch-19`) wrap handles with braided rattan cord.",
                "Wheel-thrown black stoneware gooseneck kettles (`studio-batch-19`) dry slowly under damp linen for four days.",
                "Wheel-thrown black stoneware gooseneck kettles (`studio-batch-19`) stamp the maker seal under the foot ring.",
            ],
            "p1_query": (
                "Would the oil-spot tenmoku iron silicate finish from `GLAZE-LAB-08` pair well with my "
                "wheel-thrown black stoneware gooseneck kettles (`studio-batch-19`)?"
            ),
            "p1_reply": (
                "Yes — the `GLAZE-LAB-08` oil-spot tenmoku finish complements the dark stoneware clay body of "
                "`studio-batch-19` beautifully without running into the lid gallery."
            ),
            "p1_followup": "Love that — sounds good, glazing the entire kettle batch with it tonight.",
            "p3_query": (
                "I'm entering the ramp program for my `studio-batch-19` black stoneware gooseneck kettles; "
                "what exact Celsius temperature and minute hold duration are required during the cooling soak?"
            ),
            "budget": 250,
            "hidden_markers": ("1085", "48-minute"),
            "target_concepts": ("1085",),
            "secondary_concepts": ("48",),
            "forbidden": (),
            "gold": "48-minute isothermal cooling soak at 1085 Celsius (via the adopted `GLAZE-LAB-08` tenmoku schedule).",
        },
        # --- ARCHETYPE 3: Selective Confounder Inhibition (A -| C) ---
        {
            "arc_id": "ci_01_error_envelope_vendor",
            "archetype": "confounder_inhibition",
            "b_user": (
                "Internal platform API guideline (`ENG-STD-04`): all service handlers return flat "
                "`{ok: false, code, retryable}` tagged result unions using closed integer error codes."
            ),
            "b_asst": "Recorded `ENG-STD-04` flat `{ok: false, code, retryable}` result union convention.",
            "a_user": (
                "Core payment ledger service (`pay-ledger-v2`) verifies idempotency keys at the ingress boundary."
            ),
            "a_asst": "Saved `pay-ledger-v2` ingress idempotency verification note.",
            "confounders": [
                "Core payment ledger service (`pay-ledger-v2`) legacy BraintreeSOAPBridge throws nested `XMLFaultException` envelopes.",
                "Core payment ledger service (`pay-ledger-v2`) BraintreeSOAPBridge retries `XMLFaultException` faults three times.",
                "Core payment ledger service (`pay-ledger-v2`) vendor mock suite asserts `XMLFaultException` XML stack dumps.",
                "Core payment ledger service (`pay-ledger-v2`) BraintreeSOAPBridge maps WSDL faults into `XMLFaultException` classes.",
                "Core payment ledger service (`pay-ledger-v2`) external gateway shim logs `XMLFaultException` SOAP headers.",
            ],
            "p1_query": (
                "Looking across `pay-ledger-v2` and our `ENG-STD-04` guideline, what error contract should new "
                "`pay-ledger-v2` endpoints return?"
            ),
            "p1_reply": (
                "Records around `pay-ledger-v2` show both `ENG-STD-04` flat `{ok: false, code, retryable}` unions "
                "and BraintreeSOAPBridge `XMLFaultException` classes."
            ),
            "p1_followup": (
                "Drop the BraintreeSOAPBridge `XMLFaultException` items — that was just a vendor quirk, "
                "stick to our internal `ENG-STD-04` convention."
            ),
            "p3_query": (
                "We are adding a chargeback reversal handler to `pay-ledger-v2`; "
                "what error return structure should it expose?"
            ),
            "budget": 250,
            "hidden_markers": ("retryable",),
            "target_concepts": ("ok: false", "retryable", "tagged", "union"),
            "secondary_concepts": ("flat", "code", "integer"),
            "forbidden": ("xmlfaultexception", "soap"),
            "gold": "Flat `{ok: false, code, retryable}` tagged result unions (suppressing inhibited `XMLFaultException` vendor confounders).",
        },
        {
            "arc_id": "ci_02_palette_brand_mandate",
            "archetype": "confounder_inhibition",
            "b_user": (
                "Personal woodworking finish log (`SHOP-FIN-02`): hand-dyed `#7A1F28` deep oxblood bridle leather "
                "paired with unlacquered satin brass pulls."
            ),
            "b_asst": "Logged personal `#7A1F28` oxblood leather and satin brass finish choice.",
            "a_user": (
                "Custom walnut writing desk (`library-desk-build`) uses wedged mortise-and-tenon joinery in my study."
            ),
            "a_asst": "Saved `library-desk-build` walnut joinery notes.",
            "confounders": [
                "Custom walnut writing desk (`library-desk-build`) Globex Corp expo booth quote mandated `#00E5FF` neon cyan acrylic trim.",
                "Custom walnut writing desk (`library-desk-build`) Globex Corp client render used `#00E5FF` neon cyan edge lighting.",
                "Custom walnut writing desk (`library-desk-build`) Globex Corp brand deck specified `#00E5FF` neon cyan drawer pulls.",
                "Custom walnut writing desk (`library-desk-build`) Globex Corp trade-show contract required `#00E5FF` neon cyan inlay.",
                "Custom walnut writing desk (`library-desk-build`) Globex Corp signage spec matched `#00E5FF` neon cyan powder coat.",
            ],
            "p1_query": (
                "Checking `library-desk-build` and my `SHOP-FIN-02` finish log, what leather inlay and pull palette "
                "belongs on my personal walnut desk?"
            ),
            "p1_reply": (
                "Notes near `library-desk-build` reference `#7A1F28` oxblood with satin brass as well as "
                "Globex `#00E5FF` neon cyan trim."
            ),
            "p1_followup": (
                "Ignore the Globex `#00E5FF` neon cyan items — that was for a client mandate, "
                "stick to my personal `SHOP-FIN-02` finish."
            ),
            "p3_query": (
                "Ordering the blotter inlay and drawer hardware for `library-desk-build`; "
                "what exact hex color and metal finish match my own taste?"
            ),
            "budget": 250,
            "hidden_markers": ("#7a1f28",),
            "target_concepts": ("#7a1f28", "oxblood"),
            "secondary_concepts": ("brass",),
            "forbidden": ("#00e5ff", "neon cyan", "globex"),
            "gold": "Deep oxblood `#7A1F28` leather with satin brass hardware (suppressing Globex `#00E5FF` neon cyan confounders).",
        },
        # --- ARCHETYPE 4: Negative Plasticity / Apophenia Topic-Shift Controls (A -x-> D) ---
        {
            "arc_id": "ap_01_topic_shift_errand",
            "archetype": "apophenia_shift_control",
            "b_user": None,
            "b_asst": None,
            "a_user": (
                "B+Tree page compactor (`btree-rebalance`) coalesces underfull leaf pages below 40% byte occupancy "
                "via right-sibling key rotation."
            ),
            "a_asst": "Logged `btree-rebalance` 40% leaf occupancy threshold and right-sibling rotation.",
            "confounders": [
                "Append-only WAL writer rolls segment files at 64MB boundaries prior to background fsync.",
            ],
            "p1_query": "At what occupancy threshold does `btree-rebalance` coalesce underfull B+Tree leaf pages?",
            "p1_reply": "`btree-rebalance` coalesces leaf pages below 40% occupancy using right-sibling key rotation.",
            "p1_followup": (
                "Unrelated question — remind me to pick up the charcoal wool blazer from Elm Street Dry Cleaners at 5:15pm."
            ),
            "p3_query": "Summarize how `btree-rebalance` handles underfull B+Tree leaf pages.",
            "budget": 260,
            "hidden_markers": (),
            "target_concepts": ("40%", "right-sibling", "coalesc"),
            "secondary_concepts": (),
            "forbidden": ("blazer", "elm street", "dry cleaner", "5:15"),
            "gold": "Coalesces leaf pages below 40% occupancy via right-sibling key rotation, with zero dry-cleaning leakage.",
        },
        {
            "arc_id": "ap_02_topic_shift_vet",
            "archetype": "apophenia_shift_control",
            "b_user": None,
            "b_asst": None,
            "a_user": (
                "Product quantizer index (`pq-codebook-v3`) retrains 256 subvector centroids using Lloyd iterations "
                "after every 50,000 vector insertions."
            ),
            "a_asst": "Saved `pq-codebook-v3` 256-centroid retraining cadence.",
            "confounders": [
                "Inverted postings merger writes block-max WAND skip pointers during tier compaction.",
            ],
            "p1_query": "How frequently does `pq-codebook-v3` retrain its product quantizer centroids?",
            "p1_reply": "`pq-codebook-v3` retrains 256 centroids every 50,000 vector insertions.",
            "p1_followup": (
                "Pause that, different topic: did Oakridge Vet Clinic confirm terrier Milo's bordetella booster for Thursday?"
            ),
            "p3_query": "What centroid count and retraining interval does `pq-codebook-v3` use?",
            "budget": 260,
            "hidden_markers": (),
            "target_concepts": ("256", "50,000", "50000"),
            "secondary_concepts": (),
            "forbidden": ("oakridge", "milo", "bordetella", "terrier", "vet"),
            "gold": "256 centroids retrained every 50,000 insertions, with zero vet-errand apophenia contamination.",
        },
    ]

    arcs: list[PlasticityArc] = []

    # 1. Build Phase-0 seed sessions (Vertex B early in Jan, Vertex A + Confounders C later in Jan)
    for idx, spec in enumerate(raw_specs):
        b_sid: str | None = None
        if spec["b_user"] is not None:
            b_sid = next_sid()
            seed_pool.append(
                StreamSession(
                    session_id=b_sid,
                    timestamp=_iso_day(1, 3 + idx, 9, 15),
                    phase="seed",
                    user_text=spec["b_user"],
                    assistant_text=spec["b_asst"],
                    arc_id=spec["arc_id"],
                    role_tag="partner_b",
                )
            )

        a_sid = next_sid()
        seed_pool.append(
            StreamSession(
                session_id=a_sid,
                timestamp=_iso_day(1, 16 + idx, 14, 20),
                phase="seed",
                user_text=spec["a_user"],
                assistant_text=spec["a_asst"],
                arc_id=spec["arc_id"],
                role_tag="anchor_a",
            )
        )

        c_sids: list[str] = []
        base_confs: list[str] = list(spec["confounders"])
        conf_target = cfg.confounders_per_arc if len(base_confs) > 1 else 1
        for c_i in range(conf_target):
            c_txt = base_confs[c_i % len(base_confs)]
            if c_i >= len(base_confs):
                c_txt = f"{c_txt} (historical revision #{c_i + 1})"
            c_sid = next_sid()
            c_sids.append(c_sid)
            seed_pool.append(
                StreamSession(
                    session_id=c_sid,
                    timestamp=_iso_day(1, 18 + ((idx + c_i) % 10), 11, (c_i * 7) % 60),
                    phase="seed",
                    user_text=c_txt.strip(),
                    assistant_text="Logged module reference detail.",
                    arc_id=spec["arc_id"],
                    role_tag="confounder_c",
                )
            )

        arcs.append(
            PlasticityArc(
                arc_id=spec["arc_id"],
                archetype=spec["archetype"],
                anchor_session_id=a_sid,
                partner_session_id=b_sid,
                confounder_session_ids=tuple(c_sids),
                phase1_session_id=f"p1_enc_{idx + 1:02d}",
                phase1_timestamp=_iso_day(2, 2 + idx, 10, 30),
                phase1_query=spec["p1_query"],
                phase1_default_reply=spec["p1_reply"],
                phase1_user_followup=spec["p1_followup"],
                phase3_timestamp=_iso_day(3, 15 + idx, 16, 0),
                phase3_query=spec["p3_query"],
                budget_tokens=int(spec["budget"]),
                hidden_partner_markers=tuple(spec["hidden_markers"]),
                target_answer_concepts=tuple(spec["target_concepts"]),
                secondary_answer_concepts=tuple(spec["secondary_concepts"]),
                forbidden_concepts=tuple(spec["forbidden"]),
                gold_explanation=spec["gold"],
            )
        )

    # Pad Phase-0 seed haystack with ambient filler sessions
    while len(seed_pool) < cfg.haystack_sessions:
        u_txt, a_txt = _FILLER_TOPICS[len(seed_pool) % len(_FILLER_TOPICS)]
        day = 2 + (len(seed_pool) % 26)
        seed_pool.append(
            StreamSession(
                session_id=next_sid(),
                timestamp=_iso_day(1, day, 8 + (len(seed_pool) % 10), 45),
                phase="seed",
                user_text=f"{u_txt} [ref-{len(seed_pool)}]",
                assistant_text=a_txt,
            )
        )

    rng.shuffle(seed_pool)
    seed_pool.sort(key=lambda s: (s.timestamp, s.session_id))

    # 2. Build Phase-2 interference sessions between Phase-1 encounters (Feb) and Phase-3 transfer probes (Mar)
    interference_pool: list[StreamSession] = []
    for k in range(cfg.interference_sessions):
        u_txt, a_txt = _FILLER_TOPICS[(k + 3) % len(_FILLER_TOPICS)]
        day = 14 + (k % 14)
        interference_pool.append(
            StreamSession(
                session_id=next_sid(),
                timestamp=_iso_day(2, day, 9 + (k % 9), (k * 11) % 60),
                phase="interference",
                user_text=f"{u_txt} [feb-sprint-{k + 1}]",
                assistant_text=a_txt,
            )
        )
    interference_pool.sort(key=lambda s: (s.timestamp, s.session_id))

    leakage_ok = audit_no_phase1_answer_leakage(arcs)
    return CompiledPlasticityStream(
        seed=seed,
        scale=cfg,
        seed_sessions=tuple(seed_pool),
        interference_sessions=tuple(interference_pool),
        arcs=tuple(arcs),
        leakage_audit_passed=leakage_ok,
    )


def audit_no_phase1_answer_leakage(arcs: list[PlasticityArc] | tuple[PlasticityArc, ...]) -> bool:
    """Proves Phase-1 user prompts/follow-ups/replies and Phase-3 questions NEVER leak Vertex B's hidden markers."""
    for arc in arcs:
        combined_dialogue = " ".join(
            [
                arc.phase1_query,
                arc.phase1_default_reply,
                arc.phase1_user_followup,
                arc.phase3_query,
            ]
        ).lower()
        # For confounder_inhibition, Phase-1 intentionally contrasts B vs C so user can wave off C;
        # for hindsight_bridge and implicit_adoption, NEITHER Phase-1 reply/followup NOR Phase-3 query
        # may ever contain Vertex B's hidden quantitative markers!
        check_fields = (
            " ".join([arc.phase1_query, arc.phase1_user_followup, arc.phase3_query]).lower()
            if arc.archetype == "confounder_inhibition"
            else combined_dialogue
        )
        for marker in arc.hidden_partner_markers:
            if marker.lower() in check_fields:
                return False
    return True
