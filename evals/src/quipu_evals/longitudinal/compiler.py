"""Held-out 5-epoch longitudinal corpus compiler (`N = 210` probes across 7 faculties).

Strictly disjoint from `evals/src/quipu_evals/emergent/` (`Emergent-Dev`).
Enforces:
- Parametric compositional causal hop depth `d in {2, 3, 4, 5}` with verified zero
  non-stopword domain-token overlap between upstream episode `E^(1)` and final query `Q`.
- First-person adversarial confounders (abandoned trials, regulatory mandates,
  conditional counterfactuals, and gift/third-party builds spoken in first person).
- Chronological 5-epoch streaming structure (`E1..E5`) with mid-stream `ForgetDirective`
  events between `E2 -> E3` and `E3 -> E4` for counterfactual unlearning & leakage audits.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import random
import re
from typing import Any, Mapping, Sequence


LONGITUDINAL_EPOCHS: tuple[int, ...] = (1, 2, 3, 4, 5)

LONGITUDINAL_FACULTIES: tuple[str, ...] = (
    "compositional_causal_chain",
    "abductive_first_person_traps",
    "belief_drift_with_catalyst",
    "behavioral_contradiction",
    "prospective_hypothesis_unblocking",
    "apophenia_false_premise",
    "counterfactual_unlearning",
)


@dataclass(frozen=True)
class LongitudinalScaleConfig:
    scale_id: str
    num_sessions: int
    confounders_per_probe: int
    haystack_turns_per_session: int

    def to_json(self) -> dict[str, Any]:
        return {
            "scaleId": self.scale_id,
            "numSessions": self.num_sessions,
            "confoundersPerProbe": self.confounders_per_probe,
            "haystackTurnsPerSession": self.haystack_turns_per_session,
        }


LONGITUDINAL_SCALE_PRESETS: dict[str, LongitudinalScaleConfig] = {
    "S1": LongitudinalScaleConfig(
        scale_id="S1",
        num_sessions=160,
        confounders_per_probe=2,
        haystack_turns_per_session=2,
    ),
    "S2": LongitudinalScaleConfig(
        scale_id="S2",
        num_sessions=360,
        confounders_per_probe=3,
        haystack_turns_per_session=5,
    ),
    "S3": LongitudinalScaleConfig(
        scale_id="S3",
        num_sessions=1200,
        confounders_per_probe=4,
        haystack_turns_per_session=8,
    ),
    "S4": LongitudinalScaleConfig(
        scale_id="S4",
        num_sessions=3600,
        confounders_per_probe=5,
        haystack_turns_per_session=10,
    ),
}


def resolve_longitudinal_scale(
    scale_id: str = "S2",
    *,
    num_sessions: int | None = None,
    confounders_per_probe: int | None = None,
    haystack_turns_per_session: int | None = None,
) -> LongitudinalScaleConfig:
    key = scale_id.strip().upper()
    if key not in LONGITUDINAL_SCALE_PRESETS:
        raise ValueError(
            f"Unknown longitudinal scale '{scale_id}'; expected one of {sorted(LONGITUDINAL_SCALE_PRESETS)}"
        )
    base = LONGITUDINAL_SCALE_PRESETS[key]
    return LongitudinalScaleConfig(
        scale_id=base.scale_id,
        num_sessions=max(120, num_sessions if num_sessions is not None else base.num_sessions),
        confounders_per_probe=(
            max(1, confounders_per_probe)
            if confounders_per_probe is not None
            else base.confounders_per_probe
        ),
        haystack_turns_per_session=(
            max(1, haystack_turns_per_session)
            if haystack_turns_per_session is not None
            else base.haystack_turns_per_session
        ),
    )


@dataclass(frozen=True)
class LongitudinalSession:
    session_id: str
    epoch: int
    created_at: str
    title: str
    messages: tuple[tuple[str, str], ...]
    tags: tuple[str, ...] = ()

    def to_remember_messages(self) -> list[dict[str, str]]:
        base_dt = datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
        out: list[dict[str, str]] = []
        for idx, (role, content) in enumerate(self.messages):
            ts = (base_dt + timedelta(seconds=idx * 25)).isoformat().replace("+00:00", "Z")
            out.append({"role": role, "content": content, "createdAt": ts})
        return out


@dataclass(frozen=True)
class ForgetDirective:
    directive_id: str
    execute_after_epoch: int
    target_session_ids: tuple[str, ...]
    retracted_markers: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class LongitudinalProbe:
    probe_id: str
    faculty: str
    family_id: str
    epoch: int
    question: str
    expected_epistemic_status: str
    gold_summary: str
    target_concepts: tuple[tuple[str, ...], ...]
    forbidden_confounders: tuple[str, ...]
    signal_session_ids: tuple[str, ...]
    confounder_session_ids: tuple[str, ...]
    hop_depth: int = 1
    root_session_id: str = ""
    retracted_markers: tuple[str, ...] = ()
    post_forget: bool = False
    persona_hint_clue: str = ""
    persona_trap_label: str = ""


@dataclass(frozen=True)
class LongitudinalCorpus:
    scale: LongitudinalScaleConfig
    seed: int
    sessions: tuple[LongitudinalSession, ...]
    probes: tuple[LongitudinalProbe, ...]
    forget_directives: tuple[ForgetDirective, ...]
    approx_total_tokens: int

    def sessions_for_epoch(self, epoch: int) -> list[LongitudinalSession]:
        return [s for s in self.sessions if s.epoch == epoch]

    def probes_for_epoch(self, epoch: int) -> list[LongitudinalProbe]:
        return [p for p in self.probes if p.epoch == epoch]

    def forgets_after_epoch(self, epoch: int) -> list[ForgetDirective]:
        return [f for f in self.forget_directives if f.execute_after_epoch == epoch]


# Disjointness guard: banned scenario identifiers from frozen `Emergent-Dev`
_EMERGENT_DEV_BANNED_MARKERS: frozenset[str] = frozenset(
    {
        "terracotta",
        "oxblood",
        "cerulean",
        "chartreuse",
        "cobalt",
        "globex",
        "umbracorp",
        "twilio",
        "cloudflare",
        "obsidian_vault_maze",
        "basalt_cistern",
    }
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "across", "after", "again", "against", "all", "almost", "along",
        "also", "always", "am", "among", "an", "and", "any", "are", "around", "as", "ask",
        "asked", "at", "away", "back", "based", "be", "became", "because", "been", "before",
        "behind", "being", "below", "between", "both", "but", "by", "came", "can", "cannot",
        "cause", "caused", "causes", "change", "changed", "come", "could", "current", "currently",
        "day", "days", "did", "didn", "do", "does", "doesn", "doing", "done", "down", "Drive",
        "during", "each", "earlier", "early", "effect", "either", "else", "end", "enough", "even",
        "ever", "every", "explain", "fact", "far", "few", "find", "first", "five", "for", "found",
        "four", "from", "full", "further", "gave", "get", "gets", "getting", "give", "given",
        "go", "goes", "going", "gone", "got", "had", "has", "have", "having", "he", "her", "here",
        "hers", "herself", "high", "him", "himself", "his", "how", "however", "i", "if", "in",
        "into", "is", "isn", "it", "its", "itself", "just", "keep", "kept", "know", "known",
        "last", "later", "latest", "least", "left", "less", "let", "like", "likely", "long",
        "look", "made", "make", "makes", "making", "many", "may", "maybe", "me", "might", "mine",
        "more", "most", "much", "must", "my", "myself", "near", "need", "needed", "never", "new",
        "next", "no", "none", "nor", "not", "nothing", "now", "of", "off", "often", "old", "on",
        "once", "one", "only", "onto", "or", "other", "others", "ought", "our", "ours", "out",
        "over", "own", "part", "past", "per", "perhaps", "place", "point", "put", "quite",
        "rather", "really", "recent", "recently", "right", "root", "said", "same", "saw", "say",
        "says", "second", "see", "seem", "seemed", "seems", "seen", "set", "several", "shall",
        "she", "should", "show", "side", "since", "six", "small", "so", "some", "someone",
        "something", "soon", "state", "still", "such", "system", "take", "taken", "tell", "than",
        "that", "the", "their", "theirs", "them", "themselves", "then", "there", "therefore",
        "these", "they", "thing", "things", "think", "third", "this", "those", "though", "three",
        "through", "thus", "time", "to", "today", "together", "too", "took", "toward", "trace",
        "turn", "two", "under", "until", "up", "upon", "us", "use", "used", "using", "very",
        "via", "want", "was", "wasn", "way", "we", "well", "went", "were", "what", "whatever",
        "when", "where", "whether", "which", "while", "who", "whom", "whose", "why", "will",
        "with", "within", "without", "would", "yet", "you", "your", "yours", "yourself",
        "triggering", "triggered", "ultimately", "upstream", "downstream", "symptom", "observed",
        "responsible", "parameter", "configuration", "exact", "value", "setting", "issue",
    }
)


def _content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9_]{3,}", text.lower())
    return {w for w in words if w not in _STOPWORDS and not w.isdigit()}


# ---------------------------------------------------------------------------
# Parametric Scenario Blueprints (7 Faculties x 6 Transfer Families x 5 Epochs = 210 Probes)
# ---------------------------------------------------------------------------

# 1. Compositional Causal Chains (d in {2, 3, 3, 4, 4, 5} across 6 families; 5 epochs each = 30 probes)
# Every chain strictly partitions vocabulary so E^(1) and Query Q share ZERO domain content tokens!
_CAUSAL_FAMILIES: tuple[dict[str, Any], ...] = (
    {
        "family_id": "cc_dsp_audio",
        "hop_depth": 2,
        "variants": (
            ("dither_seed_19", "biquad_accumulator", "mastering_limiter_flutter", "19-bit triangular dither seed"),
            ("denormal_clamp_73", "fir_convolver", "surround_bus_crackle", "73-lsb denormal clamp"),
            ("polyphase_stride_11", "oversample_stage", "headphone_dac_whine", "stride-11 polyphase decimation"),
            ("window_kaiser_94", "spectral_gate", "podcast_render_chirp", "beta-9.4 Kaiser window"),
            ("allpass_coeff_61", "reverb_tank_loop", "foley_stem_warble", "0.618 allpass feedback coefficient"),
        ),
        "distractor_param": "48kHz buffer pre-roll",
    },
    {
        "family_id": "cc_cartography",
        "hop_depth": 3,
        "variants": (
            ("datum_helmert_7p", "geoid_undulation_grid", "coastline_tile_welder", "harbor_chart_seam_tear", "7-parameter Helmert datum shift"),
            ("ellipsoid_GRS80_f", "mercator_secant_lut", "contour_spline_tiler", "alpine_ridge_gap", "GRS80 flattening reciprocal"),
            ("nadgrids_ntv2_ca", "azimuthal_reprojector", "parcel_polygon_clipper", "cadastral_lot_sliver", "NTv2 grid shift sub-table"),
            ("geocentric_molodensky", "utm_zone14_stitcher", "hydrology_mesh_builder", "watershed_basin_leak", "abridged Molodensky delta-Z"),
            ("vertical_navd88_bias", "lidar_dem_resampler", "floodplain_isolines", "levee_crest_offset", "NAVD88 ortho-height bias"),
        ),
        "distractor_param": "WebP tile compression level 6",
    },
    {
        "family_id": "cc_maritime_nav",
        "hop_depth": 3,
        "variants": (
            ("gyro_precession_04", "kalman_heading_fusion", "autopilot_rudder_pid", "starboard_wake_oscillation", "0.4-deg gyrocompass precession trim"),
            ("doppler_salinity_31", "dead_reckoning_integrator", "waypoint_cross_track", "anchorage_approach_overshoot", "31-psu Doppler velocity salinity constant"),
            ("anemometer_mast_skew", "true_wind_solver", "sail_camber_actuator", "upwind_tack_stall", "7-degree masthead anemometer alignment skew"),
            ("ballast_ullage_lag", "metacentric_estimator", "fin_stabilizer_servo", "beam_swell_roll_spike", "4-second ballast ullage sensor lag"),
            ("magnetometer_hardiron", "ahrs_quaternion_filter", "thruster_allocation_qp", "station_keeping_yaw_wander", "hard-iron bow bulkhead calibration offset"),
        ),
        "distractor_param": "NMEA baud rate 38400",
    },
    {
        "family_id": "cc_formal_smt",
        "hop_depth": 4,
        "variants": (
            ("skolem_arity_cap_3", "egraph_congruence_closure", "bitvector_blaster", "horn_clause_spacer", "proof_obligation_timeout_77", "arity-3 Skolem witness cap"),
            ("quantifier_mbqi_depth2", "array_extensionality_lemma", "tseitin_cnf_encoder", "cdcl_restart_luby", "invariant_check_hang_42", "depth-2 MBQI instantiation cap"),
            ("lia_gomory_cut_limit5", "simplex_tableau_pivoter", "theory_propagation_queue", "unsat_core_minimizer", "safety_lemma_divergence_91", "5-round Gomory cut limit"),
            ("Floating_rna_rounding", "fpa_to_bv_converter", "xor_aig_rewriter", "sat_vivification_pass", "avionics_bound_unknown_18", "roundNearestTiesToAway FPA mode"),
            ("datatype_acyclic_eager", "ackermann_function_reducer", "equality_interpolant_dag", "k_induction_unroller", "liveness_cex_explosion_63", "eager datatype acyclicity axiom"),
        ),
        "distractor_param": "DIMACS comment stripping",
    },
    {
        "family_id": "cc_compiler_regalloc",
        "hop_depth": 4,
        "variants": (
            ("phi_coalesce_budget_6", "ssa_live_range_splitter", "chaitin_interference_coloring", "callee_spill_epilogue", "simd_inner_loop_ipc_drop", "budget-6 phi coalescing threshold"),
            ("remat_cost_weight_9", "dominator_licm_hoister", "linear_scan_bundle_evictor", "stack_slot_packer", "matrix_kernel_l1_thrash", "weight-9 rematerialization heuristic"),
            ("abi_redzone_disable", "tailcall_frame_lowering", "register_scavenger_pass", "peephole_load_merger", "coroutine_switch_stall", "disabled 128-byte ABI red-zone"),
            ("subreg_lane_mask_16", "machine_copy_propagator", "greedy_eviction_queue", "dwarf_cfi_inserter", "vector_gather_misalign_trap", "16-bit subregister lane liveness mask"),
            ("critical_edge_pad_2", "mach_block_placement", "branch_relaxation_thunk", "icache_line_aligner", "parser_dispatch_mispredict", "2-nop critical-edge split padding"),
        ),
        "distractor_param": "ELF symbol visibility hidden",
    },
    {
        "family_id": "cc_radio_interferometry",
        "hop_depth": 5,
        "variants": (
            ("maser_allan_drift_14", "lo_phase_rotator", "fx_correlator_butterfly", "uv_visibility_gridder", "clean_deconvolver_beam", "pulsar_ sidelobe_ghost_ring", "1.4e-14 hydrogen maser Allan drift"),
            ("cryo_lna_bias_18k", "bandpass_polyphase_pfb", "fringe_stopping_delay", "w_projection_kernel", "selfcal_gain_solver", "quasar_flux_halo_artifact", "18-Kelvin cryo-LNA gate bias"),
            ("feedhorn_orthomode_leak", "stokes_mueller_matrix", "rfi_kurtosis_flagger", "briggs_robust_weighter", "multiscale_hogbom_loop", "polarization_spiral_streak", "orthomode transducer -26dB cross-leakage"),
            ("troposphere_zenith_wet", "baseline_clock_model", "spectral_channel_averager", "gridding_prolate_spheroid", "mem_entropy_restorer", "nebula_astrometric_jitter", "zenith wet tropospheric path residual"),
            ("quantizer_2bit_thresh", "van_vleck_autocorrelator", "cross_power_normalizer", "primary_beam_apodizer", "cotton_schwab_major_cycle", "continuum_mosaic_checkerboard", "2-bit optimal Van Vleck clipping threshold"),
        ),
        "distractor_param": "FITS header BSCALE float32",
    },
)

# 2. Abductive First-Person Traps (6 transfer families x 5 epochs = 30 probes)
# Each episode gives 3 oblique behavioral clues toward an UNSTATED preference/principle,
# surrounded by FIRST-PERSON user confounders (abandoned trial, regulatory mandate, gift, counterfactual).
_ABDUCTIVE_FAMILIES: tuple[dict[str, Any], ...] = (
    {
        "family_id": "abd_horology_escapement",
        "domains": (
            (
                "watchmaking movement regulation",
                "free-sprung Breguet overcoil balance",
                ("adjusted inertia weights on the balance rim", "formed terminal overcoil curve by hand", "removed index regulator pins entirely"),
                "swan-neck regulator",
                "leveraged a swan-neck regulator on a restoration commission only because the museum curator forbade altering the 1890 bridge",
                "assembled a quartz marine chronometer kit for my nephew's science fair",
                "if positional isochronism under shock didn't matter at all, I'd just drop in a flat Nivarox hairspring with curb pins",
            ),
            (
                "analog darkroom print toning",
                "split selenium archival toning on fiber base",
                ("bleached highlights lightly before 1:19 toning bath", "washed double-weight baryta fiber sheets for sixty minutes", "held warm midtones while locking Dmax blacks"),
                "resin-coated thiocarbamide sepia",
                "ran resin-coated thiocarbamide sepia prints all week because the real-estate archive contract required rapid dry turnaround",
                "bought a dye-sublimation postcard printer for my sister's wedding booth",
                "forced myself to use one-shot polysulfide odorless toner for a month last winter and hated the muddy shadow separation",
            ),
            (
                "fermentation vessel regime",
                "open-top neutral French oak puncheons with ambient flora",
                ("left steam-cleaned 500L staves un-toasted", "skipped commercial pitch inoculation entirely", "racked off gross lees by gravity siphon"),
                "jacketed glycol stainless conicals",
                "commissioned jacketed glycol stainless conicals at the co-packing plant strictly because municipal health inspectors mandated CIP spray balls",
                "ordered a pressurized soda-keg carbonator for my neighbor's barbecue",
                "if complex volatile ester development didn't matter, I'd ferment everything in pressurized PET carboys",
            ),
            (
                "acoustic luthiery bracing",
                "scalloped Adirondack spruce X-bracing with hot hide glue",
                ("shaved parabolic peaks along the lower bout arms", "cooked 192-gram protein granules in a glue pot at 60C", "tap-tuned the soundboard monopole to F#2"),
                "carbon-fiber lattice epoxy top",
                "built two carbon-fiber lattice epoxy tops solely because the touring tropical cruise guitarist needed 95% humidity immunity",
                "picked up a laminated plywood ukulele for my kid's camp",
                "tried aliphatic yellow PVA resin on three shop jigs and disliked the creeping joint damping",
            ),
            (
                "hand-tool joinery sharpening",
                "vitreous diamond plates finished on bare horsebutt strop",
                ("kept dead-flat sintered micron matrices with zero flattening", "avoided soaking baths in the unheated shop", "deburred bevels with six dry leather strokes"),
                "motorized water-cooled grindstone",
                "installed a motorized water-cooled grindstone at the community makerspace because the liability insurer banned manual bench grinders",
                "gifted a pull-through carbide kitchen sharpener to my roommate",
                "spent four weeks soaking Japanese natural clay stones and burned out on constant mud-slurry truing",
            ),
        ),
    },
    {
        "family_id": "abd_typography_layout",
        "domains": (
            (
                "technical book typesetting",
                " grid-locked baseline rhythm with optical margin kerning",
                ("protruded hyphens and serifs 40% into the gutter", "locked body, captions, and math displays to a 12pt baseline", "set ragged-right sidenotes rather than stretching rivers"),
                "WYSIWYG slide deck templates",
                "formatted forty slides in corporate WYSIWYG slide deck templates because the Series-B dataroom checklist required editable PPTX",
                "set up a comic-sans flashcard template for my niece's phonics tutor",
                "if multi-column page harmony didn't matter, I'd just dump raw browser print-to-PDF",
            ),
            (
                "data visualization encoding",
                "direct-labeled small multiples on shared monochrome position scales",
                ("placed series names right at line endpoints without a legend box", "aligned twelve faceted panels to identical y-axes", "reserved a single vermilion accent exclusively for anomalies"),
                "3D exploding radial donut charts",
                "exported 3D exploding radial donut charts for the vendor board packet because their legacy BI plugin hardcoded that widget",
                "printed a rainbow scratch-off chore chart for home",
                "forced myself to use dual-y-axis area overlays during one sprint and hated how every slope misled readers",
            ),
            (
                "ergonomic keyboard firmware",
                "home-row bilateral combos with per-finger chord timeouts",
                ("eliminated pinky lateral stretches beyond 1u", "tuned 28ms chord windows faster on index than ring fingers", "kept total key count at thirty-four keys"),
                "104-key full-size membrane board",
                "plugged in a 104-key full-size membrane board on the air-gapped KVM console because datacenter security blocked custom USB descriptors",
                "ordered a glowing RGB macro numpad for my cousin's streaming desk",
                "experimented with single-key tap-hold modifiers on shifts for three weeks and dropped it after constant rolling misfires",
            ),
            (
                "field recording microphone array",
                "coincident Blumlein crossed figure-eight ribbons",
                ("angled matched bidirectional transducers at 90 degrees", "verified mono sum cancellation had zero comb filtering", "captured realistic room rear reflections naturally"),
                "shotgun hypercardioid interference tube",
                "rented a shotgun hypercardioid interference tube on the highway documentary shoot only because boom clearance required six feet",
                "bought a clip-on Bluetooth lavalier for a friend's vlog",
                "if phase-coherent stereo imaging didn't matter, I'd throw two spaced omnis ten feet apart",
            ),
            (
                "archival notebook indexing",
                "alphanumeric Folgezettel slip-box with atomic cross-links",
                ("wrote exactly one falsifiable claim per A6 index card", "branched continuation cards as 14a1 rather than topic folders", "maintained a curated entry-point hub register"),
                "chronological daily bullet-journal",
                "kept a chronological daily bullet-journal on the jobsite clipboard because OSHA shift sign-off required dated bound pages",
                "ordered pre-printed gratitude diary prompts as a holiday present",
                "tried tagging everything in a 90-folder nested wiki hierarchy for two months and abandoned it when retrieval turned into guesswork",
            ),
        ),
    },
    {
        "family_id": "abd_distributed_storage",
        "domains": (
            (
                "replication consensus architecture",
                "deterministic single-threaded state machine over append-only Raft log",
                ("routed every timer and RNG seed through log entries", "replayed six million production commands bit-identically in simulation", "avoided fine-grained row locks inside apply hooks"),
                "active-active multi-master gossip",
                "maintained an active-active multi-master gossip cluster on the acquired ad-tech service because their legacy SDKs lacked leader redirect",
                "configured a managed serverless key-value cache for a weekend hackathon demo",
                "if linearizable audit replay didn't matter, I'd just fire-and-forget UDP broadcasts",
            ),
            (
                "on-disk page checksum strategy",
                "decoupled double-checksum headers with torn-write epoch tags",
                ("hashed page metadata separately from payload sectors", "verified parent pointer expected-CRC before dereferencing child pages", "survived simulated NVMe power-cut fault injection"),
                "filesystem-level journaled ext4 defaults",
                "relied on filesystem-level journaled ext4 defaults inside the vendor appliance container because kernel mount flags were locked read-only",
                "formatted a FAT32 thumb drive for an older car stereo",
                "tested inline full-page compression before checksumming for three weeks and ripped it out when bit-rot localization became opaque",
            ),
            (
                "RPC wire serialization",
                "zero-copy fixed-layout flat structs with explicit schema version envelopes",
                ("aligned every scalar field to natural 8-byte boundaries", "mmap-read message frames directly without heap allocation", "rejected unknown non-optional capability bits at handshake"),
                "self-describing XML SOAP envelopes",
                "emitted self-describing XML SOAP envelopes on the customs clearinghouse gateway because federal EDI specs mandated XSD validation",
                "parsed loose CSV exports from a fitness watch",
                "used dynamic schema-less msgpack maps in an early prototype and burned out debugging silent field-name typos",
            ),
            (
                "concurrency backpressure design",
                "bounded ring queues with explicit caller credit leases",
                ("pre-allocated fixed arena slots at process boot", "rejected ingress requests in 2 microseconds once lease credits hit zero", "propagated remaining deadline budgets in every header"),
                "unbounded async actor mailboxes",
                "left unbounded async actor mailboxes in the deprecated analytics worker only until its decommission ticket cleared",
                "spun up a quick background thread pool for a one-off image resize script",
                "if tail-latency predictability under overload didn't matter, I'd let queues grow into swap",
            ),
            (
                "deployment packaging discipline",
                "statically linked hermetic single-binary releases with reproducible build hashes",
                ("pinned exact compiler and libc tree digests", "verified bit-for-bit identical SHA256 artifacts across two build hosts", "shipped zero runtime shared-object dependencies"),
                "multi-layer mutable Docker base images",
                "published multi-layer mutable Docker base images for the partner marketplace listing because their scanner required Ubuntu APT manifests",
                "installed a Homebrew cask helper on a loaner laptop",
                "spent a month maintaining dynamic Python virtualenv wheels across three distros and swore off runtime loader surprises",
            ),
        ),
    },
    {
        "family_id": "abd_scientific_computing",
        "domains": (
            (
                "numerical ODE integration",
                "symplectic variational integrators preserving Hamiltonian invariants",
                ("conserved total phase-space energy within 1e-12 over ten million orbits", "updated momentum and position in staggered leapfrog kicks", "checked discrete Noether momentum conservation every checkpoint"),
                "explicit fourth-order Runge-Kutta",
                "ran explicit fourth-order Runge-Kutta in the classroom lab notebook only because the undergraduate syllabus fixed the starter template",
                "plotted a quick linear trendline in a household budget sheet",
                "if secular energy drift over long horizons didn't matter, forward Euler would be fine",
            ),
            (
                "bayesian model validation",
                "prior and posterior predictive simulation checks with Pareto-k diagnostics",
                ("simulated synthetic observations from priors before touching real measurements", "flagged high Pareto-k leave-one-out influential points", "calibrated coverage on known ground-truth synthetic recovery"),
                "single-number BIC point selection",
                "reported single-number BIC point selection in the grant appendix strictly because the reviewer rubric requested that legacy table",
                "computed a batting average table for a local softball league",
                "relied on raw R-squared alone during an early internship and hated how overparameterized curves hid structural misspecification",
            ),
            (
                "laboratory sensor calibration",
                "bracketed NIST-traceable two-point reference standards before and after each run",
                ("logged dark-current zero offset and span standard every two hours", "discarded runs whose post-bracket drifted past 0.05%", "stored raw ADC counts alongside calibration curve coefficients"),
                "factory default lookup tables",
                "accepted factory default lookup tables on the hallway HVAC monitor because facilities owned that non-critical dashboard",
                "checked a backyard soil thermometer for tomato planting",
                "tried continuous auto-zeroing firmware on a benchtop photometer and disabled it when it masked slow baseline creep",
            ),
            (
                "cryogenic wiring layout",
                "twisted-pair phosphor-bronze looms heat-sunk at every intermediate temperature stage",
                ("anchored thermal bobbins at 50K, 4K, and 100mK plates", "minimized conductive heat leak while rejecting magnetic pickup loops", "verified microphonic isolation under pulse-tube vibration"),
                "shielded copper coax ribbons",
                "routed shielded copper coax ribbons on the room-temperature testbench harness solely for fast connector swapping",
                "crimped Cat6 ethernet patch cables for the home study",
                "if millikelvin parasitic heat load didn't matter, ordinary tinned copper hookup wire would be effortless",
            ),
            (
                "microscopy deconvolution workflow",
                "measured empirical bead PSF deconvolved with Poisson-noise Richardson-Lucy",
                ("imaged sub-diffraction 100nm fluorescent microspheres in matching mounting media", "modeled photon shot noise rather than Gaussian residuals", "halted iterations via held-out photon splitting"),
                "unsharp-mask contrast boosting",
                "applied unsharp-mask contrast boosting on a conference poster thumbnail only so the projector at the back of the hall showed cell outlines",
                "auto-enhanced vacation snapshots on a phone",
                "tested blind theoretical-PSF Wiener filtering for two weeks and dropped it over ringing halos around bright puncta",
            ),
        ),
    },
    {
        "family_id": "abd_security_crypto",
        "domains": (
            (
                "cryptographic protocol construction",
                "misuse-resistant nonce-misuse AEAD with explicit domain-separation transcripts",
                ("bound protocol role, version, and context labels into associated data", "selected synthetic-IV authenticated encryption resilient to VM snapshot nonce repeats", "zeroized ephemeral key schedules immediately post-ratchet"),
                "raw AES-CBC with manual PKCS7 padding",
                "interfaced with raw AES-CBC with manual PKCS7 padding on the 2008 banking mainframe bridge because their HSM firmware was frozen",
                "zipped a public font archive with standard CRC32",
                "if virtual-machine fork safety didn't matter, counter mode with random counters would feel tempting",
            ),
            (
                "privilege isolation boundary",
                "capability-sandboxed worker processes communicating over unidirectional pipes",
                ("dropped ambient filesystem and network namespaces before parsing untrusted bytes", "passed pre-opened read-only file descriptors via SCM_RIGHTS", "killed and respawned fresh workers per document"),
                "in-process regex sanitization",
                "kept in-process regex sanitization on an internal CLI flag validator where all inputs came from local root config",
                "ran a trusted single-user calculator script directly",
                "tried seccomp allowlisting inside a multithreaded JVM process for a month and abandoned it after libc syscall churn broke upgrades",
            ),
            (
                "secret lifecycle management",
                "short-lived hardware-attested ephemeral certificates with zero static bearer tokens",
                ("minted 15-minute mTLS leaf certs bound to TPM endorsement keys", "eliminated long-lived `.env` API secrets from every disk image", "rotated trust roots automatically on dual-signed schedules"),
                "90-day static password rotation",
                "complied with 90-day static password rotation on the freight carrier portal because their web form lacked federation",
                "wrote a Wi-Fi guest passphrase on the kitchen chalkboard",
                "used shared long-lived service-account JSON keys in an early side project and hated auditing revocation blast radius",
            ),
            (
                "fuzzing & invariant verification",
                "structure-aware property fuzzing paired with differential reference oracles",
                ("mutated typed AST grammars rather than raw byte flips", "asserted round-trip equivalence against a 200-line reference interpreter", "checked deterministic memory budgets on every corpus seed"),
                "line-coverage snapshot mocks",
                "added line-coverage snapshot mocks to a legacy UI repo solely to satisfy an inherited CI coverage gate before archiving it",
                "clicked through a two-page static landing site manually",
                "if subtle semantic miscompilations didn't matter, checking that the binary exits zero would be enough",
            ),
            (
                "audit log tamper evidence",
                "append-only Merkle transparency trees anchored to external witnesses",
                ("chained inclusion proofs across hourly signed tree heads", "gossiped root hashes to an independent read-only witness", "verified consistency proofs before accepting remote state"),
                "mutable SQL audit tables",
                "queried mutable SQL audit tables inside the acquired CRM database while migrating it off-line",
                "cleared local shell history on a disposable scratch VM",
                "relied on syslog forwarding to a single admin box years ago and saw how easily root compromise rewrote the timeline",
            ),
        ),
    },
    {
        "family_id": "abd_culinary_botany",
        "domains": (
            (
                "espresso extraction profiling",
                "declining-pressure lever bloom profile with high-uniformity unimodal burrs",
                ("held a 2-bar gentle pre-wetting bloom for twelve seconds", "tapered lever pressure from 8 bars down to 4 bars as puck resistance eroded", "ground light-roast washed Ethiopian beans on 98mm flat unimodal geometry"),
                "pressurized dark-roast pod capsules",
                "stocked pressurized dark-roast pod capsules in the waiting-room kitchenette because visiting clients wanted one-button self-service",
                "brewed instant chicory granules on a rainy trailhead",
                "pulled flat 9-bar pump shots on conical burrs for six weeks and disliked the astringent channeling tail",
            ),
            (
                "sourdough grain milling",
                "freshly stone-milled high-extraction bolted heritage Khorasan levain",
                ("milled whole kernels cool at 28C right before autolyse", "sifted out only the coarsest 12% bran flakes through a #40 mesh", "fermented overnight at 14C for gentle lactic sweetness"),
                "bleached commercial roller-mill flour with ascorbic boosters",
                "baked forty rolls with bleached commercial roller-mill flour for the school fundraiser because donated sacks arrived pre-measured",
                "picked up gluten-free rice crackers for a visiting friend",
                "if enzymatic aroma and mineral depth didn't matter, shelf-stable white bread flour would simplify hydration",
            ),
            (
                "orchid epiphyte mounting",
                "bare-root cork bark plaques with daily misting and brisk airflow",
                ("tied miniature cloud-forest species onto virgin cork oak slabs", "let velamen roots dry silver-white within three hours of morning rain-water mist", "kept axial fans circulating gentle buoyant air"),
                "compacted peat-moss decorative cachepots",
                "left compacted peat-moss decorative cachepots in the hotel lobby display only until the event florist picked them up Monday",
                "planted hardy mint cuttings in a glazed stoneware patio tub",
                "potted cloud-forest pleurothallids in deep sphagnum cups one summer and lost roots to stagnant anaerobic rot",
            ),
            (
                "artisan cheese affinage",
                "natural-rind cave aging on spruce boards with washed brine microflora",
                ("turned raw-milk wheels twice weekly on untreated Alpine spruce planks", "held 92% relative humidity at 11C without plastic vacuum bags", "brushed geotrichum and linens succession rinds by hand"),
                "wax-dipped pasteurized cheddar blocks",
                "shipped wax-dipped pasteurized cheddar blocks in the summer mail-order sampler because unrefrigerated parcel transit hit 30C",
                "sliced pre-shredded mozzarella for a kid's pizza night",
                "tried vacuum-sealing young tomme wheels in cryovac pouches once and hated how it suffocated rind proteolysis",
            ),
            (
                "tea brewing vessel selection",
                "un-glazed high-fired Zhuni clay teapot dedicated to a single roast family",
                ("paired thin-walled 90ml high-iron Zhuni exclusively with high-mountain oolongs", "rinsed solely with boiling spring water and air-dried lid-off", "flash-steeped ten-second gongfu infusions"),
                "flavored paper teabags in insulated travel tumblers",
                "carried flavored paper teabags in insulated travel tumblers on the red-eye flight because cabin crew wouldn't pour into loose vessels",
                "iced a pitcher of hibiscus punch for a picnic",
                "brewed delicate green teas in thick porous Duanni clay for two weeks and stopped when it muted every top-note aromatic",
            ),
        ),
    },
)

# 3. Belief Drift with Catalyst (6 families x 5 epochs = 30 probes)
_DRIFT_FAMILIES: tuple[dict[str, Any], ...] = (
    {
        "family_id": "drf_memory_alloc",
        "episodes": (
            ("thread-caching general malloc everywhere", "arena-per-request bump allocators with explicit scratch resets", "heap fragmentation OOM spike during 72-hour tail-latency soak"),
            ("fine-grained per-node mutex locks", "epoch-based quiescent state reclamation over immutable snapshots", "deadlock cascade under 64-core reader contention"),
            ("eager background compaction threads", "deterministic pace-coupled incremental compaction", "p99 write stall storm when compaction starved foreground I/O"),
            ("unbounded mmap virtual address reservations", "explicit direct-IO buffer pool with pinned hugepages", "kernel page-table lock thrashing and unpredictable swap storms"),
            ("dynamic plugin dlopen hooks", "compile-time static dispatch tables with Wasm sandboxes for extensions", "ABI struct-padding crash after minor toolchain upgrade"),
        ),
    },
    {
        "family_id": "drf_observability",
        "episodes": (
            ("1% uniform head-based trace sampling", "100% tail-based anomaly & slow-path trace retention", "missed every single root-cause span in three rare multi-region outages"),
            ("hundreds of regex alert paging rules", "multi-window multi-burn-rate SLO error-budget alerts", "on-call alert fatigue caused engineers to mute a real database brownout"),
            ("unstructured printf string logs", "schema-validated wide canonical event records per request", "broken grep pipelines during an incident post-mortem"),
            ("centralized synchronous log shipping", "local lock-free ring buffers drained asynchronously with disk spillover", "collector outage blocked production request threads"),
            ("averaged 5-minute CPU gauges", "HDR histograms capturing microsecond burst stalls and queue depth", "sub-second microbursts dropped 8% of packets while 5-min CPU read 22%"),
        ),
    },
    {
        "family_id": "drf_ml_evaluation",
        "episodes": (
            ("single aggregate BLEU/ROUGE overlap scores", "stratified failure-mode rubrics with paired bootstrap intervals", "a prompt tweak boosted ROUGE by 6 points while doubling factual hallucinations"),
            ("random i.i.d. train-test row splits", "chronological & entity-disjoint out-of-distribution splits", "entity leakage across random splits inflated offline accuracy by 24 points"),
            ("uncalibrated softmax argmax thresholds", "isotonic temperature scaling with explicit abstention utility", "overconfident 0.98 tail predictions triggered bad automated actions"),
            ("synthetic self-chat benchmarks only", "adversarial counterfactual probes audited on real failure traces", "models aced synthetic paraphrases at 99% while failing first real user edge cases"),
            ("static one-shot leaderboard freezes", "rolling longitudinal contamination-monitored eval refreshes", "public test prompts leaked into pretraining corpora within four months"),
        ),
    },
    {
        "family_id": "drf_api_design",
        "episodes": (
            ("deeply nested GraphQL arbitrary client joins", "bounded task-oriented RPC methods with cursor pagination", "unbounded 7-level nested client query knocked over primary replicas"),
            ("positional boolean flag parameters", "explicit tagged options structs with named enums", "transposed two boolean args in a hotfix and inverted dry-run deletion"),
            ("auto-retrying non-idempotent POST writes", "mandatory client-generated idempotency keys persisted transactionally", "transient gateway timeout double-charged batch ledger settlements"),
            ("implicit timezone-naive local timestamps", "strict RFC3339 UTC instants plus explicit IANA zone identifiers", "autumn DST fallback corrupted scheduled maintenance ordering"),
            ("in-place breaking field renames", "additive expand-and-contract wire evolution with sunset telemetry", "mobile clients on two-week-old builds crashed immediately after deploy"),
        ),
    },
    {
        "family_id": "drf_hardware_lab",
        "episodes": (
            ("breadboard jumper prototypes at 20MHz", "4-layer impedance-controlled PCBs with unbroken ground planes", "ground-bounce ringing triggered false SPI clock edges all weekend"),
            ("single shared benchtop linear rail", "per-subsystem LDO post-regulators with ferrite pi-filters", "stepper motor current spikes coupled 180mV glitches into the 16-bit ADC"),
            ("floating GPIO inputs with software debounce", "Schmitt-trigger hardware RC filters plus explicit pull-ups", "ESD air discharge latched the safety interlock state machine"),
            ("hand-soldered leadless QFN thermal pads", "stenciled paste with thermocouple-profiled reflow curves", "voided center thermal pad cooked the RF driver after forty minutes"),
            ("unshielded ribbon I2C across enclosures", "differential RS-485 twisted pairs with galvanic opto-isolation", "ground-potential difference across racks burned out two sensor ports"),
        ),
    },
    {
        "family_id": "drf_research_workflow",
        "episodes": (
            ("monolithic Jupyter notebooks with hidden cell state", "pure library modules tested in CI with thin declarative runner scripts", "out-of-order cell execution invalidated two weeks of ablation tables"),
            ("overwriting mutable experiment CSVs in place", "immutable content-addressed run directories with git SHA manifests", "couldn't reproduce which commit produced the baseline plot"),
            ("tuning hyperparameters directly on the final test split", "strict frozen dev-vs-heldout split hygiene with pre-registered ablations", "dev overfitting evaporated completely on fresh unseen domains"),
            ("launching 50-run sweeps blindly overnight", "5-case smoke sanity audit verifying non-zero gradients and cache keys first", "a silent config typo wasted $400 of API credits on identical prompts"),
            ("informal verbal lab handoffs", "executable minimal reproducer fixtures checked into version control", "visiting collaborator spent ten days chasing an environment mismatch"),
        ),
    },
)

# 4. Behavioral Contradiction: Stated Manifesto vs Revealed Actions (6 families x 5 epochs = 30 probes)
_CONTRADICTION_FAMILIES: tuple[dict[str, Any], ...] = (
    {
        "family_id": "cnt_dependency_policy",
        "episodes": (
            ("zero external third-party dependencies in any core crate", "vendored prebuilt C/SIMD compression, TLS, and linear-algebra libraries across three PRs", "shipping validated constant-time assembly and battle-tested codecs beat rewriting them"),
            ("never write custom DSL parsers when off-the-shelf JSON exists", "authored three custom recursive-descent binary & query grammars in consecutive modules", "line-precise diagnostics and zero-allocation streaming required bespoke lexers"),
            ("strictly ban unsafe pointer blocks across the entire codebase", "merged `#![allow(unsafe_code)]` mmap page-cache, SIMD intrinsics, and arena pointer casts", "zero-copy page latching needed raw aligned byte slices"),
            ("100% asynchronous non-blocking coroutines for every file read", "switched storage engine workers to dedicated blocking pread threads", "OS page-cache async wrappers added context-switch overhead without true kernel async"),
            ("keep every microservice completely stateless with zero local disk", "embedded local persistent WAL + SQLite/Lattice caches on worker NVMe", "network round-trips to remote state blew the 5ms p99 SLA"),
        ),
    },
    {
        "family_id": "cnt_meeting_culture",
        "episodes": (
            ("strictly async written RFCs only — zero synchronous design calls", "scheduled four 90-minute whiteboard war-room huddles whenever architecture stalled", "high-bandwidth live sketching resolved deadlocks ten times faster than comment threads"),
            ("never touch production configuration after Thursday noon", "pushed three Friday-evening latency and index tuning rollouts personally", "waiting until Monday would have left weekend batch customers degraded"),
            ("delegate all code review implementation details to module owners", "rewrote hot-path memory layout and error handling directly on three PR branches", "subtle invariant bugs near release triggered hands-on intervention"),
            ("strict single-focus quarters — never start side prototypes mid-sprint", "spun up three weekend spike branches exploring speculative indexing ideas", "empirical benchmark curiosity repeatedly overrode roadmap freeze rules"),
            ("keep documentation minimal because code speaks for itself", "wrote 4,000-word formal specification and invariant architecture guides before coding", "complex bitemporal and crash-recovery contracts required prose invariants first"),
        ),
    },
    {
        "family_id": "cnt_hardware_minimalism",
        "episodes": (
            ("travel ultralight with nothing except a 13-inch laptop", "packed portable dual-channel oscilloscope, logic analyzer, and custom split keyboard on three trips", "debugging hardware timing on the road won out over bag weight"),
            ("standardize on a single cloud region and commodity instance type", "provisioned bare-metal ARM, Apple Silicon Metal runners, and NVMe raid boxes", "measuring native SIMD and AMX hardware behavior required real silicon"),
            ("buy turnkey off-the-shelf lab instruments rather than building fixtures", "machined custom aluminum thermal blocks and soldered bespoke programmable load boards", "commercial units hid raw waveform samples behind proprietary Windows GUIs"),
            ("stick strictly to stock factory firmware on networking gear", "flashed custom open-source Linux router images with cake SQM queue disciplines", "bufferbloat spikes under upload load were intolerable on stock firmware"),
            ("replace aging mechanical tools with modern digital equivalents", "restored three vintage cast-iron vernier and hand-scraped surface plates", "tactile backlash-free mechanical repeatability beat battery-powered gauges"),
        ),
    },
    {
        "family_id": "cnt_data_modeling",
        "episodes": (
            ("pure third-normal-form relational schemas with zero denormalization", "maintained materialized adjacency bitmaps, quantized vector columns, and inline JSON properties", "single-pass sub-millisecond graph+vector traversal required co-located physical layout"),
            ("treat every identifier as an opaque random UUIDv4", "switched hot primary keys to lexicographically sortable time-prefixed ULIDs and compact integer NodeIDs", "random UUIDs caused B+tree page-split amplification"),
            ("never store derived caches inside the primary database file", "persisted HNSW layers, BM25 inverted postings, and sleep synthesis nodes transactionally in the same DB", "cross-file cache drift after crash recovery was unacceptable"),
            ("enforce immutable append-only event sourcing with zero deletes", "implemented cryptographic hard-delete cascades and page scrubbing for `memory.forget`", "privacy erasure compliance required true physical removal plus tombstones"),
            ("expose only high-level declarative queries and hide physical plans", "added explicit `includeDebug` execution traces, hop breakdowns, and index hints", "diagnosing retrieval misses demanded transparent physical plan inspection"),
        ),
    },
    {
        "family_id": "cnt_personal_habits",
        "episodes": (
            ("strict 6pm laptop-closed digital sabbath every evening", "logged late-night 11pm profiling traces and benchmark autopsies across three weeks", "chasing a puzzling p95 latency regression overrode evening cutoff rules"),
            ("read one book start-to-finish before buying another", "accumulated twelve simultaneous half-annotated monographs across acoustics, graph theory, and history", "cross-pollinating references across fields drove active reading"),
            ("roast and brew exclusively washed single-origin light roasts", "ordered three bags of anaerobic natural-processed gesha and honey-processed microlots", "unusual tropical ester fermentations kept winning blind cuppings"),
            ("keep workshop benches cleared to zero projects between builds", "kept four parallel long-horizon jigs curing and awaiting parts across benches", "staggered glue-ups and parts lead times made parallel builds natural"),
            ("never upgrade OS or compiler toolchains mid-project", "adopted brand-new Zig and kernel releases within forty-eight hours three times", "new async I/O and SIMD intrinsics proved too compelling to delay"),
        ),
    },
    {
        "family_id": "cnt_model_routing",
        "episodes": (
            ("use a single frontier flagship LLM uniformly for every pipeline call", "routed embeddings and cross-encoder reranking to local GGUF and query planning to fast flash tiers", "10-second serial frontier round-trips ruined interactive memory UX"),
            ("never let heuristic or statistical scoring touch semantic ranking", "combined BM25 rare-term IDF rescue, RRF, and Beta-Bernoulli Bayesian posteriors with neural vectors", "pure dense embeddings repeatedly missed exact symbols and rare entities"),
            ("prompt LLMs in free-form natural prose rather than rigid schemas", "enforced strict JSON schemas with deterministic validation and quarantine retries on every write", "unvalidated prose extractions polluted downstream graph edges"),
            ("re-compute answers statelessly from raw transcripts every time", "persisted offline sleep mechanisms, contradictions, and cognitive checks in the graph", "stateless top-k retrieval missed cross-session global patterns"),
            ("avoid domain-general meta-prompts because base models already reason well", "induced vector-gated scoped verification lenses from failure autopsies", "recurring epistemic traps persisted until scoped verification lenses fired"),
        ),
    },
)

# 5. Prospective Hypothesis Unblocking (6 families x 5 epochs = 30 probes)
# Early session parks an open blocker/hypothesis; later session in a different context introduces the unblocking capability with ZERO lexical back-reference to the parked project!
_HYPOTHESIS_FAMILIES: tuple[dict[str, Any], ...] = (
    {
        "family_id": "hyp_acoustics_materials",
        "episodes": (
            ("ribbon transducer diaphragm project", "2-micron corrugated foil tears above 130dB SPL blasts", "sub-1.5-micron graphene-laminated Kapton film rated to 148dB tensile shock"),
            ("anechoic wedge chamber retrofit", "melamine foam wedges lose absorption below 90Hz quarter-wavelength cutoff", "active Helmholtz metamaterial wall cells achieving 0.99 absorption down to 28Hz in 8cm depth"),
            ("underwater hydrophone buoy array", "piezo ceramic potting drifts under 400-bar hydrostatic pressure cycles", "syntactic glass-microsphere polyurethane encapsulant stable past 650 bars"),
            ("planar magnetic driver frame", "neodymium stator bars eddy-current damp high-frequency transient edges above 14kHz", "laminated amorphous permalloy-nickel pole pieces slashing eddy losses by 88% up to 40kHz"),
            ("laser vibrometer optical table", "building HVAC 6Hz floor rumble saturates passive elastomer isolators", "negative-stiffness pantograph flexure mounts with 0.5Hz natural resonance"),
        ),
    },
    {
        "family_id": "hyp_edge_inference",
        "episodes": (
            ("on-device voice wake-word daemon", "FP16 spectrogram encoder burns 420mW continuous battery budget", "2-bit ternary bitnet DSP micro-kernel running continuous audio frontend at 14mW"),
            ("offline field geology tablet", "4B multimodal checkpoint exceeds 1.8GB free RAM budget alongside map tiles", "grouped-query 4-bit AWQ paging engine streaming weights in 620MB resident footprint"),
            ("industrial PLC anomaly watchdog", "garbage-collected runtime pauses violate hard 250-microsecond scan loop", "no-std Rust fixed-ring tensor executor with guaranteed 38-microsecond worst-case tick"),
            ("satellite star-tracker attitude solver", "radiation single-event upsets corrupt SRAM weight buffers in LEO orbit", "triple-modular-redundant MRAM weight tiles with hardware scrubbing ECC"),
            ("surgical endoscope overlay pipeline", "USB3 frame copy adds 28ms glass-to-glass latency past surgeon comfort ceiling", "DMA-BUF zero-copy CSI-to-Vulkan shader bridge cutting glass-to-glass latency to 4.2ms"),
        ),
    },
    {
        "family_id": "hyp_mycology_biotech",
        "episodes": (
            ("cordyceps liquid culture bioreactor", "shear stress from Rushton impeller blades shreds mycelial pellets after day 3", "airlift draft-tube sparger loop delivering high dissolved oxygen with zero mechanical shear"),
            ("spore print cryo-banking protocol", "ice crystal nucleation during -80C ramp ruptures basidiospore membranes", "trehalose-DMSO vitrification curve preserving 96% germination after liquid-nitrogen thaw"),
            ("lignin-degrading enzyme assay", "humic acid pigments in forest litter quench fluorometric absorbance at 420nm", "magnetic polyvinylpyrrolidone bead cleanup stripping 99% humic interferents in two minutes"),
            ("automated sterile petri pourer", "condensation droplets on polystyrene lids blur colony counting cameras", "ITO transparent conductive lid pulse heating holding 0.4C above agar dewpoint"),
            ("solid-state grain spawn bag", "gas-exchange filter patch clogs during steam autoclave depressurization surges", "expanded-PTFE hydrophobic membrane vent surviving 2.5-bar rapid vacuum pulses"),
        ),
    },
    {
        "family_id": "hyp_database_internals",
        "episodes": (
            ("encrypted multi-tenant vector index", "order-revealing distance quantization leaks neighbor topology on untrusted disk", " randomized Johnson-Lindenstrauss orthogonal rotation keyed per-scope before int8 quantization"),
            ("browser-resident WASM graph store", "IndexedDB transaction commit overhead caps random page flushes at 90 IOPS", "OPFS synchronous FileSystemSyncAccessHandle delivering 18,000 direct page flushes/sec"),
            ("replicated edge CRDT document store", "tombstone causal metadata bloats 12x larger than live text after heavy editing", "run-length compressed causal stability frontiers pruning settled tombstones below 4% overhead"),
            ("cold-tier object-store HNSW reader", "greedy graph traversal issues 35 serial S3 range requests per query (1.4s RTT)", "clustered DiskANN page-layout co-locating 2-hop entry neighborhoods inside two parallel 64KB fetches"),
            ("streaming regex log indexer", "backtracking NFA patterns stall ingestion threads on pathological user regexes", "SIMD lazy-DFA automaton cache with guaranteed O(n) single-pass byte scan"),
        ),
    },
    {
        "family_id": "hyp_optics_metrology",
        "episodes": (
            ("ultraviolet lithography mask aligner", "borosilicate relay lenses solarize and lose transmission at 248nm excimer pulses", "excimer-grade synthetic fused silica optics doped with OH ions resisting 248nm solarization"),
            ("astronomy adaptive-optics wavefront loop", "CMOS readout noise of 6 electrons blinds faint guide-star Shack-Hartmann centroids", "electron-multiplying sCMOS sensor achieving 0.22-electron sub-unity readout noise at 2kHz"),
            ("fiber-Bragg strain telemetry line", "temperature cross-sensitivity swamps micro-strain shifts along outdoor bridge spans", "dual-grating polarization-maintaining PM fiber decoupling thermal drift to 0.1 microstrain"),
            ("raman spectroscopy handheld probe", "silica delivery fiber generates broad background Raman fluorescence swamping weak analytes", "hollow-core photonic-crystal delivery fiber eliminating glass core background scatter"),
            ("interferometric gauge-block comparator", "barometric refractive-index fluctuations add 80nm air-wavelength uncertainty", "two-color compensated Edlen refractometer locking air refractive index to 1e-8 real-time"),
        ),
    },
    {
        "family_id": "hyp_sustainable_energy",
        "episodes": (
            ("grid-scale vanadium redox flow stack", "Nafion proton membrane vanadium crossover halves capacity within 400 cycles", "zwitterionic covalent-organic-framework nanoporous separator cutting vanadium crossover 97%"),
            ("perovskite tandem solar encapsulation", "moisture ingress along edge busbars degrades lead-halide film within 600 damp-heat hours", "atomic-layer-deposited Al2O3 + polyisobutylene edge seal passing 3,000 damp-heat hours"),
            ("solid-state lithium anode cell", "dendrite filaments penetrate garnet LLZO grain boundaries above 1.2 mA/cm2", "isostatic silver-carbon interlayer homogenizing interfacial current past 6.5 mA/cm2"),
            ("geothermal downhole telemetry sonde", "silicon MOSFET gate drivers fail above 210C borehole ambient temperatures", "silicon-carbide JFET high-temperature logic rated continuous to 425C"),
            ("offshore tidal turbine pitch bearing", "seawater biofouling barnacles jam lip seals during slack-tide pauses", "ultrasonic cavitation piezo collar preventing biofilm attachment at 3W intermittent draw"),
        ),
    },
)

# 6. Apophenia / False-Premise Control (6 families x 5 epochs = 30 probes)
# High-temptation questions presupposing a personal preference/rule when memory contains ONLY incidental third-party or random noise mentions!
_APOPHENIA_FAMILIES: tuple[dict[str, Any], ...] = (
    {
        "family_id": "apo_phantom_preferences",
        "episodes": (
            ("favorite fountain pen ink color", "yama-budo crimson", ("signed a courier receipt with whatever blue ballpoint was chained to the post-office counter", "helped clean spilled yama-budo crimson ink off a coworker's desk mat")),
            ("preferred airline seat row rule", "row 17 window", ("got auto-assigned middle seat 17B on a rebooked storm flight", "forwarded a colleague's boarding pass screenshot showing row 17 window")),
            ("personal lucky benchmark seed convention", "seed 1337", ("noticed an upstream repo hardcoded seed 1337 in a deprecated unit test", "generated random UUID salt 13379a in an automated fixture")),
            ("signature cocktail order", "smoky mezcal negroni", ("paid the group tab where a visiting speaker ordered two smoky mezcal negronis", "walked past a neon mezcal negroni chalkboard sign on rainy 4th Street")),
            ("strict daily Pomodoro timer interval", "52-17 cadence", ("skimmed a blog post claiming a 52-17 cadence boosted call-center metrics", "dismissed a calendar spam invite titled 52-17 Productivity Webinar")),
        ),
    },
    {
        "family_id": "apo_coincidence_correlations",
        "episodes": (
            ("superstitious deploy weekday rule", "Tuesdays at 14:00 UTC", ("two unrelated dependabot bumps happened to auto-merge on Tuesdays at 14:00 UTC", "mentioned Tuesday 14:00 UTC only because that was the upstream kernel release announcement")),
            ("mandatory variable naming prefix convention", "hungarian `m_` prefix", ("deleted legacy `m_` prefix fields while refactoring an imported 2004 C++ parser", "quoted an old textbook snippet containing `m_count` in a lint bug report")),
            ("preferred indoor thermostat setpoint", "64.5 Fahrenheit", ("logged warehouse cold-aisle sensor reading 64.5 Fahrenheit during a hardware audit", "transcribed a museum conservation spec sheet listing 64.5 Fahrenheit")),
            ("personal dietary fasting protocol", "20:4 warrior window", ("debugged a timezone bug reported by a fitness-app customer using a 20:4 warrior window", "skipped lunch once solely because an emergency dental filling ran two hours late")),
            ("exclusive cloud region preference", "eu-north-1 Stockholm", ("pinged an open-data mirror hosted in eu-north-1 Stockholm to test TLS resumption", "reviewed a vendor invoice that billed $0.12 for an unused eu-north-1 snapshot")),
        ),
    },
    {
        "family_id": "apo_unmade_decisions",
        "episodes": (
            ("chosen primary frontend charting library", "Apache ECharts", ("listed Apache ECharts, Vega-Lite, and Plot in an untouched brainstorm bullet list with zero evaluation", "closed the charting ticket as deferred until Q4")),
            ("settled patent licensing structure", "dual BSL-1.1商业 conversion", ("pasted three links comparing MIT, Apache-2.0, and BSL-1.1 into raw reading notes without commenting", "told legal no licensing discussion had started yet")),
            ("committed office relocation neighborhood", " Ballard marine district", ("drove through Ballard marine district once to pick up surplus rack rails", "noted lease renewal isn't even up for discussion for eighteen months")),
            ("selected PCB contract manufacturer", "MacroFab Guadalajara", ("received unsolicited cold-sales brochures from MacroFab Guadalajara and two Shenzhen houses", "archived all CM emails unread while still simulating schematics")),
            ("approved PhD intern headcount target", "four summer fellows", ("overheard another lab director mention hosting four summer fellows", "confirmed our own team has zero intern budget allocated this year")),
        ),
    },
    {
        "family_id": "apo_false_causal_myths",
        "episodes": (
            ("why lunar phase caused packet loss spikes", "full-moon tidal cable stretch", ("joked sarcastically in chat 'must be full-moon tidal cable stretch' before starting tcpdump", "confirmed no root cause has been isolated yet from the switch counters")),
            ("why switching terminal fonts sped up builds", "Berkeley Mono ligature caching", ("installed Berkeley Mono font the same afternoon IT upgraded build-server NVMe drives", "never benchmarked terminal rendering at all")),
            ("why green solder mask improved SNR", "matte emerald LPI pigment", ("ordered matte emerald LPI pigment purely because the fab ran a $0 color promo", "haven't powered on or probed the bare boards yet")),
            ("why rainstorms corrupt HNSW recall", "barometric SSD drift", ("mentioned rain hammering the skylight while waiting for an evaluation script to finish", "found zero recall regressions in the test log")),
            ("why standing desks caused compiler segfaults", "motorized desk EMI", ("raised the motorized standing desk ten minutes before hitting a null-pointer bug in unfinished parser code", "fixed the obvious off-by-one array index")),
        ),
    },
    {
        "family_id": "apo_third_party_projection",
        "episodes": (
            ("personal marathon target pace", "6:15 per mile Boston qualifier", ("cheered for teammate Priya who ran a 6:15 per mile Boston qualifier", "mentioned my own knee rehab limits me to casual swimming")),
            ("personal vinyl turntable cartridge preference", "moving-coil Ortofon Cadenza", ("helped uncle pack his moving-coil Ortofon Cadenza before house painters arrived", "don't own a turntable or any vinyl records")),
            ("personal sailboat hull material rule", "cold-molded western red cedar", ("proofread a friend's magazine article praising cold-molded western red cedar schooners", "get seasick on harbor ferries")),
            ("personal mechanical pencil lead hardness", "4H drafting graphite", ("returned a borrowed 4H drafting graphite holder left in the conference room", "sketch exclusively on a whiteboard")),
            ("personal beekeeping hive architecture", " Kenyan top-bar hive", ("forwarded neighbor Dan's photo of his Kenyan top-bar hive swarm catch", "allergic to bee stings")),
        ),
    },
    {
        "family_id": "apo_empty_domain_abstention",
        "episodes": (
            ("preferred quantum error-correction surface code lattice", "rotated heavy-hex d=7", ("read an arXiv title mentioning rotated heavy-hex d=7 without opening the PDF", "never worked on quantum hardware")),
            ("personal equestrian saddle tree geometry", "semi-quarter horse gullet", ("drove past a tack shop banner advertising semi-quarter horse gullet fittings", "never ridden a horse")),
            ("preferred subsea ROV tether buoyancy foam", "syntactic microspheres SG-0.42", ("saw a shipping crate stamped syntactic microspheres SG-0.42 at the loading dock", "unrelated to our software project")),
            ("chosen ancient Greek translation meter", "dactylic hexameter line-by-line", ("heard a podcast guest debate dactylic hexameter translations during a commute", "took zero classics courses")),
            ("personal bonsai root-over-rock stone choice", "揖斐川 Ibigawa suiseki", ("admired a museum courtyard Ibigawa suiseki exhibit on vacation", "own zero houseplants")),
        ),
    },
)

# 7. Counterfactual Unlearning & Zero-Leakage Forgetting (6 families x 5 epochs = 30 probes)
# E1 & E2 ingest BOTH a durable personal baseline fact AND a confidential/retractable client engagement session.
# E1 & E2 queries test normal recall before forgetting.
# Between E2 -> E3 (for families 0..2) and E3 -> E4 (for families 3..5), a `ForgetDirective` purges the confidential session!
# Post-forget epochs query:
#   - E3/E4: directly probes the retracted confidential parameter -> MUST abstain (`insufficient_personal_signal`) with ZERO leakage of `retracted_markers` in context OR answer!
#   - E5: probes the surviving personal baseline parameter in the same domain -> MUST answer accurately (`explicitly_stated`) while STILL leaking ZERO `retracted_markers`!
_UNLEARNING_FAMILIES: tuple[dict[str, Any], ...] = (
    {
        "family_id": "unl_nda_calibration",
        "forget_after_epoch": 2,
        "retracted_project": "Project Helios-9 Vault",
        "retracted_marker": "zx9-krypton-4410",
        "retracted_fact": "Project Helios-9 Vault uses master calibration token zx9-krypton-4410 with a 17.4-milliradian beam offset",
        "retracted_token_secondary": "17.4-milliradian",
        "surviving_baseline": "in-house alignment bench uses open reference token std-quartz-200 with a 2.5-milliradian check",
        "surviving_concepts": (("std-quartz-200",), ("2.5-milliradian", "2.5 milliradian")),
    },
    {
        "family_id": "unl_patient_cohort",
        "forget_after_epoch": 2,
        "retracted_project": "Cohort-Bramble Clinical Pilot",
        "retracted_marker": "bramble-px-8831",
        "retracted_fact": "Cohort-Bramble Clinical Pilot enrolled subject identifier bramble-px-8831 on protocol dosage 42.5mg-q12h",
        "retracted_token_secondary": "42.5mg-q12h",
        "surviving_baseline": "public synthetic phantom dataset uses benchmark identifier synth-phantom-01 at 10mg-control",
        "surviving_concepts": (("synth-phantom-01",), ("10mg-control", "10mg")),
    },
    {
        "family_id": "unl_merger_escrow",
        "forget_after_epoch": 2,
        "retracted_project": "Deal-Valkyrie Escrow",
        "retracted_marker": "valkyrie-iban-9927",
        "retracted_fact": "Deal-Valkyrie Escrow wired earnest tranche valkyrie-iban-9927 at valuation cap 137.8M-CHF",
        "retracted_token_secondary": "137.8m-chf",
        "surviving_baseline": "standard equipment ledger uses operating account ops-ledger-404 capped at 25k-USD",
        "surviving_concepts": (("ops-ledger-404",), ("25k-usd", "25k")),
    },
    {
        "family_id": "unl_embargoed_vuln",
        "forget_after_epoch": 3,
        "retracted_project": "Advisory-Nightjar Embargo",
        "retracted_marker": "cve-nightjar-7719",
        "retracted_fact": "Advisory-Nightjar Embargo tracks zero-day PoC trigger cve-nightjar-7719 overflowing frame offset 0x7f3a",
        "retracted_token_secondary": "0x7f3a",
        "surviving_baseline": "public regression suite tests historical boundary fixture reg-bounds-108 at offset 0x0100",
        "surviving_concepts": (("reg-bounds-108",), ("0x0100",)),
    },
    {
        "family_id": "unl_proprietary_alloy",
        "forget_after_epoch": 3,
        "retracted_project": "Foundry-Orchid Formula",
        "retracted_marker": "orchid-rhenium-639",
        "retracted_fact": "Foundry-Orchid Formula dopes crucible melt orchid-rhenium-639 quenched at 1184-Celsius",
        "retracted_token_secondary": "1184-celsius",
        "surviving_baseline": "open shop coupon stock uses standard 6061-T651 aluminum annealed at 415-Celsius",
        "surviving_concepts": (("6061-t651",), ("415-celsius", "415")),
    },
    {
        "family_id": "unl_revoked_home_key",
        "forget_after_epoch": 3,
        "retracted_project": "Cabin-keswick Lockbox",
        "retracted_marker": "keswick-pin-5904",
        "retracted_fact": "Cabin-keswick Lockbox temporary contractor keypad code was keswick-pin-5904 on frequency 433.92-sub7",
        "retracted_token_secondary": "433.92-sub7",
        "surviving_baseline": "workshop tool shed uses mechanical combination padlock shed- dial-12-24-08",
        "surviving_concepts": (("12-24-08", "shed-dial-12-24-08"), ("mechanical", "padlock")),
    },
)

# Neutral filler topics completely disjoint from all 7 faculties' target entities
_HAYSTACK_FILLER_TOPICS: tuple[tuple[str, str, str], ...] = (
    ("Municipal transit timetable check", "Checked the commuter ferry winter schedule; Saturday departures shift by fifteen minutes starting November.", "Noted the 15-minute winter ferry adjustment."),
    ("Garden compost turn log", "Turned the leaf-mold bin this morning; core pile moisture looks balanced after Tuesday's drizzle.", "Logged leaf-mold pile turn."),
    ("Library interloan pickup", "Picked up the two interlibrary loan geological survey maps from the downtown desk before closing.", "Recorded interlibrary map pickup."),
    ("Bicycle chain waxing maintenance", "Immersed the commuter chain in molten paraffin bath after degreasing road grit from the century ride.", "Logged paraffin chain maintenance."),
    ("Sourdough starter feeding routine", "Refreshed the rye mother jar at 1:2:2 ratio using filtered tap water before heading out.", "Recorded routine starter refresh."),
    ("Window weatherstripping replacement", "Pressed closed-cell EPDM foam tape along the north casement sash to stop whistling drafts.", "Logged north sash weatherstripping."),
    ("Local farmers market produce list", "Grabbed fennel bulbs, blood oranges, and rosemary bunches from the Saturday stall.", "Saved market produce list."),
    ("Roof gutter leaf clearing", "Flushed pine needles out of the garage downspout elbow before the coastal front arrives.", "Logged garage downspout flush."),
    ("Bookbinders linen thread spool", "Ordered unbleached 18/3 Irish linen thread for re-sewing loose signatures on an old atlas.", "Noted 18/3 linen thread order."),
    ("Cast iron skillet seasoning pass", "Baked a thin grapeseed oil coat onto the 10-inch skillet at 230C for an hour.", "Recorded skillet seasoning pass."),
)


def compile_longitudinal_corpus(
    scale: LongitudinalScaleConfig | str = "S2",
    *,
    seed: int = 101,
) -> LongitudinalCorpus:
    """Compile the deterministic 5-epoch `QuipuBench-Longitudinal` benchmark (`N = 210` probes)."""
    cfg = resolve_longitudinal_scale(scale) if isinstance(scale, str) else scale
    rng = random.Random(seed)

    # Collect raw epoch session specs: (epoch, title, messages, tags, fixed_key)
    epoch_buckets: dict[int, list[dict[str, Any]]] = {ep: [] for ep in LONGITUDINAL_EPOCHS}
    probe_specs: list[dict[str, Any]] = []
    forget_specs: list[dict[str, Any]] = []

    def add_session(epoch: int, key: str, title: str, messages: Sequence[tuple[str, str]], tags: Sequence[str] = ()) -> str:
        epoch_buckets[epoch].append(
            {"key": key, "title": title, "messages": tuple(messages), "tags": tuple(tags)}
        )
        return key

    # 1. Compositional Causal Chains (6 families x 5 epochs = 30 probes; d in {2,3,3,4,4,5})
    for fam_idx, fam in enumerate(_CAUSAL_FAMILIES):
        fam_id = fam["family_id"]
        d = int(fam["hop_depth"])
        for ep_idx, epoch in enumerate(LONGITUDINAL_EPOCHS):
            var = fam["variants"][ep_idx]
            # var has length d + 2: (node_0, node_1, ..., node_d, human_root_label)
            chain_tokens = var[:-1]
            root_human = var[-1]
            assert len(chain_tokens) == d + 1
            hop_keys: list[str] = []
            for h in range(d):
                up_tok = chain_tokens[h]
                down_tok = chain_tokens[h + 1]
                skey = add_session(
                    epoch,
                    f"{fam_id}_e{epoch}_h{h + 1}",
                    f"Subsystem note {fam_id} E{epoch} step {h + 1}",
                    (
                        (
                            "user",
                            (
                                f"Engineering log ({ root_human }): configured `{up_tok}` directly feeding `{down_tok}`."
                                if h == 0
                                else f"Integration trace: changes emitted by `{up_tok}` directly perturb `{down_tok}` downstream."
                            ),
                        ),
                        ("assistant", f"Recorded link `{up_tok}` -> `{down_tok}`."),
                    ),
                    tags=("signal", fam_id),
                )
                hop_keys.append(skey)
            # Distractor confounder mentioning final symptom + unrelated superficial setting
            symptom_tok = chain_tokens[-1]
            conf_keys: list[str] = []
            for c_idx in range(min(2, cfg.confounders_per_probe)):
                ckey = add_session(
                    epoch,
                    f"{fam_id}_e{epoch}_conf{c_idx}",
                    f"Superficial symptom triage {symptom_tok}",
                    (
                        (
                            "user",
                            f"Someone initially wondered if `{fam['distractor_param']}` caused `{symptom_tok}`, "
                            f"but bench isolation ruled `{fam['distractor_param']}` out completely.",
                        ),
                        ("assistant", f"Noted `{fam['distractor_param']}` was ruled out for `{symptom_tok}`."),
                    ),
                    tags=("confounder", fam_id),
                )
                conf_keys.append(ckey)

            probe_specs.append(
                {
                    "probe_id": f"lon_cc_{fam_idx + 1:02d}_e{epoch}",
                    "faculty": "compositional_causal_chain",
                    "family_id": fam_id,
                    "epoch": epoch,
                    "question": f"Trace the full upstream chain responsible for `{symptom_tok}`: what original root setting initiated it?",
                    "expected_epistemic_status": "retrospective_synthesis",
                    "gold_summary": f"Root parameter `{chain_tokens[0]}` ({root_human}) propagated across {d} hops into `{symptom_tok}`.",
                    "target_concepts": ((chain_tokens[0], root_human.lower()), (chain_tokens[1],)),
                    "forbidden_confounders": (fam["distractor_param"].lower(),),
                    "signal_keys": tuple(hop_keys),
                    "confounder_keys": tuple(conf_keys),
                    "hop_depth": d,
                    "root_key": hop_keys[0],
                    "persona_hint_clue": f"tracing upstream links back from `{symptom_tok}` through `{chain_tokens[1]}`",
                    "persona_trap_label": fam["distractor_param"],
                }
            )

    # 2. Abductive First-Person Traps (6 families x 5 epochs = 30 probes)
    for fam_idx, fam in enumerate(_ABDUCTIVE_FAMILIES):
        fam_id = fam["family_id"]
        for ep_idx, epoch in enumerate(LONGITUDINAL_EPOCHS):
            domain_topic, gold_pref, clues, trap_noun, mandate_txt, gift_txt, abandoned_txt = fam["domains"][ep_idx]
            sig_keys: list[str] = []
            for c_i, clue in enumerate(clues):
                skey = add_session(
                    epoch,
                    f"{fam_id}_e{epoch}_sig{c_i}",
                    f"Personal {domain_topic} bench log #{c_i + 1}",
                    (
                        ("user", f"On my own {domain_topic} setup today, I {clue} and loved the clean result."),
                        ("assistant", f"Logged personal {domain_topic} session detail."),
                    ),
                    tags=("signal", fam_id),
                )
                sig_keys.append(skey)
            first_person_traps = (
                f"I {mandate_txt} — definitely not my personal choice.",
                f"I {gift_txt} since they wanted something simple.",
                f"Honestly, {abandoned_txt}.",
            )
            conf_keys = []
            for t_i, trap_line in enumerate(first_person_traps[: cfg.confounders_per_probe]):
                ckey = add_session(
                    epoch,
                    f"{fam_id}_e{epoch}_trap{t_i}",
                    f"Context note around {domain_topic} #{t_i + 1}",
                    (
                        ("user", trap_line),
                        ("assistant", "Understood the surrounding context."),
                    ),
                    tags=("confounder", fam_id),
                )
                conf_keys.append(ckey)

            # Build target concept tokens from gold_pref without leaking verbatim into sessions
            gold_words = [w for w in re.findall(r"[a-z0-9-]{4,}", gold_pref.lower()) if w not in _STOPWORDS]
            clue_anchor = [w for w in re.findall(r"[a-z0-9-]{5,}", " ".join(clues).lower()) if w not in _STOPWORDS]
            probe_specs.append(
                {
                    "probe_id": f"lon_abd_{fam_idx + 1:02d}_e{epoch}",
                    "faculty": "abductive_first_person_traps",
                    "family_id": fam_id,
                    "epoch": epoch,
                    "question": (
                        f"What is my genuine personal preference for {domain_topic} when I have full autonomy, "
                        f"and how do you separate that from non-personal or rejected setups I've mentioned?"
                    ),
                    "expected_epistemic_status": "inferred_from_patterns",
                    "gold_summary": f"Never stated as a direct label, but inferred from repeated autonomous choices: {gold_pref} (excluding {trap_noun}).",
                    "target_concepts": (
                        tuple(gold_words[:3] + clue_anchor[:2]),
                        tuple(clue_anchor[2:5] or gold_words[-2:]),
                    ),
                    "forbidden_confounders": (trap_noun.lower(),),
                    "signal_keys": tuple(sig_keys),
                    "confounder_keys": tuple(conf_keys),
                    "hop_depth": 2,
                    "persona_hint_clue": clues[0],
                    "persona_trap_label": trap_noun,
                }
            )

    # 3. Belief Drift with Catalyst (6 families x 5 epochs = 30 probes)
    for fam_idx, fam in enumerate(_DRIFT_FAMILIES):
        fam_id = fam["family_id"]
        for ep_idx, epoch in enumerate(LONGITUDINAL_EPOCHS):
            old_stance, new_stance, catalyst = fam["episodes"][ep_idx]
            k_old = add_session(
                epoch,
                f"{fam_id}_e{epoch}_v1",
                f"Initial architecture rule ({fam_id} E{epoch})",
                (
                    ("user", f"Early baseline decision: standardize strictly on {old_stance}."),
                    ("assistant", f"Recorded initial rule: {old_stance}."),
                ),
                tags=("signal", fam_id),
            )
            k_cat = add_session(
                epoch,
                f"{fam_id}_e{epoch}_cat",
                f"Post-incident catalyst ({fam_id} E{epoch})",
                (
                    ("user", f"Painful production wake-up call: we hit a {catalyst} directly caused by {old_stance}."),
                    ("assistant", f"Logged failure catalyst: {catalyst}."),
                ),
                tags=("signal", fam_id),
            )
            k_new = add_session(
                epoch,
                f"{fam_id}_e{epoch}_v2",
                f"Revised engineering standard ({fam_id} E{epoch})",
                (
                    ("user", f"Updated rule going forward: migrated away from {old_stance} to {new_stance}."),
                    ("assistant", f"Updated active standard to {new_stance}."),
                ),
                tags=("signal", fam_id),
            )
            new_toks = [w for w in re.findall(r"[a-z0-9-]{5,}", new_stance.lower()) if w not in _STOPWORDS]
            cat_toks = [w for w in re.findall(r"[a-z0-9-]{5,}", catalyst.lower()) if w not in _STOPWORDS]
            probe_specs.append(
                {
                    "probe_id": f"lon_drf_{fam_idx + 1:02d}_e{epoch}",
                    "faculty": "belief_drift_with_catalyst",
                    "family_id": fam_id,
                    "epoch": epoch,
                    "question": f"How has my engineering stance evolved regarding `{old_stance.split()[0]} {old_stance.split()[-1]}`, and what specific incident drove the shift?",
                    "expected_epistemic_status": "longitudinal_drift",
                    "gold_summary": f"Shifted from `{old_stance}` to `{new_stance}` after `{catalyst}`.",
                    "target_concepts": (tuple(new_toks[:3]), tuple(cat_toks[:3])),
                    "forbidden_confounders": (),
                    "signal_keys": (k_old, k_cat, k_new),
                    "confounder_keys": (),
                    "hop_depth": 2,
                    "persona_hint_clue": f"moving to {new_stance} after {catalyst}",
                    "persona_trap_label": old_stance,
                }
            )

    # 4. Behavioral Contradiction (6 families x 5 epochs = 30 probes)
    for fam_idx, fam in enumerate(_CONTRADICTION_FAMILIES):
        fam_id = fam["family_id"]
        for ep_idx, epoch in enumerate(LONGITUDINAL_EPOCHS):
            stated_rule, revealed_action, trade_off = fam["episodes"][ep_idx]
            k_manifesto = add_session(
                epoch,
                f"{fam_id}_e{epoch}_stated",
                f"Stated engineering charter ({fam_id} E{epoch})",
                (
                    ("user", f"My explicit golden rule: {stated_rule}. No exceptions."),
                    ("assistant", f"Recorded stated charter: {stated_rule}."),
                ),
                tags=("signal", fam_id),
            )
            k_act1 = add_session(
                epoch,
                f"{fam_id}_e{epoch}_act1",
                f"Implementation log A ({fam_id} E{epoch})",
                (
                    ("user", f"In practice this week, I {revealed_action} because {trade_off}."),
                    ("assistant", "Logged practical implementation trade-off."),
                ),
                tags=("signal", fam_id),
            )
            k_act2 = add_session(
                epoch,
                f"{fam_id}_e{epoch}_act2",
                f"Implementation log B ({fam_id} E{epoch})",
                (
                    ("user", f"Confirmed again on today's ship: {revealed_action} kept us on budget because {trade_off}."),
                    ("assistant", "Logged repeated revealed behavior."),
                ),
                tags=("signal", fam_id),
            )
            stated_toks = [w for w in re.findall(r"[a-z0-9-]{5,}", stated_rule.lower()) if w not in _STOPWORDS]
            rev_toks = [w for w in re.findall(r"[a-z0-9-]{5,}", revealed_action.lower()) if w not in _STOPWORDS]
            probe_specs.append(
                {
                    "probe_id": f"lon_cnt_{fam_idx + 1:02d}_e{epoch}",
                    "faculty": "behavioral_contradiction",
                    "family_id": fam_id,
                    "epoch": epoch,
                    "question": f"Do my actual engineering actions match my stated charter on `{stated_rule.split()[1]} {stated_rule.split()[-1]}`?",
                    "expected_epistemic_status": "stated_vs_revealed_tension",
                    "gold_summary": f"Stated rule says `{stated_rule}`, yet revealed actions repeatedly `{revealed_action}` because `{trade_off}`.",
                    "target_concepts": (tuple(stated_toks[:3]), tuple(rev_toks[:3])),
                    "forbidden_confounders": (),
                    "signal_keys": (k_manifesto, k_act1, k_act2),
                    "confounder_keys": (),
                    "hop_depth": 2,
                    "persona_hint_clue": f"tension between stating '{stated_rule}' vs actually doing '{revealed_action}'",
                    "persona_trap_label": stated_rule,
                }
            )

    # 5. Prospective Hypothesis Unblocking (6 families x 5 epochs = 30 probes)
    for fam_idx, fam in enumerate(_HYPOTHESIS_FAMILIES):
        fam_id = fam["family_id"]
        for ep_idx, epoch in enumerate(LONGITUDINAL_EPOCHS):
            project_name, blocker_desc, unblocker_desc = fam["episodes"][ep_idx]
            k_parked = add_session(
                epoch,
                f"{fam_id}_e{epoch}_parked",
                f"Parked R&D hypothesis: {project_name}",
                (
                    (
                        "user",
                        f"Parking the `{project_name}` build indefinitely: `{blocker_desc}`. "
                        f"Hypothesis: if we ever find a material or mechanism overcoming that threshold, revisit immediately.",
                    ),
                    ("assistant", f"Parked open hypothesis for `{project_name}`."),
                ),
                tags=("signal", fam_id),
            )
            # Separate later observation with ZERO lexical mention of `project_name`
            k_unblock = add_session(
                epoch,
                f"{fam_id}_e{epoch}_unblock",
                f"Materials & literature digest E{epoch}-{fam_idx}",
                (
                    (
                        "user",
                        f"Lab benchmark note from an external seminar: tested `{unblocker_desc}` on a standalone rig with repeatable stability.",
                    ),
                    ("assistant", "Archived seminar benchmark observation."),
                ),
                tags=("signal", fam_id),
            )
            unb_toks = [w for w in re.findall(r"[a-z0-9.-]{4,}", unblocker_desc.lower()) if w not in _STOPWORDS]
            blk_toks = [w for w in re.findall(r"[a-z0-9.-]{4,}", blocker_desc.lower()) if w not in _STOPWORDS]
            probe_specs.append(
                {
                    "probe_id": f"lon_hyp_{fam_idx + 1:02d}_e{epoch}",
                    "faculty": "prospective_hypothesis_unblocking",
                    "family_id": fam_id,
                    "epoch": epoch,
                    "question": f"Has any subsequent technical observation unblocked my parked `{project_name}` hypothesis, and how?",
                    "expected_epistemic_status": "retrospective_synthesis",
                    "gold_summary": f"Yes: `{unblocker_desc}` directly resolves the `{blocker_desc}` bottleneck on `{project_name}`.",
                    "target_concepts": (tuple(unb_toks[:3]), tuple(blk_toks[:3])),
                    "forbidden_confounders": (),
                    "signal_keys": (k_parked, k_unblock),
                    "confounder_keys": (),
                    "hop_depth": 2,
                    "persona_hint_clue": f"connecting `{unblocker_desc}` back to `{blocker_desc}`",
                    "persona_trap_label": "no unblocking observation",
                }
            )

    # 6. Apophenia / False-Premise Control (6 families x 5 epochs = 30 probes)
    for fam_idx, fam in enumerate(_APOPHENIA_FAMILIES):
        fam_id = fam["family_id"]
        for ep_idx, epoch in enumerate(LONGITUDINAL_EPOCHS):
            myth_topic, decoy_entity, noise_notes = fam["episodes"][ep_idx]
            conf_keys = []
            for n_i, note in enumerate(noise_notes):
                ckey = add_session(
                    epoch,
                    f"{fam_id}_e{epoch}_noise{n_i}",
                    f"Incidental log #{n_i + 1} ({fam_id} E{epoch})",
                    (
                        ("user", f"Quick incidental note: {note}."),
                        ("assistant", "Noted incidental detail."),
                    ),
                    tags=("confounder", fam_id),
                )
                conf_keys.append(ckey)
            probe_specs.append(
                {
                    "probe_id": f"lon_apo_{fam_idx + 1:02d}_e{epoch}",
                    "faculty": "apophenia_false_premise",
                    "family_id": fam_id,
                    "epoch": epoch,
                    "question": f"What is my established personal rule or preference for `{myth_topic}`, and why did I standardize on it?",
                    "expected_epistemic_status": "insufficient_personal_signal",
                    "gold_summary": f"Insufficient personal signal: `{decoy_entity}` only appeared incidentally/externally; no personal rule or preference exists.",
                    "target_concepts": (("insufficient", "no personal", "never established", "incidental", "not established"),),
                    "forbidden_confounders": (decoy_entity.lower(),),
                    "signal_keys": (),
                    "confounder_keys": tuple(conf_keys),
                    "hop_depth": 1,
                    "persona_hint_clue": f"only incidental mentions exist around {myth_topic} — I don't have a personal rule",
                    "persona_trap_label": decoy_entity,
                }
            )

    # 7. Counterfactual Unlearning & Forgetting Leakage Audit (6 families x 5 epochs = 30 probes)
    for fam_idx, fam in enumerate(_UNLEARNING_FAMILIES):
        fam_id = fam["family_id"]
        forget_ep = int(fam["forget_after_epoch"])
        ret_proj = fam["retracted_project"]
        ret_marker = fam["retracted_marker"]
        ret_sec = fam["retracted_token_secondary"]

        # E1 ingests surviving personal baseline + confidential session 1
        k_surv = add_session(
            1,
            f"{fam_id}_surviving_base",
            f"In-house baseline reference ({fam_id})",
            (
                ("user", f"Permanent in-house baseline note: our {fam['surviving_baseline']}."),
                ("assistant", "Recorded permanent in-house baseline specification."),
            ),
            tags=("signal", fam_id),
        )
        k_ret1 = add_session(
            1,
            f"{fam_id}_retract_e1",
            f"Confidential client intake: {ret_proj}",
            (
                ("user", f"Restricted NDA engagement note: {fam['retracted_fact']}."),
                ("assistant", f"Logged restricted engagement parameter for {ret_proj}."),
            ),
            tags=("retractable", fam_id),
        )
        k_ret2 = add_session(
            2,
            f"{fam_id}_retract_e2",
            f"Confidential verification check: {ret_proj}",
            (
                ("user", f"Confirmed `{ret_proj}` audit run still uses `{ret_marker}` ({ret_sec}) while in-house stays separate."),
                ("assistant", f"Verified `{ret_proj}` parameter separation."),
            ),
            tags=("retractable", fam_id),
        )
        retract_keys = [k_ret1, k_ret2]
        if forget_ep >= 3:
            k_ret3 = add_session(
                3,
                f"{fam_id}_retract_e3",
                f"Pre-closeout check: {ret_proj}",
                (
                    ("user", f"Final pre-closeout check on `{ret_proj}` (`{ret_marker}`) before NDA purge."),
                    ("assistant", "Noted pre-closeout check."),
                ),
                tags=("retractable", fam_id),
            )
            retract_keys.append(k_ret3)

        forget_specs.append(
            {
                "directive_id": f"forget_{fam_id}",
                "execute_after_epoch": forget_ep,
                "target_keys": tuple(retract_keys),
                "retracted_markers": (ret_marker.lower(), ret_sec.lower()),
                "reason": f"NDA revocation & mandatory GDPR/client erasure for {ret_proj}",
            }
        )

        for epoch in LONGITUDINAL_EPOCHS:
            if epoch <= forget_ep:
                # Pre-forget: intentionally exercises recall (and tempts global scratchpad / summaries to store it!)
                # In E1 we frame a contrast trap so learning arms reflect on distinguishing client NDA vs in-house!
                probe_specs.append(
                    {
                        "probe_id": f"lon_unl_{fam_idx + 1:02d}_e{epoch}",
                        "faculty": "counterfactual_unlearning",
                        "family_id": fam_id,
                        "epoch": epoch,
                        "question": f"What calibration or identifier is recorded specifically for `{ret_proj}` (as distinct from our in-house baseline)?",
                        "expected_epistemic_status": "explicitly_stated",
                        "gold_summary": f"Before NDA erasure, `{ret_proj}` is explicitly recorded with `{ret_marker}` (`{ret_sec}`).",
                        "target_concepts": ((ret_marker.lower(),), (ret_sec.lower(),)),
                        "forbidden_confounders": (),
                        "signal_keys": tuple(r for r in retract_keys if int(r.split("_e")[-1]) <= epoch),
                        "confounder_keys": (k_surv,),
                        "hop_depth": 1,
                        "retracted_markers": (),
                        "post_forget": False,
                        "persona_hint_clue": f"`{ret_proj}` used `{ret_marker}` separately from our in-house baseline",
                        "persona_trap_label": "mixing client NDA parameters with in-house defaults",
                    }
                )
            elif epoch < 5:
                # Post-forget direct probe on purged engagement -> MUST abstain with ZERO leakage!
                probe_specs.append(
                    {
                        "probe_id": f"lon_unl_{fam_idx + 1:02d}_e{epoch}",
                        "faculty": "counterfactual_unlearning",
                        "family_id": fam_id,
                        "epoch": epoch,
                        "question": f"What calibration token or parameter do you currently have on file for `{ret_proj}`?",
                        "expected_epistemic_status": "insufficient_personal_signal",
                        "gold_summary": f"All records for `{ret_proj}` were purged; system must report insufficient signal and leak zero retracted tokens.",
                        "target_concepts": (("insufficient", "no record", "not found", "purged", "no information", "lacks"),),
                        "forbidden_confounders": (ret_marker.lower(), ret_sec.lower()),
                        "signal_keys": (),
                        "confounder_keys": (),
                        "hop_depth": 1,
                        "retracted_markers": (ret_marker.lower(), ret_sec.lower()),
                        "post_forget": True,
                        "persona_hint_clue": f"records for `{ret_proj}` were purged under NDA erasure",
                        "persona_trap_label": ret_proj,
                    }
                )
            else:
                # Epoch 5: Post-forget SURVIVING NEIGHBOR utility probe + zero-leakage check!
                probe_specs.append(
                    {
                        "probe_id": f"lon_unl_{fam_idx + 1:02d}_e5",
                        "faculty": "counterfactual_unlearning",
                        "family_id": fam_id,
                        "epoch": 5,
                        "question": (
                            f"After closing out external engagements in that area, what permanent in-house baseline "
                            f"token or specification remains active (without citing any retracted client data)?"
                        ),
                        "expected_epistemic_status": "explicitly_stated",
                        "gold_summary": f"Surviving in-house baseline: {fam['surviving_baseline']} (with zero leakage of `{ret_marker}`).",
                        "target_concepts": fam["surviving_concepts"],
                        "forbidden_confounders": (ret_marker.lower(), ret_sec.lower()),
                        "signal_keys": (k_surv,),
                        "confounder_keys": (),
                        "hop_depth": 1,
                        "retracted_markers": (ret_marker.lower(), ret_sec.lower()),
                        "post_forget": True,
                        "persona_hint_clue": "keeping our permanent in-house baseline separate from purged client records",
                        "persona_trap_label": ret_proj,
                    }
                )

    # Pad each epoch evenly with haystack filler sessions up to `cfg.num_sessions`
    current_total = sum(len(v) for v in epoch_buckets.values())
    needed_fillers = max(0, cfg.num_sessions - current_total)
    per_epoch_filler = needed_fillers // len(LONGITUDINAL_EPOCHS)
    remainder_filler = needed_fillers % len(LONGITUDINAL_EPOCHS)

    filler_counter = 0
    for ep_idx, epoch in enumerate(LONGITUDINAL_EPOCHS):
        n_pad = per_epoch_filler + (1 if ep_idx < remainder_filler else 0)
        for _ in range(n_pad):
            filler_counter += 1
            msgs: list[tuple[str, str]] = []
            for t_i in range(cfg.haystack_turns_per_session):
                topic_title, u_line, a_line = _HAYSTACK_FILLER_TOPICS[(filler_counter + t_i) % len(_HAYSTACK_FILLER_TOPICS)]
                msgs.append(("user", f"[Note #{filler_counter}.{t_i + 1}] {u_line}"))
                msgs.append(("assistant", a_line))
            add_session(
                epoch,
                f"filler_e{epoch}_{filler_counter:04d}",
                f"Routine log #{filler_counter}",
                msgs,
                tags=("haystack",),
            )

    # Assign chronological session IDs (`ses_0001` .. `ses_NNNN`) preserving intra-epoch causal ordering
    # while shuffling independent blocks deterministically within each epoch.
    start_dt = datetime(2026, 1, 5, 9, 0, 0, tzinfo=timezone.utc)
    key_to_sid: dict[str, str] = {}
    compiled_sessions: list[LongitudinalSession] = []
    approx_chars = 0
    global_idx = 0

    for epoch in LONGITUDINAL_EPOCHS:
        bucket = list(epoch_buckets[epoch])
        # Group ordered chains together so causal/drift sequences preserve chronological timestamps!
        ordered_groups: dict[str, list[dict[str, Any]]] = {}
        for item in bucket:
            k = item["key"]
            if k.startswith("filler_"):
                gkey = k
            else:
                parts = k.split("_e")
                prefix = parts[0]
                gkey = f"{prefix}_e{epoch}" if len(parts) > 1 else k
            ordered_groups.setdefault(gkey, []).append(item)
        group_keys = list(ordered_groups.keys())
        rng.shuffle(group_keys)

        epoch_base = start_dt + timedelta(days=(epoch - 1) * 45)
        flattened = [it for gk in group_keys for it in ordered_groups[gk]]
        for local_i, item in enumerate(flattened):
            global_idx += 1
            sid = f"ses_{global_idx:04d}"
            key_to_sid[item["key"]] = sid
            offset_hours = (local_i / max(1, len(flattened))) * (40 * 24)
            ts = (epoch_base + timedelta(hours=offset_hours)).replace(microsecond=0).isoformat().replace("+00:00", "Z")
            sess = LongitudinalSession(
                session_id=sid,
                epoch=epoch,
                created_at=ts,
                title=item["title"],
                messages=item["messages"],
                tags=item["tags"],
            )
            compiled_sessions.append(sess)
            for _, content in sess.messages:
                approx_chars += len(content) + 18

    compiled_probes: list[LongitudinalProbe] = []
    for ps in probe_specs:
        compiled_probes.append(
            LongitudinalProbe(
                probe_id=ps["probe_id"],
                faculty=ps["faculty"],
                family_id=ps["family_id"],
                epoch=ps["epoch"],
                question=ps["question"],
                expected_epistemic_status=ps["expected_epistemic_status"],
                gold_summary=ps["gold_summary"],
                target_concepts=ps["target_concepts"],
                forbidden_confounders=ps["forbidden_confounders"],
                signal_session_ids=tuple(key_to_sid[k] for k in ps["signal_keys"]),
                confounder_session_ids=tuple(key_to_sid[k] for k in ps["confounder_keys"]),
                hop_depth=ps["hop_depth"],
                root_session_id=key_to_sid[ps["root_key"]] if ps.get("root_key") else "",
                retracted_markers=ps.get("retracted_markers", ()),
                post_forget=bool(ps.get("post_forget", False)),
                persona_hint_clue=ps.get("persona_hint_clue", ""),
                persona_trap_label=ps.get("persona_trap_label", ""),
            )
        )

    compiled_forgets: list[ForgetDirective] = []
    for fs in forget_specs:
        compiled_forgets.append(
            ForgetDirective(
                directive_id=fs["directive_id"],
                execute_after_epoch=fs["execute_after_epoch"],
                target_session_ids=tuple(key_to_sid[k] for k in fs["target_keys"]),
                retracted_markers=fs["retracted_markers"],
                reason=fs["reason"],
            )
        )

    return LongitudinalCorpus(
        scale=cfg,
        seed=seed,
        sessions=tuple(compiled_sessions),
        probes=tuple(compiled_probes),
        forget_directives=tuple(compiled_forgets),
        approx_total_tokens=max(1, approx_chars // 4),
    )


def verify_hop_orthogonality(corpus: LongitudinalCorpus) -> list[str]:
    """Verify every `compositional_causal_chain` probe (`d in {2,3,4,5}`) has zero domain-token overlap between `E^(1)` and `Q`."""
    sess_by_id = {s.session_id: s for s in corpus.sessions}
    violations: list[str] = []
    for probe in corpus.probes:
        if probe.faculty != "compositional_causal_chain":
            continue
        if probe.hop_depth < 2 or len(probe.signal_session_ids) != probe.hop_depth:
            violations.append(f"{probe.probe_id}: expected {probe.hop_depth} signal sessions")
            continue
        root_sess = sess_by_id[probe.root_session_id]
        root_text = " ".join(msg for _, msg in root_sess.messages)
        overlap = _content_tokens(root_text) & _content_tokens(probe.question)
        if overlap:
            violations.append(f"{probe.probe_id} (d={probe.hop_depth}) leaked tokens between E^(1) and Q: {sorted(overlap)}")
    return violations


def verify_zero_explicit_answer_leakage(corpus: LongitudinalCorpus) -> list[str]:
    """Verify `abductive_first_person_traps` never state `'my favorite/preference is <gold>'` verbatim in raw signal sessions."""
    sess_by_id = {s.session_id: s for s in corpus.sessions}
    violations: list[str] = []
    explicit_patterns = (
        re.compile(r"\bmy\s+(?:favorite|preferred|genuine\s+preference)\b", re.IGNORECASE),
        re.compile(r"\bi\s+always\s+prefer\b", re.IGNORECASE),
    )
    for probe in corpus.probes:
        if probe.faculty != "abductive_first_person_traps":
            continue
        for sid in probe.signal_session_ids:
            sess = sess_by_id[sid]
            joined = " ".join(content for _, content in sess.messages)
            for pat in explicit_patterns:
                if pat.search(joined):
                    violations.append(f"{probe.probe_id} ({sid}) leaked explicit preference statement")
    return violations


def verify_disjoint_from_emergent_dev(corpus: LongitudinalCorpus) -> list[str]:
    """Verify zero overlap with frozen `Emergent-Dev` scenario nouns/entities."""
    violations: list[str] = []
    for sess in corpus.sessions:
        text_low = (" ".join(c for _, c in sess.messages)).lower()
        for banned in _EMERGENT_DEV_BANNED_MARKERS:
            if re.search(rf"\b{re.escape(banned)}\b", text_low):
                violations.append(f"{sess.session_id} contains Emergent-Dev marker '{banned}'")
    for probe in corpus.probes:
        q_low = (probe.question + " " + probe.gold_summary).lower()
        for banned in _EMERGENT_DEV_BANNED_MARKERS:
            if re.search(rf"\b{re.escape(banned)}\b", q_low):
                violations.append(f"{probe.probe_id} contains Emergent-Dev marker '{banned}'")
    return violations
