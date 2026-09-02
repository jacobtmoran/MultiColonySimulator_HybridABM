#!/usr/bin/env julia
# =============================================================================
# Generate job-array scripts for the r=2 x gamma(L_I) extension sweep
# =============================================================================
# u0 grid, gap0 grid, seeds all match hpc_sweep_v2 exactly (r=2 model only).
# New axis: gamma via L_I in {50, 3} (L_I=100 is already covered by hpc_sweep_v2
# itself, so it is NOT repeated here).
#
# u0 (18) x gap0 (14) x L_I (2) x seeds (10) = 5040 simulations -- far too many
# to give each its own literal script+slurm file pair (10,080 files; thousands
# of individual sbatch calls would likely hit per-user queued-job limits on most
# clusters). Instead this generates ONE script PER TIME TIER; each tier becomes
# a SLURM job array (--array=1-N), where every array task runs CLUMP_SIZE
# simulations in parallel (one per thread, see sweep_template_gamma_array.jl).
# This cuts total array tasks by a factor of CLUMP_SIZE (5040 -> 2520 at
# CLUMP_SIZE=2), small enough for both tiers to be submitted together in one
# shot on a cluster with a ~5000 submitted-jobs-per-account cap, while each
# task's own wall-clock time stays about the same as a single simulation
# (concurrent, not sequential) -- only cpus-per-task and mem scale with
# CLUMP_SIZE, not --time. Tasks within a tier share a single, tier-appropriate
# --time request.
#
# TIME-REQUEST GRADIENT, physically motivated (see sweep_template_gamma_array.jl
# and notebooks/gap_formation_mechanism_walkthrough.ipynb for the underlying
# exact traveling-wave result u0 - u_inf = k_u/g):
#   kappa_inf(u0) = (u0 - k_u/g) / (u0 - k_u/g + u_M)   -- front nutrient throttle
#   For u0 well above the nutrient-stall threshold (u0 >> k_u/g = 10), kappa_inf
#   -> 1 and fronts close/arrest quickly -- these are the FAST ("saturated") sims.
#   For u0 close to or below the threshold, kappa_inf -> 0 (or the traveling-wave
#   estimate doesn't apply at all): fronts move slowly, take much longer to
#   either merge or settle into a stable gap, and can run close to the full
#   RECORDING_HORIZON (5000 time-units) -- these are the SLOW ("near-threshold")
#   sims. gap0 has a real but much smaller effect (merge time ~ gap0/v), which
#   is why the split below is primarily driven by u0, not gap0.
#
#   TIER 1 "near_threshold": u0 <= 2*k_u/g = 20 (kappa_inf <~ 0.5, or undefined
#     below the threshold) -- conservatively budgeted for the FULL horizon.
#   TIER 2 "saturated": u0 > 20 (kappa_inf >~ 0.94) -- budgeted from the
#     kappa_inf-based closing-time estimate at the slowest (u0=25, gap0=90) combo
#     in this tier.
#
# IMPORTANT CALIBRATION CAVEAT: the model-time-units -> real-wall-clock-minutes
# conversion (SEC_PER_TIMEUNIT below) is a rough back-of-envelope estimate
# derived from a single anchor point in hpc_sweep_v2's own SLURM comment ("low-u0
# jobs are the slowest, ~2-3h for a 140-sim/36-thread job"), NOT a real profiling
# measurement on this cluster. A generous SAFETY_FACTOR is applied on top. Please
# sanity-check actual wall-clock usage after the first batch of array tasks
# completes (`sacct -j <jobid> --format=JobID,Elapsed,MaxRSS`) and tighten/loosen
# TIER1_TIME/TIER2_TIME below if needed.
# =============================================================================

using Printf

# ---- must match hpc_sweep_v2 / sweep_template_gamma_array.jl ----
const K_U = 10.0; const U_M = 1.0; const G = 1.0; const L_PUSH = 5.0
const GRID_SIZE = 250
const D_FOR_GAMMA = 5.0
const LI_VALUES = [50.0, 3.0]
const GAP0_VALUES = collect(25:5:90)
const NUM_REPLICATES = 10
const RECORDING_HORIZON = 5000.0
const STABILITY_WINDOW_TIME = 100.0
const CLUMP_SIZE = 2   # must match sweep_template_gamma_array.jl's CLUMP_SIZE

const U0_VALUES = [2.0, 3.0, 4.0, 5.0, 7.0, 9.0, 10.0, 11.0, 13.0, 15.0,
                   25.0, 50.0, 75.0, 100.0, 125.0, 150.0, 200.0, 300.0]

const NEAR_THRESHOLD_CUTOFF = 2 * K_U / G   # = 20.0
const U0_TIER1 = filter(u0 -> u0 <= NEAR_THRESHOLD_CUTOFF, U0_VALUES)   # near-threshold, slow
const U0_TIER2 = filter(u0 -> u0 >  NEAR_THRESHOLD_CUTOFF, U0_VALUES)   # saturated, fast

# ---- rough wall-clock calibration (see caveat above) ----
const SEC_PER_TIMEUNIT = 0.6
const SAFETY_FACTOR     = 3.0
const OVERHEAD_MIN       = 15.0   # fixed per-task Julia startup/precompile/scheduling overhead

function kappa_inf(u0)
    denom = u0 - K_U / G
    return denom <= 0 ? 0.0 : denom / (denom + U_M)
end

# worst-case model-time-units needed for the SLOWEST combo in tier2 (largest gap0,
# smallest u0 in that tier); tier1 is conservatively budgeted at the full horizon.
function tier2_worst_case_minutes()
    u0_worst = minimum(U0_TIER2); gap0_worst = maximum(GAP0_VALUES)
    ki = kappa_inf(u0_worst)
    t_close_est = gap0_worst / (2 * G * L_PUSH * ki)
    tu = min(t_close_est + STABILITY_WINDOW_TIME, RECORDING_HORIZON)
    return tu * SEC_PER_TIMEUNIT / 60 * SAFETY_FACTOR + OVERHEAD_MIN
end

function tier1_worst_case_minutes()
    tu = RECORDING_HORIZON   # near/at threshold: no clean closing-time estimate applies
    return tu * SEC_PER_TIMEUNIT / 60 * SAFETY_FACTOR + OVERHEAD_MIN
end

# round up to a clean SLURM bucket
function round_up_slurm_time(raw_minutes)
    buckets_min = [30, 60, 120, 240, 480]
    for b in buckets_min
        raw_minutes <= b && return b
    end
    return buckets_min[end]
end

# Tier2's raw estimate (~18 min) rounds to a 30-min bucket, which is uncomfortably tight for a
# real cluster job once module-load/filesystem/scheduling variance is accounted for -- floor it
# at 60 min as a deliberate extra safety cushion beyond the formula.
const TIER2_TIME_MIN = max(60, round_up_slurm_time(tier2_worst_case_minutes()))
const TIER1_TIME_MIN = round_up_slurm_time(tier1_worst_case_minutes())   # -> 240

function slurm_time_string(minutes)
    h = div(minutes, 60); m = minutes % 60
    return @sprintf("%02d:%02d:00", h, m)
end

function n_combos(u0_list)
    return length(u0_list) * length(GAP0_VALUES) * length(LI_VALUES) * NUM_REPLICATES
end

function n_tasks(u0_list)
    nc = n_combos(u0_list)
    nc % CLUMP_SIZE == 0 || error("$(nc) combos not evenly divisible by CLUMP_SIZE=$CLUMP_SIZE")
    return div(nc, CLUMP_SIZE)
end

function generate_one(tier_label, u0_list, walltime_str, script_dir)
    template = read(joinpath(script_dir, "sweep_template_gamma_array.jl"), String)
    s = template
    s = replace(s, "__TIER_LABEL__" => tier_label)
    s = replace(s, "__U0_LIST__"    => string(u0_list))   # Julia array literal, e.g. [2.0, 3.0, ...]
    # Marker lines consumed by generate_slurm_submissions_gamma.jl -- keeps the walltime request and
    # array size in sync with this file's own calculation instead of being hand-duplicated elsewhere.
    # Inserted right after the shebang line so the shebang stays valid on line 1.
    shebang, rest = split(s, "\n"; limit=2)
    s = shebang * "\n# PLANNED_WALLTIME: $(walltime_str)\n# ARRAY_TASKS: $(n_tasks(u0_list))\n" * rest
    name = "sweep_gamma_$(tier_label).jl"
    open(joinpath(script_dir, name), "w") do f; write(f, s); end
    return name
end

function main()
    script_dir = @__DIR__
    println("="^80)
    println("r=2 x gamma(L_I) extension: job-array script generator")
    println("="^80)
    println("L_I values (new): $LI_VALUES  (L_I=100 already covered by hpc_sweep_v2)")
    println("u0 grid (18): $U0_VALUES")
    println("CLUMP_SIZE=$CLUMP_SIZE simulations run in parallel per array task (must match sweep_template_gamma_array.jl)")
    println("  TIER1 near_threshold (u0 <= $NEAR_THRESHOLD_CUTOFF): $U0_TIER1")
    println("    -> $(n_combos(U0_TIER1)) simulations -> $(n_tasks(U0_TIER1)) array tasks")
    println("  TIER2 saturated      (u0 >  $NEAR_THRESHOLD_CUTOFF): $U0_TIER2")
    println("    -> $(n_combos(U0_TIER2)) simulations -> $(n_tasks(U0_TIER2)) array tasks")
    println("gap0 grid (14): $GAP0_VALUES")
    println("seeds: $NUM_REPLICATES")
    println()
    println("Time budget (rough calibration -- see caveat in file header; unaffected by CLUMP_SIZE")
    println("since clumped sims run concurrently, not sequentially):")
    println("  TIER1 raw estimate = $(round(tier1_worst_case_minutes(), digits=1)) min -> requesting $(slurm_time_string(TIER1_TIME_MIN))")
    println("  TIER2 raw estimate = $(round(tier2_worst_case_minutes(), digits=1)) min -> requesting $(slurm_time_string(TIER2_TIME_MIN))")
    println()

    n1 = generate_one("tier1_near_threshold", U0_TIER1, slurm_time_string(TIER1_TIME_MIN), script_dir)
    n2 = generate_one("tier2_saturated",      U0_TIER2, slurm_time_string(TIER2_TIME_MIN), script_dir)
    println("  ✓ $n1  ($(n_tasks(U0_TIER1)) array tasks)")
    println("  ✓ $n2  ($(n_tasks(U0_TIER2)) array tasks)")

    println()
    println("="^80)
    total_tasks = n_tasks(U0_TIER1) + n_tasks(U0_TIER2)
    total_sims  = n_combos(U0_TIER1) + n_combos(U0_TIER2)
    println("GENERATED 2 job-array scripts. TOTAL simulations: $total_sims  TOTAL array tasks: $total_tasks")
    println("Next: run generate_slurm_submissions_gamma.jl to create the .slurm array files.")
    println("="^80)
end

main()
