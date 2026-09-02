#!/usr/bin/env julia
# =============================================================================
# HPC Sweep Script (SLURM job-array task), r=2 x gamma(L_I) extension
# =============================================================================
# Companion to hpc_sweep_v2/ -- SAME r=2 model (k_I0=10=k_u, I_M=5.0), SAME u0 x
# gap0 grids, SAME grid/L_push/rate constants, SAME LEAN save format. The one new
# axis is gamma, swept via L_I in {50, 3} (in addition to the L_I=100 already
# covered by hpc_sweep_v2's own r=2 scripts) -- mirroring the L-scale gamma
# convention used for the preprint's 2D sweep (gamma = D/L^2-style) and the 1D
# notebooks' `gamma_from(D_I, scale) = D_I/scale^2` convention.
#
# THIS IS A SLURM JOB-ARRAY TASK: one call of this script runs CLUMP_SIZE
# simulations IN PARALLEL (one per thread), not just one. Grouping simulations
# this way keeps each array task's own wall-clock time about the same as a
# single simulation (they run concurrently, not sequentially) while cutting the
# total number of submitted array tasks by a factor of CLUMP_SIZE -- e.g. at
# CLUMP_SIZE=2 the two tiers together need only ~2520 array tasks instead of
# 5040, comfortably fitting under a single sbatch-all-at-once submission on
# clusters with a ~5000 submitted-jobs-per-account cap (see
# generate_slurm_submissions_gamma.jl). $SLURM_ARRAY_TASK_ID selects which BLOCK
# of CLUMP_SIZE (u0, gap0, L_I, seed) combos to run, out of a combo list built
# the SAME way in every task of the array (deterministic ordering -- no external
# index file needed). Two arrays are generated (see generate_job_scripts_gamma.jl):
#   tier "__TIER_LABEL__" -- u0 in __U0_LIST__
# =============================================================================

using Pkg

# --- EDIT FOR YOUR CLUSTER: path to the module source directory ---
const SRC_PATH = "/home/jtmoran/julia_colony_simulation_cleaned_2026_07/src"
push!(LOAD_PATH, SRC_PATH)
Pkg.activate(dirname(SRC_PATH))   # activate the PROJECT ROOT, not the submission dir -- see hpc_sweep_v2

using ColonySimulation
const CS = ColonySimulation
using Serialization
using Statistics
using Dates
using Base.Threads
using Printf

# =============================================================================
# THIS TIER'S u0 GRID (placeholder filled in by generate_job_scripts_gamma.jl)
# =============================================================================
const TIER_LABEL = "__TIER_LABEL__"
const U0_VALUES  = __U0_LIST__

# How many simulations each array task runs in parallel (one per thread). Must
# match --cpus-per-task in the generated .slurm file and `julia --threads=...`.
const CLUMP_SIZE = 2

# =============================================================================
# FIXED r=2 MODEL (matches hpc_sweep_v2 exactly)
# =============================================================================
const K_U_FOR_MODEL = 10.0
const FIXED_R    = 2
const FIXED_K_I0 = K_U_FOR_MODEL
const FIXED_I_M  = 5.0

# =============================================================================
# NEW AXIS: gamma via L_I in {50, 3} (L_I=100 already covered by hpc_sweep_v2)
# =============================================================================
const D_FOR_GAMMA = 5.0
const LI_VALUES = [50.0, 3.0]
gamma_from_LI(L_I) = D_FOR_GAMMA / L_I^2

# =============================================================================
# CONSTANTS (identical to hpc_sweep_v2/sweep_template.jl)
# =============================================================================
const GRID_SIZE   = 250
const L_PUSH      = 5.0
const D_NUTRIENT  = 5.0
const D_INHIBITOR = 5.0
const K_U         = 10.0
const U_M         = 1.0
const G           = 1.0
const K_IG        = 0.0
const MASS_CONSERVED = false

const STABILITY_WINDOW_TIME = 100.0
const GAP_TOLERANCE         = 1.0
const MAX_POPULATION = round(Int, 0.9 * GRID_SIZE^2)

const RECORDING_INTERVAL = 50.0
const RECORDING_HORIZON  = 5000.0
const RECORDING_TIMES = collect(0.0:RECORDING_INTERVAL:RECORDING_HORIZON)

const GAP0_VALUES = collect(25:5:90)   # same as hpc_sweep_v2
const NUM_REPLICATES = 10
const REPLICATE_SEEDS = 1:NUM_REPLICATES

# =============================================================================
# OUTPUT -- SAME directory as hpc_sweep_v2 so all r=2 data (L_I=100,50,3) lives
# together; filenames carry an LI tag so these never collide with the existing
# L_I=100 files (which predate this L_I tag and don't carry one).
# =============================================================================
const BASE_OUTPUT_DIR = "/scratch/zamanlh_root/zamanlh0/jtmoran/2026_07_matched_u0gap0_results"
const DATA_DIR = joinpath(BASE_OUTPUT_DIR, "data")
mkpath(DATA_DIR)

# =============================================================================
# HELPERS (identical to hpc_sweep_v2)
# =============================================================================
function make_initial_state(nx, ny, gap0, u0)
    lattice   = zeros(Float64, nx, ny)
    nutrient  = fill(u0, nx, ny)
    inhibitor = zeros(Float64, nx, ny)
    cx, cy = div(nx, 2), div(ny, 2)
    offset = div(gap0, 2)
    c1 = (cx - offset, cy)
    c2 = (cx + offset, cy)
    lattice[c1[1], c1[2]] = 1.0
    lattice[c2[1], c2[2]] = 2.0
    return lattice, nutrient, inhibitor, c1, c2
end

function generate_filename(u0, r, L_I, gap0, rep)
    u0_str  = replace(@sprintf("%.1f", u0),  "." => "p")
    li_str  = replace(@sprintf("%g", L_I), "." => "p")
    gap_str = @sprintf("%02d", gap0)
    rep_str = @sprintf("%02d", rep)
    return "twoCol_r$(r)_LI$(li_str)_uo$(u0_str)_gap$(gap_str)_rep$(rep_str).jls"
end

simulation_exists(filename) = isfile(joinpath(DATA_DIR, filename))

# =============================================================================
# BUILD THE FULL COMBO LIST FOR THIS TIER (deterministic order -- every task in
# this tier's array builds the SAME list and just indexes into it)
# =============================================================================
all_combos = [(u0=u0, gap0=g, L_I=li, rep=i, seed=s)
              for u0 in U0_VALUES for g in GAP0_VALUES for li in LI_VALUES for (i, s) in enumerate(REPLICATE_SEEDS)]
if length(all_combos) % CLUMP_SIZE != 0
    error("tier $TIER_LABEL: $(length(all_combos)) combos not evenly divisible by CLUMP_SIZE=$CLUMP_SIZE")
end
const TOTAL_TASKS = div(length(all_combos), CLUMP_SIZE)

# =============================================================================
# RUN ONE SIMULATION (one combo) -- called once per thread within a task.
# Wrapped in try/catch (matching hpc_sweep_v2's pattern) so a failure in one
# combo cannot crash its clump-mate's still-running simulation on another
# thread -- each combo's outcome is independent and separately logged/counted.
# =============================================================================
function run_one_combo(c, lk)
    gamma_val = gamma_from_LI(c.L_I)
    filename = generate_filename(c.u0, FIXED_R, c.L_I, c.gap0, c.rep)
    if simulation_exists(filename)
        lock(lk) do; println("[SKIP] $filename already exists"); end
        return :skip
    end

    try
        lattice0, nutrient0, inhibitor0, c1, c2 = make_initial_state(GRID_SIZE, GRID_SIZE, c.gap0, c.u0)

        tau = 1.0 / max(K_U, D_NUTRIENT, FIXED_K_I0, K_IG, D_INHIBITOR, gamma_val)
        gap_stability_steps = round(Int, STABILITY_WINDOW_TIME / tau)

        params = CS.SimParams(
            D_NUTRIENT, K_U, U_M, G, D_INHIBITOR, FIXED_I_M, RECORDING_TIMES;
            seed=c.seed, nx=GRID_SIZE, ny=GRID_SIZE,
            gamma=gamma_val, mass_conserved=MASS_CONSERVED,
            k_Ig=K_IG, k_I0=FIXED_K_I0, boundary_type="no_flux",
            gap_stability_steps=gap_stability_steps,
            gap_tolerance=GAP_TOLERANCE,
            initial_colony_positions=[c1, c2],
            max_population=MAX_POPULATION,
            L_push=L_PUSH
        )

        lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj,
            gap_distances, gap_distances_recorded, times_recorded =
            CS.evolve_colony_nutrient_inhibitor(lattice0, nutrient0, inhibitor0, [c1, c2], params)

        # --- LEAN SAVE (identical shape to hpc_sweep_v2) ---
        result = (
            final_lattice   = lattice_traj[:, :, end],
            final_nutrient  = nutrient_traj[:, :, end],
            final_inhibitor = inhibitor_traj[:, :, end],
            gap_distances          = gap_distances,
            gap_distances_recorded = gap_distances_recorded,
            times_recorded         = times_recorded,
            final_time             = times_recorded[end],
            final_gap              = gap_distances[end],
            final_npop             = count(>(0.0), lattice_traj[:, :, end]),
        )

        payload = (
            filename = filename,
            parameters = Dict(
                "u0"=>c.u0, "r"=>FIXED_R, "k_I0"=>FIXED_K_I0, "I_M"=>FIXED_I_M,
                "k_Ig"=>K_IG, "L_I"=>c.L_I, "gamma"=>gamma_val, "gap0"=>c.gap0,
                "replicate"=>c.rep, "seed"=>c.seed,
                "grid_size"=>GRID_SIZE, "L_push"=>L_PUSH,
                "D_nutrient"=>D_NUTRIENT, "D_inhibitor"=>D_INHIBITOR, "k_u"=>K_U, "u_M"=>U_M, "g"=>G,
                "mass_conserved"=>MASS_CONSERVED,
                "gap_stability_steps"=>gap_stability_steps, "gap_tolerance"=>GAP_TOLERANCE,
                "stability_window_time"=>STABILITY_WINDOW_TIME, "tau"=>tau,
                "max_population"=>MAX_POPULATION,
            ),
            result = result
        )

        serialize(joinpath(DATA_DIR, filename), payload)
        lock(lk) do
            println("[DONE] $filename  final_gap=$(result.final_gap)  final_time=$(result.final_time)")
        end
        return :done
    catch e
        lock(lk) do
            println("[FAIL] $filename - $e")
        end
        return :fail
    end
end

# =============================================================================
# MAIN -- run CLUMP_SIZE simulations in parallel, selected by $SLURM_ARRAY_TASK_ID
# =============================================================================
task_id = parse(Int, ENV["SLURM_ARRAY_TASK_ID"])
if task_id < 1 || task_id > TOTAL_TASKS
    error("SLURM_ARRAY_TASK_ID=$task_id out of range 1:$TOTAL_TASKS for tier $TIER_LABEL")
end
block_start = (task_id - 1) * CLUMP_SIZE + 1
block = all_combos[block_start:(block_start + CLUMP_SIZE - 1)]

println("="^80)
println("Colony Simulation HPC job-array task -- tier=$TIER_LABEL  task=$task_id/$TOTAL_TASKS  (threads=$(nthreads()))")
for c in block
    println("  u0=$(c.u0)  gap0=$(c.gap0)  L_I=$(c.L_I) (gamma=$(gamma_from_LI(c.L_I)))  rep=$(c.rep)  seed=$(c.seed)")
end
println("Start: ", Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))
println("="^80)

lk = ReentrantLock()
statuses = Vector{Symbol}(undef, length(block))
Threads.@threads for i in 1:length(block)
    statuses[i] = run_one_combo(block[i], lk)
end

n_done = count(==(:done), statuses); n_skip = count(==(:skip), statuses); n_fail = count(==(:fail), statuses)
println("Task summary: done=$n_done skip=$n_skip fail=$n_fail  (of $(length(block)) combos)")
println("End: ", Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))
println("="^80)

# Exit non-zero if any combo in this task failed, so SLURM/sacct correctly reports this array
# task as FAILED rather than COMPLETED -- each combo's own try/catch above keeps a bad combo from
# crashing its clump-mate, but the task as a whole should still surface as a failure for triage.
n_fail > 0 && exit(1)
