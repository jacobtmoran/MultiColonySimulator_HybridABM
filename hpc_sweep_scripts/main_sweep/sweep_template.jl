#!/usr/bin/env julia
# =============================================================================
# HPC Sweep Script (v2) -- matched-u0 x gap0 sweep, ColonySimulation
# =============================================================================
# Fixed per script (filled in by generate_job_scripts_v2.jl):
#   u_0, r (=k_I0/I_M), k_I0, I_M, gamma
# Varies within this script (parallel over threads):
#   gap0 (initial colony separation) x replicate seeds
#
# Model scenarios (set by the generator):
#   r = 0  -> nutrient-only   (k_I0 = 0,      I_M = 1.0 [unused], gamma = 0)
#   r = 2  -> inhibitor-on    (k_I0 = 10=k_u, I_M = 5.0,          gamma = D/L_I^2)
#   r = 3  -> inhibitor-on    (k_I0 = 10=k_u, I_M = 3.3333...,    gamma = D/L_I^2)
#
# Stopping criterion (SAME for both model scenarios -- model-agnostic, built into
# the module's check_gap_stability): a run stops when the colonies MERGE (gap <= 1)
# OR the gap STABILIZES (gap range <= gap_tolerance over the trailing
# gap_stability_steps raw steps). The stability window is 100 TIME-UNITS, which the
# module counts in raw tau-leaping steps: with tau = 1/max(rates) = 0.1, that is
# 1000 steps. (NB: this reproduces the "100tau"-labelled runs in
# fig_shortwindow_trajectories.png; that label was really a 100 time-unit / 1000-step
# window, NOT 100 steps.) Boundary-hit and a max_population backstop guarantee termination.
# =============================================================================

using Pkg

# --- EDIT FOR YOUR CLUSTER: path to the module source directory ---
const SRC_PATH = "/home/jtmoran/julia_colony_simulation_cleaned_2026_07/src"
push!(LOAD_PATH, SRC_PATH)

# Activate the PROJECT ROOT (parent of src/), not the submission directory -- "." depends on
# $SLURM_SUBMIT_DIR and silently creates an empty environment if that dir has no Project.toml,
# which is missing dependencies like Distributions. Run `Pkg.instantiate()` once on the cluster
# for this project before submitting jobs (concurrent instantiate across 54 parallel jobs can race).
Pkg.activate(dirname(SRC_PATH))

using ColonySimulation
const CS = ColonySimulation
using Serialization
using Statistics
using Dates
using Base.Threads
using Printf

println("="^80)
println("Colony Simulation HPC Sweep (v2, Lpush) -- matched-u0 x gap0")
println("="^80)
println("Threads: ", nthreads())
println("Start: ", Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))
println()

# =============================================================================
# FIXED PARAMETERS (this script) -- placeholders replaced by the generator
# =============================================================================
const FIXED_U0    = __U0_VALUE__
const FIXED_R     = __R_VALUE__       # 0 (nutrient-only), 2, or 3  -- provenance/label
const FIXED_K_I0  = __K_I0_VALUE__    # 0.0 (nutonly) or 10.0 (=k_u)
const FIXED_I_M   = __I_M_VALUE__     # nutonly: 1.0 (unused); r2: 5.0; r3: 3.3333333333
const FIXED_GAMMA = __GAMMA_VALUE__   # nutonly: 0.0; inhibitor: D/L_I^2

# =============================================================================
# CONSTANTS (same across the whole sweep)
# =============================================================================
const GRID_SIZE   = __GRID_SIZE_VALUE__   # 250
const L_PUSH      = __L_PUSH_VALUE__       # 5.0 (mechanical screening length)
const D_NUTRIENT  = 5.0
const D_INHIBITOR = 5.0
const K_U         = 10.0
const U_M         = 1.0
const G           = 1.0
const K_IG        = 0.0                     # growth-coupled inhibitor production OFF (baseline k_I0 only)
const MASS_CONSERVED = false

# --- Adaptive gap-stability stopping criterion (100 time-unit window, tol = 1 lattice unit) ---
# tau replicates the module's internal formula: 1/max(k_u, D_nut, k_I0, k_Ig, D_inh, gamma) = 0.1
const TAU = 1.0 / max(K_U, D_NUTRIENT, FIXED_K_I0, K_IG, D_INHIBITOR, FIXED_GAMMA)
const STABILITY_WINDOW_TIME = 100.0                       # window duration in TIME-UNITS (~100 generations)
const GAP_STABILITY_STEPS   = round(Int, STABILITY_WINDOW_TIME / TAU)  # raw steps = window/tau = 1000
const GAP_TOLERANCE         = 1.0                          # <= 1 lattice unit range over the window

# --- Safety backstop: guarantees termination if a run neither merges nor stabilizes ---
const MAX_POPULATION = round(Int, 0.9 * GRID_SIZE^2)    # ~55000 on a 250x250 lattice

# --- Recording: snapshots at these times (arrays auto-expand if a run runs longer) ---
const RECORDING_INTERVAL = 50.0
const RECORDING_HORIZON  = 5000.0
const RECORDING_TIMES = collect(0.0:RECORDING_INTERVAL:RECORDING_HORIZON)

# =============================================================================
# SWEEP DIMENSIONS (within this script)
# =============================================================================
const GAP0_VALUES    = collect(25:5:90)   # 25,30,...,90  (14 values)
const NUM_REPLICATES = 10
const REPLICATE_SEEDS = 1:NUM_REPLICATES

println("Fixed: u0=$FIXED_U0  r=$FIXED_R  k_I0=$FIXED_K_I0  I_M=$FIXED_I_M  gamma=$FIXED_GAMMA")
println("tau=$TAU -> gap_stability_steps=$GAP_STABILITY_STEPS raw steps (= $(STABILITY_WINDOW_TIME) time-unit window), gap_tolerance=$GAP_TOLERANCE")
println("Grid: $(GRID_SIZE)x$(GRID_SIZE), L_push=$L_PUSH, max_population backstop=$MAX_POPULATION")
println("Sweep: $(length(GAP0_VALUES)) gap0 x $NUM_REPLICATES seeds = $(length(GAP0_VALUES)*NUM_REPLICATES) sims")
println()

# =============================================================================
# OUTPUT (EDIT FOR YOUR CLUSTER)
# =============================================================================
const BASE_OUTPUT_DIR = "/scratch/zamanlh_root/zamanlh0/jtmoran/2026_07_matched_u0gap0_results"
const DATA_DIR = joinpath(BASE_OUTPUT_DIR, "data")
mkpath(DATA_DIR)
println("Output data dir: $DATA_DIR")
println()

# =============================================================================
# HELPERS
# =============================================================================
# Local initial-state builder (named distinctly to avoid clashing with the module's
# exported setup_two_colonies). Colonies seeded along the x-axis, separated by gap0.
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

function generate_filename(u0, r, gap0, rep)
    u0_str  = replace(@sprintf("%.1f", u0),  "." => "p")
    gap_str = @sprintf("%02d", gap0)
    rep_str = @sprintf("%02d", rep)
    return "twoCol_r$(r)_uo$(u0_str)_gap$(gap_str)_rep$(rep_str).jls"
end

simulation_exists(filename) = isfile(joinpath(DATA_DIR, filename))

# =============================================================================
# RUN ONE SIMULATION
# =============================================================================
function run_single_simulation(gap0, rep, seed)
    filename = generate_filename(FIXED_U0, FIXED_R, gap0, rep)
    if simulation_exists(filename)
        println("  [SKIP] $filename"); return (success=true, skipped=true)
    end
    try
        lattice0, nutrient0, inhibitor0, c1, c2 = make_initial_state(GRID_SIZE, GRID_SIZE, gap0, FIXED_U0)

        params = CS.SimParams(
            D_NUTRIENT, K_U, U_M, G, D_INHIBITOR, FIXED_I_M, RECORDING_TIMES;
            seed=seed, nx=GRID_SIZE, ny=GRID_SIZE,
            gamma=FIXED_GAMMA, mass_conserved=MASS_CONSERVED,
            k_Ig=K_IG, k_I0=FIXED_K_I0, boundary_type="no_flux",
            gap_stability_steps=GAP_STABILITY_STEPS,
            gap_tolerance=GAP_TOLERANCE,
            initial_colony_positions=[c1, c2],
            max_population=MAX_POPULATION,
            L_push=L_PUSH
        )

        lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj,
            gap_distances, gap_distances_recorded, times_recorded =
            CS.evolve_colony_nutrient_inhibitor(lattice0, nutrient0, inhibitor0, [c1, c2], params)

        # --- LEAN SAVE: final fields + full gap trajectory + provenance (NOT full spatiotemporal
        #     field trajectories -- keeps ~0.5-1 MB/sim instead of tens of MB). Backend roughness
        #     analysis uses final_lattice; stability can be re-verified from gap_distances. ---
        result = (
            final_lattice   = lattice_traj[:, :, end],
            final_nutrient  = nutrient_traj[:, :, end],
            final_inhibitor = inhibitor_traj[:, :, end],
            gap_distances          = gap_distances,           # per raw step (full resolution)
            gap_distances_recorded = gap_distances_recorded,  # subsampled at recording times
            times_recorded         = times_recorded,
            final_time             = times_recorded[end],
            final_gap              = gap_distances[end],
            final_npop             = count(>(0.0), lattice_traj[:, :, end]),
        )

        payload = (
            filename = filename,
            parameters = Dict(
                "u0"=>FIXED_U0, "r"=>FIXED_R, "k_I0"=>FIXED_K_I0, "I_M"=>FIXED_I_M,
                "k_Ig"=>K_IG, "gamma"=>FIXED_GAMMA, "gap0"=>gap0, "replicate"=>rep, "seed"=>seed,
                "grid_size"=>GRID_SIZE, "L_push"=>L_PUSH,
                "D_nutrient"=>D_NUTRIENT, "D_inhibitor"=>D_INHIBITOR, "k_u"=>K_U, "u_M"=>U_M, "g"=>G,
                "mass_conserved"=>MASS_CONSERVED,
                "gap_stability_steps"=>GAP_STABILITY_STEPS, "gap_tolerance"=>GAP_TOLERANCE,
                "stability_window_time"=>STABILITY_WINDOW_TIME, "tau"=>TAU,
                "max_population"=>MAX_POPULATION,
            ),
            result = result
        )

        serialize(joinpath(DATA_DIR, filename), payload)
        return (success=true, skipped=false)
    catch e
        println("  [FAIL] $filename - $e")
        return (success=false, skipped=false)
    end
end

# =============================================================================
# MAIN
# =============================================================================
all_combos = [(gap0=g, rep=i, seed=s) for g in GAP0_VALUES for (i, s) in enumerate(REPLICATE_SEEDS)]
total = length(all_combos)
println("Total simulations in this job: $total\n")

completed = Threads.Atomic{Int}(0); skipped = Threads.Atomic{Int}(0); failed = Threads.Atomic{Int}(0)
lk = ReentrantLock(); t0 = time()

Threads.@threads for i in 1:total
    c = all_combos[i]
    res = run_single_simulation(c.gap0, c.rep, c.seed)
    lock(lk) do
        if res.success
            Threads.atomic_add!(completed, 1)
            res.skipped && Threads.atomic_add!(skipped, 1)
        else
            Threads.atomic_add!(failed, 1)
        end
        done = completed[] + failed[]
        if done % 10 == 0 || done == total
            el = time() - t0
            eta = done > 0 ? (total - done) * el / done / 60 : 0
            @printf("  [%d/%d] %.1f%%  completed=%d skipped=%d failed=%d  ETA=%.1f min\n",
                done, total, 100done/total, completed[], skipped[], failed[], eta)
        end
    end
end

println()
println("="^80)
println("JOB COMPLETE  (u0=$FIXED_U0, r=$FIXED_R)")
println("  time=$(round((time()-t0)/60, digits=2)) min | completed=$(completed[]-skipped[]) skipped=$(skipped[]) failed=$(failed[])")
println("  data: $DATA_DIR")
println("  End: ", Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))
println("="^80)
