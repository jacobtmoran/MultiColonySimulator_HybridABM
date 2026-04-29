#!/usr/bin/env julia
# HPC Sweep Script for Colony Simulation
# Fixed: u_0, k_Ig, k_I0, gamma
# Varies: separation distances, replicates (parallel)

using Pkg
Pkg.activate(".")
push!(LOAD_PATH, "/home/jtmoran/julia_colony_simulation_cleaned/src")

using ColonySimulation
using Serialization
using Statistics
using Dates
using Base.Threads
using Printf

println("="^80)
println("Colony Simulation HPC Sweep Script")
println("="^80)
println("Threads: ", nthreads())
println("Start: ", Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))
println()

# Fixed parameters (replaced by generator)
const FIXED_U0 = __U0_VALUE__
const FIXED_K_IG = __K_IG_VALUE__
const FIXED_K_I0 = __K_I0_VALUE__
const FIXED_GAMMA = __GAMMA_VALUE__

println("Fixed parameters:")
println("  u_0: $FIXED_U0")
println("  k_Ig: $FIXED_K_IG")
println("  k_I0: $FIXED_K_I0")
println("  gamma: $FIXED_GAMMA")
println()

# Simulation parameters
const GRID_SIZE = __GRID_SIZE_VALUE__
const D_NUTRIENT = 5.0
const D_INHIBITOR = 5.0
const K_U = 10.0
const U_M = 1.0
const G = 1.0
const I_M = 1.0
const MASS_CONSERVED = false

# Gap-based stopping
const GAP_STABILITY_STEPS = 10000
const GAP_TOLERANCE = 0.0
const MERGER_THRESHOLD = 1.0
const RECORDING_INTERVAL = 50.0
const MAX_SIMULATION_TIME = 10000.0
const RECORDING_TIMES = collect(0.0:RECORDING_INTERVAL:MAX_SIMULATION_TIME)

# Sweep parameters
const SEPARATION_DISTANCES = collect(20:5:75)
const NUM_REPLICATES = 10
const REPLICATE_SEEDS = 1:NUM_REPLICATES

println("Sweep: $(length(SEPARATION_DISTANCES)) separations × $NUM_REPLICATES replicates")
println()

# Output directories (HPC paths)
const BASE_OUTPUT_DIR = "/scratch/zamanlh_root/zamanlh0/jtmoran/2026_04_08_results"
const DATA_DIR = joinpath(BASE_OUTPUT_DIR, "data")

mkpath(DATA_DIR)

println("Output:")
println("  Data: $DATA_DIR")
println()

# Setup function
function setup_two_colonies(nx, ny, separation, u0)
    lattice = zeros(Float64, nx, ny)
    nutrient = fill(u0, nx, ny)
    inhibitor = zeros(Float64, nx, ny)
    
    cx, cy = div(nx, 2), div(ny, 2)
    offset = div(separation, 2)
    
    lattice[cx - offset, cy] = 1
    lattice[cx + offset, cy] = 2
    
    return lattice, nutrient, inhibitor, (cx - offset, cy), (cx + offset, cy)
end

# Filename generator
function generate_filename(u0, k_ig, k_i0, gamma, sep, rep)
    k_ig_str = @sprintf("%.0f", k_ig)
    k_i0_str = @sprintf("%.1f", k_i0)
    gamma_str = @sprintf("%.6f", gamma)
    u0_str = @sprintf("%.1f", u0)
    sep_str = @sprintf("%.0f", sep)
    rep_str = @sprintf("%.0f", rep)
    return "nonConserv_kig$(k_ig_str)_kio$(k_i0_str)_gam$(gamma_str)_uo$(u0_str)_sep$(sep_str)_rep$(rep_str).jls"
end

# Check if exists
function simulation_exists(filename)
    return isfile(joinpath(DATA_DIR, filename))
end

# Run single simulation
function run_single_simulation(sep, rep, seed)
    filename = generate_filename(FIXED_U0, FIXED_K_IG, FIXED_K_I0, FIXED_GAMMA, sep, rep)
    
    if simulation_exists(filename)
        println("  [SKIP] $filename")
        return (success=true, skipped=true, filename=filename)
    end
    
    try
        println("  [START] $filename")
        
        lattice0, nutrient0, inhibitor0, colony1_pos, colony2_pos = setup_two_colonies(
            GRID_SIZE, GRID_SIZE, sep, FIXED_U0
        )
        
        params = ColonySimulation.SimParams(
            D_NUTRIENT, K_U, U_M, G, D_INHIBITOR, I_M, RECORDING_TIMES;
            seed=seed, nx=GRID_SIZE, ny=GRID_SIZE,
            gamma=FIXED_GAMMA, mass_conserved=MASS_CONSERVED,
            k_Ig=FIXED_K_IG, k_I0=FIXED_K_I0,
            gap_stability_steps=GAP_STABILITY_STEPS,
            gap_tolerance=GAP_TOLERANCE,
            initial_colony_positions=[colony1_pos, colony2_pos]
        )
        
        lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj, gap_distances, gap_distances_recorded, times_recorded = ColonySimulation.evolve_colony_nutrient_inhibitor(
            lattice0, nutrient0, inhibitor0, [colony1_pos, colony2_pos], params
        )
        
        result = (
            lattice=lattice_traj,
            nutrient=nutrient_traj,
            inhibitor=inhibitor_traj,
            growth_rate=growth_rate_traj,
            gap_distances=gap_distances,
            gap_distances_recorded=gap_distances_recorded,
            times_recorded=times_recorded
        )
        
        simulation_result = (
            filename=filename,
            parameters=Dict(
                "u0" => FIXED_U0, "k_Ig" => FIXED_K_IG, "k_I0" => FIXED_K_I0,
                "gamma" => FIXED_GAMMA, "separation" => sep, "replicate" => rep,
                "seed" => seed, "mass_conserved" => MASS_CONSERVED,
                "grid_size" => GRID_SIZE, "D_nutrient" => D_NUTRIENT,
                "D_inhibitor" => D_INHIBITOR
            ),
            result=result
        )
        
        serialize(joinpath(DATA_DIR, filename), simulation_result)
        
        println("  [DONE] $filename")
        
        return (success=true, skipped=false, filename=filename)
        
    catch e
        println("  [FAIL] $filename - $e")
        return (success=false, skipped=false, filename=filename, error=e)
    end
end

# Main execution
println("="^80)
println("STARTING SWEEP")
println("="^80)
println()

all_combinations = []
for sep in SEPARATION_DISTANCES
    for (rep_idx, seed) in enumerate(REPLICATE_SEEDS)
        push!(all_combinations, (sep=sep, rep=rep_idx, seed=seed))
    end
end

total_sims = length(all_combinations)
println("Total simulations: $total_sims")
println()

completed_count = Threads.Atomic{Int}(0)
skipped_count = Threads.Atomic{Int}(0)
failed_count = Threads.Atomic{Int}(0)
results_lock = ReentrantLock()

start_time = time()

Threads.@threads for i in 1:length(all_combinations)
    combo = all_combinations[i]
    result = run_single_simulation(combo.sep, combo.rep, combo.seed)
    
    lock(results_lock) do
        if result.success
            Threads.atomic_add!(completed_count, 1)
            if result.skipped
                Threads.atomic_add!(skipped_count, 1)
            end
        else
            Threads.atomic_add!(failed_count, 1)
        end
        
        total_processed = completed_count[] + failed_count[]
        if total_processed % 5 == 0 || total_processed == total_sims
            elapsed = time() - start_time
            progress_pct = round(100 * total_processed / total_sims, digits=1)
            eta_mins = total_processed > 0 ? (total_sims - total_processed) * elapsed / total_processed / 60 : 0
            
            println()
            println("  Progress: [$total_processed/$total_sims] $progress_pct%")
            println("  Completed: $(completed_count[]) | Skipped: $(skipped_count[]) | Failed: $(failed_count[])")
            println("  ETA: $(round(eta_mins, digits=1)) min")
            println()
        end
    end
end

total_time = time() - start_time

println()
println("="^80)
println("SWEEP COMPLETED")
println("="^80)
println("Time: $(round(total_time/60, digits=2)) min")
println("Completed: $(completed_count[] - skipped_count[])")
println("Skipped: $(skipped_count[])")
println("Failed: $(failed_count[])")
println()
println("Fixed params: u_0=$FIXED_U0, k_Ig=$FIXED_K_IG, k_I0=$FIXED_K_I0, gamma=$FIXED_GAMMA")
println()
println("Results: $DATA_DIR")
println("End: ", Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))
println("="^80)
