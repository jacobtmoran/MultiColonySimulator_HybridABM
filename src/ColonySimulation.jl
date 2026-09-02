"""
ColonySimulation.jl

Hybrid agent-based multi-colony growth simulator (2D): a tau-leaping stochastic
birth process on a lattice, coupled to reaction-diffusion dynamics of nutrient
and inhibitor fields, as described in Moran et al. (2026), "Minding the gap:
collective determinants of multiscale structure across interacting bacterial
colonies."

Cell division uses a friction-screened ("L_push") mechanical pushing rule: a
division that would push a contiguous chain of m occupied cells to reach the
nearest empty site is ACCEPTED with probability exp(-m / L_push); otherwise the
cell is jammed and does not divide. L_push -> Inf recovers unconditional,
infinite-range pushing.

Author: Jacob Moran
"""
module ColonySimulation

using LinearAlgebra, SparseArrays, Random, Distributions
using Printf

export SimParams, evolve_colony_nutrient_inhibitor, setup_two_colonies, 
       check_boundary_hit, find_colony_boundary_points_heterozygosity, compute_boundary_gap_distance_vectorized

"""
    SimParams

Parameters structure for colony simulation with tau-leaping, inhibitor, lineage tracking, and gap-based stopping.
Extended from mass-conserved version to include gap-based stopping parameters.
"""
mutable struct SimParams
    # Core parameters
    D_nutrient::Float64      # Nutrient diffusion coefficient
    k_u::Float64            # Nutrient consumption rate  
    u_M::Float64            # Nutrient Monod constant
    g::Float64              # Basal growth rate
    
    # Inhibitor parameters
    D_inhibitor::Float64    # Inhibitor diffusion coefficient
    k_Ig::Float64           # Growth-rate-dependent inhibitor production coefficient
    k_I0::Float64           # Baseline inhibitor production rate (growth-independent)
    I_M::Float64            # Inhibitor Monod constant for bacteriostatic effect
    gamma::Float64          # Inhibitor degradation rate constant (0.0 = no degradation)
    
    # Mass conservation control
    mass_conserved::Bool    # Whether to include inhibitor factor in nutrient consumption
    
    # Simulation control
    t2record::Vector{Float64}  # Times to record snapshots
    seed::Int               # Random seed
    savedir::String         # Save directory
    rerun_bool::Bool        # Whether to rerun existing simulations
    nutrient_threshold::Float64  # Threshold for nutrient depletion stopping condition
    
    # Boundary conditions
    boundary_type::String   # "no_flux" (von Neumann) or "fixed" (Dirichlet)
    boundary_value::Float64 # Value for fixed boundary conditions (ignored for no_flux)
    
    # Grid parameters (optional)
    nx::Int                 # Grid size x
    ny::Int                 # Grid size y
    dx::Float64             # Spatial step x
    dy::Float64             # Spatial step y
    
    # Tau-leaping parameter (computed automatically)
    tau::Float64            # Time step for tau-leaping (set to 1/max(k_u, D_nutrient, D_inhibitor))
    
    # Gap-based stopping criteria (NEW)
    gap_stability_steps::Union{Int, Nothing}        # Number of steps gap must be stable
    gap_tolerance::Union{Float64, Nothing}          # Tolerance for gap stability
    initial_colony_positions::Union{Vector{Tuple{Int,Int}}, Nothing}  # Initial positions of colonies
    
    # Population-based stopping criterion
    max_population::Union{Int, Nothing}             # Maximum population size (stop when reached)
    
    # Legacy stopping criteria (kept for compatibility)
    surrogate_growth_threshold::Union{Float64, Nothing}
    surrogate_separation_distance::Union{Float64, Nothing}
    surrogate_center_pos::Union{Tuple{Int,Int}, Nothing}
    intercolony_growth_threshold::Union{Float64, Nothing}
    intercolony_colony1_pos::Union{Tuple{Int,Int}, Nothing}
    intercolony_colony2_pos::Union{Tuple{Int,Int}, Nothing}
    intercolony_separation_distance::Union{Float64, Nothing}

    # Mechanical friction screening for pushing (L_push -> Inf = original rigid pushing)
    L_push::Float64
end

# Constructor with defaults
function SimParams(D_nutrient, k_u, u_M, g, D_inhibitor, I_M, t2record; 
                  seed=1, savedir="./results/", rerun_bool=false,
                  nutrient_threshold=1e-9, boundary_type="no_flux", boundary_value=0.0,
                  nx=100, ny=100, dx=1.0, dy=1.0,
                  gamma=0.0,            # Default to no degradation
                  mass_conserved=true,  # Default to mass-conserved behavior
                  k_Ig=0.0,             # Default to growth-independent production
                  k_I0=10.0,            # Default baseline inhibitor production rate
                  # Gap-based stopping parameters
                  gap_stability_steps=nothing, gap_tolerance=nothing, initial_colony_positions=nothing,
                  # Population-based stopping parameter
                  max_population=nothing,
                  # Legacy parameters
                  surrogate_growth_threshold=nothing, surrogate_separation_distance=nothing, surrogate_center_pos=nothing,
                  intercolony_growth_threshold=nothing, intercolony_colony1_pos=nothing, intercolony_colony2_pos=nothing, intercolony_separation_distance=nothing,
                  # Mechanical friction screening (Inf = original rigid pushing)
                  L_push=Inf)
    tau = 1.0 / max(k_u, D_nutrient, k_I0, k_Ig, D_inhibitor, gamma)
    return SimParams(D_nutrient, k_u, u_M, g, D_inhibitor, k_Ig, k_I0, I_M, gamma, mass_conserved, t2record, seed, savedir, rerun_bool,
                    nutrient_threshold, boundary_type, boundary_value, nx, ny, dx, dy, tau,
                    gap_stability_steps, gap_tolerance, initial_colony_positions,
                    max_population,
                    surrogate_growth_threshold, surrogate_separation_distance, surrogate_center_pos,
                    intercolony_growth_threshold, intercolony_colony1_pos, intercolony_colony2_pos, intercolony_separation_distance,
                    L_push)
end

# Global caches for matrices. Dict is not thread-safe under concurrent Threads.@threads mutation --
# CACHE_LOCK (ReentrantLock: setup_diffusion_matrix nests a call into get_cached_laplacian_matrix,
# which re-enters the same lock) serializes all cache reads/writes in ColonySimulation_helpers.jl.
const MATRIX_CACHE = Dict{Tuple,SparseMatrixCSC{Float64,Int}}()
const LAPLACIAN_CACHE = Dict{Tuple,SparseMatrixCSC{Float64,Int}}()
const CACHE_LOCK = ReentrantLock()

"""
    compute_hull_gap_distance_vectorized(hull1_points, hull2_points)

Vectorized computation of minimum distance between two convex hulls using broadcasting.
More efficient for larger convex hulls.
"""
function compute_hull_gap_distance_vectorized(hull1_points, hull2_points)
    if hull1_points === nothing || hull2_points === nothing
        return Inf
    end
    
    if size(hull1_points, 1) == 0 || size(hull2_points, 1) == 0
        return Inf
    end
    
    # Ensure we have at least 2 columns (x, y coordinates)
    if size(hull1_points, 2) < 2 || size(hull2_points, 2) < 2
        return Inf
    end
    
    # Extract coordinates
    x1 = hull1_points[:, 1]  # All x coordinates from hull1
    y1 = hull1_points[:, 2]  # All y coordinates from hull1
    x2 = hull2_points[:, 1]  # All x coordinates from hull2  
    y2 = hull2_points[:, 2]  # All y coordinates from hull2
    
    # Vectorized computation using broadcasting
    # Create distance matrix: each element [i,j] = distance between point i in hull1 and point j in hull2
    dx = x1 .- x2'  # Broadcasting: (n1 x 1) - (1 x n2) = (n1 x n2) matrix
    dy = y1 .- y2'  # Broadcasting: (n1 x 1) - (1 x n2) = (n1 x n2) matrix
    
    # Compute all pairwise distances at once
    distances = sqrt.(dx.^2 .+ dy.^2)  # Element-wise operations on entire matrix
    
    # Return minimum distance
    return minimum(distances)
end

"""
    find_colony_boundary_points_heterozygosity(lattice, colony_id)

Find boundary points of a colony using heterozygosity metric.
Returns points where heterozygosity x(1-x) > 0, indicating boundary cells.
"""
function find_colony_boundary_points_heterozygosity(lattice::Matrix{Float64}, colony_id::Int)
    nx, ny = size(lattice)
    boundary_points = Tuple{Int, Int}[]
    
    # Find all colony cells at once using optimized findall
    colony_indices = findall(==(Float64(colony_id)), lattice)
    
    # Vectorized boundary detection
    for idx in colony_indices
        i, j = Tuple(idx)
        # Ensure we're not on the grid boundary (need 3x3 neighborhood)
        if 2 <= i <= nx-1 && 2 <= j <= ny-1
            # Extract 3x3 neighborhood efficiently using view (no memory allocation)
            neighborhood = @view lattice[(i-1):(i+1), (j-1):(j+1)]
            
            # Count colony cells in neighborhood using optimized count function
            colony_count = count(==(Float64(colony_id)), neighborhood)
            
            # Heterozygosity computation: x(1-x) where x = fraction of neighborhood
            x = colony_count / 9
            
            # If heterozygosity > 0, this is a boundary point (not pure colony or pure background)
            if x * (1 - x) > 0
                push!(boundary_points, (i, j))
            end
        end
    end
    
    return boundary_points
end

"""
    compute_boundary_gap_distance_vectorized(boundary1, boundary2)

Compute minimum distance between two sets of boundary points using vectorized operations.
"""
function compute_boundary_gap_distance_vectorized(boundary1::Vector{Tuple{Int,Int}}, boundary2::Vector{Tuple{Int,Int}})
    if length(boundary1) == 0 || length(boundary2) == 0
        return Inf
    end
    
    # Convert to matrices for vectorized computation
    points1 = hcat([Float64(p[1]) for p in boundary1], [Float64(p[2]) for p in boundary1])  # n1 x 2
    points2 = hcat([Float64(p[1]) for p in boundary2], [Float64(p[2]) for p in boundary2])  # n2 x 2
    
    # Use vectorized distance computation
    return compute_hull_gap_distance_vectorized(points1, points2)
end

"""
    check_gap_stability(gap_distances, gap_stability_steps, gap_tolerance)

Check if gap distance has been stable for required number of steps OR if colonies have merged.
Returns (should_stop, status_message).
"""
function check_gap_stability(gap_distances, gap_stability_steps, gap_tolerance)
    if length(gap_distances) < 1
        return false, "No gap history"
    end
    
    # Check for colony merger first (gap distance ≤ 1.0 for discrete grid touching)
    current_gap = gap_distances[end]
    if current_gap <= 1.0  # Adjacent cells in discrete grid = merger
        return true, "Colonies merged (gap distance ≤ 1.0)"
    end
    
    # Check if we have enough history for stability analysis
    if length(gap_distances) < gap_stability_steps
        return false, "Not enough gap history ($(length(gap_distances))/$(gap_stability_steps))"
    end
    
    # Get the last gap_stability_steps gap distances
    recent_gaps = gap_distances[end-gap_stability_steps+1:end]
    
    # Check if all recent gaps are within tolerance of each other
    gap_range = maximum(recent_gaps) - minimum(recent_gaps)
    
    # Stop if gap range is small (gap has stabilized)
    should_stop = gap_range <= gap_tolerance
    
    status = should_stop ? "Gap stabilized (range: $(round(gap_range, digits=4)))" : "Gap still changing (range: $(round(gap_range, digits=4)))"
    
    return should_stop, status
end

"""
    calculate_growth_rate_field(lattice, nutrient, inhibitor, params)

Calculate growth rate at each position including inhibitor effects.
"""
function calculate_growth_rate_field(lattice, nutrient, inhibitor, params)
    cell_mask = abs.(lattice) .> 0
    growth_rate_field = zeros(Float64, size(lattice))

    nutrient_factor = nutrient[cell_mask] ./ (nutrient[cell_mask] .+ params.u_M)
    inhibitor_factor = params.I_M ./ (params.I_M .+ inhibitor[cell_mask])
    growth_rate_field[cell_mask] = params.g * nutrient_factor .* inhibitor_factor

    # Mechanical screening of the realized growth rate by P_push (symmetric soft pushing).
    # With L_push = Inf this multiplier is 1 in the bulk, recovering the rigid model; for finite
    # L_push it is shared with the consumption term (solve_nutrient_step) -> mass conservation.
    if isfinite(params.L_push)
        nx, ny = size(lattice)
        @inbounds for idx in CartesianIndices(lattice)
            if growth_rate_field[idx] != 0.0
                x, y = Tuple(idx)
                growth_rate_field[idx] *= compute_push_activity_2d(lattice, x, y, nx, ny, params.L_push)[1]
            end
        end
    end

    return growth_rate_field
end

"""
    draw_birth_events(lattice, nutrient, inhibitor, tau, params)

Draw random number of birth events and return per-event growth-rate weights.
"""
function draw_birth_events(lattice, nutrient, inhibitor, tau, params)
    cell_indices = findall(x -> abs(x) > 0, lattice)
    
    if isempty(cell_indices)
        return Tuple{CartesianIndex{2}, Int}[], Float64[]
    end
    
    growth_rate_field = calculate_growth_rate_field(lattice, nutrient, inhibitor, params)
    growth_rates = growth_rate_field[cell_indices]
    lambda_values = growth_rates .* tau
    
    positive_indices = lambda_values .> 0
    num_births_all = zeros(Int, length(cell_indices))
    birth_weights = Float64[]
    
    if any(positive_indices)
        lambda_positive = lambda_values[positive_indices]
        poisson_samples = [rand(Poisson(λ)) for λ in lambda_positive]
        num_births_all[positive_indices] = poisson_samples
    end
    
    birth_events = Tuple{CartesianIndex{2}, Int}[]
    for (i, num_births) in enumerate(num_births_all)
        if num_births > 0
            push!(birth_events, (cell_indices[i], num_births))
            push!(birth_weights, growth_rates[i])
        end
    end
    
    return birth_events, birth_weights
end

# =============================================================================
# SIMULATION FUNCTIONS
# =============================================================================

# Constants for direction handling
const DIRECTIONS = [(0, 1), (0, -1), (1, 0), (-1, 0),    # Von Neumann
                   (1, 1), (1, -1), (-1, 1), (-1, -1)]   # Diagonals

"""
    find_available_directions(lattice, x, y, nx, ny)

Find available directions for cell division.
"""
function find_available_directions(lattice, x, y, nx, ny)
    available_directions = Int[]
    
    for (i, (dx, dy)) in enumerate(DIRECTIONS)
        new_x, new_y = x + dx, y + dy
        if new_x >= 1 && new_x <= nx && new_y >= 1 && new_y <= ny
            push!(available_directions, i)
        end
    end
    
    return available_directions
end

"""
    apply_boundary_conditions(x, y, nx, ny)

Apply boundary conditions (simple clipping for now).
"""
function apply_boundary_conditions(x, y, nx, ny)
    x_bounded = max(1, min(x, nx))
    y_bounded = max(1, min(y, ny))
    return x_bounded, y_bounded
end

"""
    create_ray(x, y, dx, dy, nx, ny, max_length)

Create a ray of positions in a given direction.
"""
function create_ray(x, y, dx, dy, nx, ny, max_length)
    x_ray = Int[]
    y_ray = Int[]
    
    for i in 1:max_length
        new_x = x + i * dx
        new_y = y + i * dy
        
        if new_x >= 1 && new_x <= nx && new_y >= 1 && new_y <= ny
            push!(x_ray, new_x)
            push!(y_ray, new_y)
        else
            break
        end
    end
    
    return x_ray, y_ray
end

"""
    evolve_colony_nutrient_inhibitor(lattice0, nutrient0, inhibitor0, initial_positions, params) 
    -> (lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj, gap_distances, gap_distances_recorded, times_recorded)

Simulation function where lineage is encoded directly in lattice values (cell value = colony ID).

Returns:
- lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj: Trajectory matrices at recording times
- gap_distances: Full gap distance trajectory (every simulation timestep)
- gap_distances_recorded: Gap distances at the same time points as the trajectory matrices
- times_recorded: Times corresponding to the recorded trajectory snapshots
"""
function evolve_colony_nutrient_inhibitor(lattice0::Matrix{Float64}, nutrient0::Matrix{Float64}, 
                                                   inhibitor0::Matrix{Float64}, initial_positions::Vector{Tuple{Int,Int}}, params::SimParams)
    # Setup save directory
    if !isdir(params.savedir)
        mkpath(params.savedir)
    end
    
    # Set random seed
    Random.seed!(params.seed)
    
    # Initialize
    nx, ny = size(lattice0)
    lattice_t = copy(lattice0)
    nutrient_t = copy(nutrient0)
    inhibitor_t = copy(inhibitor0)
    
    # NOTE: lattice_t now directly encodes lineage (cell value = colony ID)
    # No separate lineage matrix needed!
    
    # Initialize time
    t = 0.0
    iter = 1
    tsnap = length(params.t2record)
    
    # Storage arrays (note: no lineage_traj needed!)
    lattice_traj = zeros(nx, ny, tsnap)
    nutrient_traj = zeros(nx, ny, tsnap)
    inhibitor_traj = zeros(nx, ny, tsnap)
    growth_rate_traj = zeros(nx, ny, tsnap)
    times_recorded = Float64[]
    
    # Gap-based stopping tracking
    gap_distances = Float64[]  # Full gap distance trajectory (every timestep)
    gap_distances_recorded = Float64[]  # Subsampled gap distances (only at recording times)
    initial_gap = compute_initial_gap_distance(lattice0, initial_positions)
    push!(gap_distances, initial_gap)
    push!(gap_distances_recorded, initial_gap)
    
    # Record initial state
    lattice_traj[:, :, 1] = lattice_t
    nutrient_traj[:, :, 1] = nutrient_t
    inhibitor_traj[:, :, 1] = inhibitor_t
    growth_rate_traj[:, :, 1] = calculate_growth_rate_field(lattice_t, nutrient_t, inhibitor_t, params)
    push!(times_recorded, t)
    
    next_record_idx = 2
    record_time = next_record_idx <= tsnap ? params.t2record[next_record_idx] : Inf
    
    max_time = params.t2record[end]
    total_growth_events = 0
    
    # Main evolution loop - FIXED: Continue until gap stabilizes OR max time reached
    # Only stop on max_time if gap stability parameters are not provided
    gap_based_stopping_enabled = !isnothing(params.gap_stability_steps) && !isnothing(params.gap_tolerance)
    
    while true  # Continue until gap stabilizes or explicit break
        # Step 1: Draw random number of birth events based on CURRENT fields
        birth_events, birth_event_weights = draw_birth_events(lattice_t, nutrient_t, inhibitor_t, params.tau, params)
        
        # Step 2: Update nutrient and inhibitor fields for time step tau
        nutrient_t = update_nutrient_field_tau_step(nutrient_t, lattice_t, inhibitor_t, params.tau, params)
        inhibitor_t = update_inhibitor_field_tau_step(inhibitor_t, lattice_t, nutrient_t, params.tau, params)
        
        # Step 3: Apply birth events (with lineage propagation)
        if !isempty(birth_events)
            lattice_t = apply_birth_events(lattice_t, birth_events, birth_event_weights, nx, ny, params.L_push)
            total_growth_events += length(birth_events)
        end
        
        # Update time
        t += params.tau
        
        # Check boundary hit condition FIRST (highest priority)
        if check_boundary_hit(lattice_t)
            println("Boundary-hit stopping triggered at t=$(round(t, digits=2))")
            
            # Record final boundary-hit state
            if next_record_idx > size(lattice_traj, 3)
                tsnap += 1
                lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj = 
                    expand_trajectory_arrays!(lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj, tsnap)
            end
            
            if next_record_idx <= size(lattice_traj, 3)
                lattice_traj[:, :, next_record_idx] = lattice_t
                nutrient_traj[:, :, next_record_idx] = nutrient_t
                inhibitor_traj[:, :, next_record_idx] = inhibitor_t
                growth_rates = calculate_growth_rate_field(lattice_t, nutrient_t, inhibitor_t, params)
                growth_rate_traj[:, :, next_record_idx] = growth_rates
                push!(times_recorded, t)
                # Still need to compute gap distance even for boundary hit
                gap_distance = compute_current_gap_distance(lattice_t)
                push!(gap_distances, gap_distance)
                push!(gap_distances_recorded, gap_distance)
                next_record_idx += 1
            end
            
            break  # Exit main loop - boundary reached
        end
        
        # Check gap-based stopping condition SECOND (if enabled and no boundary hit)
        gap_distance = compute_current_gap_distance(lattice_t)
        push!(gap_distances, gap_distance)
        
        if gap_based_stopping_enabled
            should_stop, status = check_gap_stability(gap_distances, params.gap_stability_steps, params.gap_tolerance)
            
            if should_stop
                println("Gap-based stopping triggered at t=$(round(t, digits=2)): $status")
                
                # Expand arrays if needed to accommodate final state
                if next_record_idx > size(lattice_traj, 3)
                    tsnap += 1  # Just add one more slot for final state
                    lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj = 
                        expand_trajectory_arrays!(lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj, tsnap)
                end
                
                # Record the TRUE final state when stopping criterion is met
                if next_record_idx <= size(lattice_traj, 3)
                    lattice_traj[:, :, next_record_idx] = lattice_t
                    nutrient_traj[:, :, next_record_idx] = nutrient_t
                    inhibitor_traj[:, :, next_record_idx] = inhibitor_t
                    growth_rates = calculate_growth_rate_field(lattice_t, nutrient_t, inhibitor_t, params)
                    growth_rate_traj[:, :, next_record_idx] = growth_rates
                    push!(times_recorded, t)  # Record the ACTUAL stopping time
                    push!(gap_distances_recorded, gap_distance)  # Record gap distance at this time point
                    next_record_idx += 1
                end
                
                break  # Exit main loop - gap has stabilized
            end
        end
        
        # Check population-based stopping condition THIRD (if enabled)
        if !isnothing(params.max_population)
            current_population = sum(lattice_t .> 0)
            
            if current_population >= params.max_population
                println("Population-based stopping triggered at t=$(round(t, digits=2)): population=$current_population >= $(params.max_population)")
                
                # Record final state when population threshold is reached
                if next_record_idx > size(lattice_traj, 3)
                    tsnap += 1
                    lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj = 
                        expand_trajectory_arrays!(lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj, tsnap)
                end
                
                if next_record_idx <= size(lattice_traj, 3)
                    lattice_traj[:, :, next_record_idx] = lattice_t
                    nutrient_traj[:, :, next_record_idx] = nutrient_t
                    inhibitor_traj[:, :, next_record_idx] = inhibitor_t
                    growth_rates = calculate_growth_rate_field(lattice_t, nutrient_t, inhibitor_t, params)
                    growth_rate_traj[:, :, next_record_idx] = growth_rates
                    push!(times_recorded, t)
                    push!(gap_distances_recorded, gap_distance)
                    next_record_idx += 1
                end
                
                break  # Exit main loop - population threshold reached
            end
        end
        
        # Check time-based stopping ONLY if gap-based stopping is not enabled
        if !gap_based_stopping_enabled && t >= max_time
            println("Time-based stopping at t=$(round(t, digits=2)) (max_time=$(max_time))")
            
            # Record final state at max time
            if next_record_idx > size(lattice_traj, 3)
                tsnap += 1
                lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj = 
                    expand_trajectory_arrays!(lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj, tsnap)
            end
            
            if next_record_idx <= size(lattice_traj, 3)
                lattice_traj[:, :, next_record_idx] = lattice_t
                nutrient_traj[:, :, next_record_idx] = nutrient_t
                inhibitor_traj[:, :, next_record_idx] = inhibitor_t
                growth_rates = calculate_growth_rate_field(lattice_t, nutrient_t, inhibitor_t, params)
                growth_rate_traj[:, :, next_record_idx] = growth_rates
                push!(times_recorded, t)
                push!(gap_distances_recorded, gap_distance)
                next_record_idx += 1
            end
            
            break  # Exit main loop - max time reached
        end
        
        # Record snapshots at specified times
        if t >= record_time && next_record_idx <= tsnap
            lattice_traj[:, :, next_record_idx] = lattice_t
            nutrient_traj[:, :, next_record_idx] = nutrient_t
            inhibitor_traj[:, :, next_record_idx] = inhibitor_t
            growth_rates = calculate_growth_rate_field(lattice_t, nutrient_t, inhibitor_t, params)
            growth_rate_traj[:, :, next_record_idx] = growth_rates
            push!(times_recorded, t)
            push!(gap_distances_recorded, gap_distance)  # Record gap distance at this time point
            
            next_record_idx += 1
            record_time = next_record_idx <= tsnap ? params.t2record[next_record_idx] : Inf
        end
        
        # Expand arrays if needed
        if next_record_idx > size(lattice_traj, 3)
            tsnap *= 2
            lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj = 
                expand_trajectory_arrays!(lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj, tsnap)
        end
    end
    
    # Trim arrays to actual recorded times
    n_recorded = length(times_recorded)
    lattice_traj = lattice_traj[:, :, 1:n_recorded]
    nutrient_traj = nutrient_traj[:, :, 1:n_recorded]
    inhibitor_traj = inhibitor_traj[:, :, 1:n_recorded]
    growth_rate_traj = growth_rate_traj[:, :, 1:n_recorded]
    
    println("Evolution completed: $total_growth_events birth events, final time: $(round(t, digits=2))")
    
    return lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj, gap_distances, gap_distances_recorded, times_recorded
end

"""
    apply_birth_events(lattice, birth_events, birth_weights, nx, ny)

Apply birth events with lineage encoded directly in lattice values.
Birth events are expanded to individual divisions and then executed in a
random weighted order.
"""
function apply_birth_events(lattice::Matrix{Float64}, birth_events::Vector{Tuple{CartesianIndex{2}, Int}}, birth_weights::Vector{Float64}, nx::Int, ny::Int, L_push::Float64=Inf)
    if length(birth_events) != length(birth_weights)
        error("Birth events and birth weights must have the same length")
    end

    expanded_events = Tuple{CartesianIndex{2}, Int}[]
    expanded_weights = Float64[]

    for (event_idx, (cell_idx, num_births)) in enumerate(birth_events)
        for _ in 1:num_births
            push!(expanded_events, (cell_idx, 1))
            push!(expanded_weights, birth_weights[event_idx])
        end
    end

    if isempty(expanded_events)
        return copy(lattice)
    end

    event_order = sample_without_replacement_weighted(collect(1:length(expanded_events)), expanded_weights, length(expanded_events))
    new_lattice = copy(lattice)
    
    for event_idx in event_order
        cell_idx, _ = expanded_events[event_idx]
        i, j = Tuple(cell_idx)
        if new_lattice[i, j] > 0  # Cell exists
            parent_colony_id = Int(new_lattice[i, j])  # Extract colony ID from lattice value
            new_lattice = perform_cell_event(new_lattice, i, j, parent_colony_id, nx, ny, L_push)
        end
    end
    
    return new_lattice
end

"""
    perform_cell_event(lattice, x, y, parent_colony_id, nx, ny)

Perform cell division with lineage encoded in lattice values.
"""
function perform_cell_event(lattice::Matrix{Float64}, x::Int, y::Int, parent_colony_id::Int, nx::Int, ny::Int, L_push::Float64=Inf)
    # Finite L_push: symmetric soft pushing -- the realized growth rate already carries the P_push
    # factor, so a sampled birth that reaches here always pushes; the direction is drawn in
    # proportion to the screened weights accw (blocked directions get 0), and the chain is shoved.
    if isfinite(L_push)
        return perform_screened_division(lattice, x, y, parent_colony_id, nx, ny, L_push)
    end

    # Rigid limit (L_push = Inf): original post-hoc behavior.
    # Find available directions
    available_directions = find_available_directions(lattice, x, y, nx, ny)

    if isempty(available_directions)
        return lattice  # No space to divide
    end
    
    # Choose a direction weighted by the number of cells already present along that ray
    available_direction_vectors = [DIRECTIONS[direction] for direction in available_directions]
    direction_weights = calculate_direction_weights(lattice, x, y, available_direction_vectors)
    chosen_idx = rand(Categorical(direction_weights))
    direction = available_directions[chosen_idx]
    dx, dy = DIRECTIONS[direction]
    new_x, new_y = x + dx, y + dy
    
    # Apply boundary conditions
    new_x, new_y = apply_boundary_conditions(new_x, new_y, nx, ny)
    
    if lattice[new_x, new_y] == 0
        # Empty space - just place new cell
        new_lattice = copy(lattice)
        new_lattice[new_x, new_y] = Float64(parent_colony_id)  # Daughter inherits colony ID
        return new_lattice
    else
        # Need to push cells
        return perform_division_with_pushing(lattice, x, y, direction, parent_colony_id, nx, ny, L_push)
    end
end

"""
    perform_screened_division(lattice, x, y, parent_colony_id, nx, ny, L_push)

Soft-pushing division (finite L_push). Choose a direction in proportion to the screened weights
`accw` (∝ w_dir · exp(-m_dir/L_push), blocked directions get 0), then shove the `m_dir`-cell chain
outward by one. Reachability/chain lengths are recomputed from the CURRENT lattice; a fully blocked
cell has P_push = 0 and is never sampled (its growth rate was 0), so this always succeeds.
"""
function perform_screened_division(lattice::Matrix{Float64}, x::Int, y::Int, parent_colony_id::Int,
                                   nx::Int, ny::Int, L_push::Float64)
    _, dirs, accw = compute_push_activity_2d(lattice, x, y, nx, ny, L_push)
    s = sum(accw)
    s <= 0.0 && return lattice

    r = rand() * s
    cum = 0.0
    chosen = length(accw)
    for k in eachindex(accw)
        cum += accw[k]
        if r <= cum
            chosen = k
            break
        end
    end

    dx, dy, m = dirs[chosen]
    new_lattice = copy(lattice)
    if m == 0
        new_lattice[x + dx, y + dy] = Float64(parent_colony_id)
    else
        # shove the contiguous chain of m occupied cells outward by one, into the empty site
        for i in m:-1:1
            new_lattice[x + (i+1)*dx, y + (i+1)*dy] = lattice[x + i*dx, y + i*dy]
        end
        new_lattice[x + dx, y + dy] = Float64(parent_colony_id)
    end
    # parent stays at (x, y)
    return new_lattice
end

"""
    perform_division_with_pushing(lattice, x, y, direction, parent_colony_id, nx, ny)

Perform division with cell pushing, encoding lineage in lattice values.
"""
function perform_division_with_pushing(lattice::Matrix{Float64}, x::Int, y::Int, direction::Int,
                                                parent_colony_id::Int, nx::Int, ny::Int, L_push::Float64=Inf)
    new_lattice = copy(lattice)

    # Create ray in chosen direction
    dx, dy = DIRECTIONS[direction]
    x_ray, y_ray = create_ray(x, y, dx, dy, nx, ny, max(nx, ny))

    if !isempty(x_ray)
        # Find the first empty space in the ray
        empty_pos = findfirst(i -> new_lattice[x_ray[i], y_ray[i]] == 0, 1:length(x_ray))

        if isnothing(empty_pos)
            # No empty space found - cannot divide (ray is full)
            return lattice
        elseif empty_pos == 1
            # First position is empty - just place parent there (no chain to push)
            new_lattice[x_ray[1], y_ray[1]] = Float64(parent_colony_id)
        else
            # Pushing a contiguous chain of m = empty_pos-1 occupied cells.
            # Friction screening: accept the push with probability exp(-m / L_push);
            # otherwise the cell is jammed and does not divide this event.
            # L_push = Inf -> exp(0) = 1 -> always accept (original rigid pushing).
            m = empty_pos - 1
            if rand() > exp(-m / L_push)
                return lattice  # jammed by friction: no division
            end
            # Push only the block of filled cells (up to empty_pos-1) one step forward
            # This preserves the block while freeing up position 1
            for i in (empty_pos-1):-1:1
                new_lattice[x_ray[i+1], y_ray[i+1]] = lattice[x_ray[i], y_ray[i]]
            end
            # Place parent cell at ray[1] (first position in ray)
            new_lattice[x_ray[1], y_ray[1]] = Float64(parent_colony_id)
        end
    end

    # Place daughter cell at original parent position
    new_lattice[x, y] = Float64(parent_colony_id)

    return new_lattice
end

"""
    extract_colony_positions_by_lattice(lattice)

Extract cell positions for each colony based on lattice values (colony ID).
"""
function extract_colony_positions_by_lattice(lattice::Matrix{Float64})
    colony_positions = Dict{Int, Vector{Tuple{Int, Int}}}()
    
    for i in 1:size(lattice, 1)
        for j in 1:size(lattice, 2)
            if lattice[i, j] > 0  # Cell present
                colony_id = Int(lattice[i, j])
                if !haskey(colony_positions, colony_id)
                    colony_positions[colony_id] = Tuple{Int, Int}[]
                end
                push!(colony_positions[colony_id], (i, j))
            end
        end
    end
    
    return colony_positions
end

"""
    compute_initial_gap_distance(lattice0, initial_positions)

Compute initial gap distance between colonies.
"""
function compute_initial_gap_distance(lattice0::Matrix{Float64}, initial_positions::Vector{Tuple{Int,Int}})
    if length(initial_positions) < 2
        return Inf
    end
    
    # For initial case, just compute distance between initial positions
    pos1 = initial_positions[1]
    pos2 = initial_positions[2]
    dx = pos1[1] - pos2[1]
    dy = pos1[2] - pos2[2]
    return sqrt(dx^2 + dy^2)
end

"""
    compute_current_gap_distance(lattice)

Compute current gap distance between colony convex hulls using lattice encoding.
"""
function compute_current_gap_distance(lattice::Matrix{Float64})
    """
    Boundary-based gap distance computation using heterozygosity.
    More biologically accurate than convex hull approach.
    """
    
    # Extract colony positions using the module's working function
    try
        colony_positions = extract_colony_positions_by_lattice(lattice)
        
        if length(colony_positions) < 2
            return Inf  # Less than 2 colonies
        end
        
        colony_ids = sort(collect(keys(colony_positions)))
        if length(colony_ids) < 2
            return Inf  # Less than 2 distinct colonies
        end
        
        # Get boundary points for first two colonies using heterozygosity
        boundary1 = find_colony_boundary_points_heterozygosity(lattice, colony_ids[1])
        boundary2 = find_colony_boundary_points_heterozygosity(lattice, colony_ids[2])
        
        if length(boundary1) == 0 || length(boundary2) == 0
            return Inf  # No boundary points found
        end
        
        # Compute minimum distance between boundary point sets
        return compute_boundary_gap_distance_vectorized(boundary1, boundary2)
        
    catch e
        # Complete fallback - return Inf if everything fails
        # Such errors will be apparent in the final results and can be investigated post-hoc if needed
        return Inf
    end
end

"""
    expand_trajectory_arrays!(lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj, tsnap)

Expand trajectory arrays when needed.
"""
function expand_trajectory_arrays!(lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj, tsnap)
    nx, ny = size(lattice_traj, 1), size(lattice_traj, 2)
    
    # Create new arrays
    new_lattice_traj = zeros(nx, ny, tsnap)
    new_nutrient_traj = zeros(nx, ny, tsnap)
    new_inhibitor_traj = zeros(nx, ny, tsnap)
    new_growth_rate_traj = zeros(nx, ny, tsnap)
    
    # Copy existing data
    old_size = size(lattice_traj, 3)
    new_lattice_traj[:, :, 1:old_size] = lattice_traj
    new_nutrient_traj[:, :, 1:old_size] = nutrient_traj
    new_inhibitor_traj[:, :, 1:old_size] = inhibitor_traj
    new_growth_rate_traj[:, :, 1:old_size] = growth_rate_traj
    
    return new_lattice_traj, new_nutrient_traj, new_inhibitor_traj, new_growth_rate_traj
end

"""
    setup_two_colonies(nx, ny, colony1_pos, colony2_pos, nutrient_concentration, inhibitor_concentration)

Setup initial conditions for two colonies with lineage encoded directly in lattice.
"""
function setup_two_colonies(nx::Int, ny::Int, colony1_pos::Tuple{Int,Int}, colony2_pos::Tuple{Int,Int}, 
                                     nutrient_concentration::Float64, inhibitor_concentration::Float64)
    # Initialize lattice with colony IDs as values
    lattice = zeros(Float64, nx, ny)
    lattice[colony1_pos[1], colony1_pos[2]] = 1.0  # Colony 1
    lattice[colony2_pos[1], colony2_pos[2]] = 2.0  # Colony 2
    
    # Initialize chemical fields
    nutrient = fill(nutrient_concentration, nx, ny)
    inhibitor = fill(inhibitor_concentration, nx, ny)
    
    return lattice, nutrient, inhibitor
end

include("ColonySimulation_helpers.jl")

end  # module ColonySimulation