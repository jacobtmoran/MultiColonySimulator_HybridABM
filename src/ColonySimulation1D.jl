"""
ColonySimulation1D.jl

One-dimensional Julia implementation for colony simulation with tau-leaping,
reaction-diffusion dynamics, lineage tracking, and gap-based stopping criteria.
"""
module ColonySimulation1D

using LinearAlgebra, SparseArrays, Random, Distributions
using Printf

export SimParams, evolve_colony_nutrient_inhibitor, setup_single_colony, setup_two_colonies,
       check_boundary_hit, find_colony_boundary_points_heterozygosity, compute_boundary_gap_distance_vectorized

mutable struct SimParams
    D_nutrient::Float64
    k_u::Float64
    u_M::Float64
    g::Float64
    D_inhibitor::Float64
    k_Ig::Float64
    k_I0::Float64
    I_M::Float64
    gamma::Float64
    mass_conserved::Bool
    t2record::Vector{Float64}
    seed::Int
    savedir::String
    rerun_bool::Bool
    nutrient_threshold::Float64
    boundary_type::String
    boundary_value::Float64
    nx::Int
    dx::Float64
    tau::Float64
    gap_stability_steps::Union{Int, Nothing}
    gap_tolerance::Union{Float64, Nothing}
    initial_colony_positions::Union{Vector{Int}, Nothing}
    max_population::Union{Int, Nothing}
    surrogate_growth_threshold::Union{Float64, Nothing}
    surrogate_separation_distance::Union{Float64, Nothing}
    surrogate_center_pos::Union{Int, Nothing}
    intercolony_growth_threshold::Union{Float64, Nothing}
    intercolony_colony1_pos::Union{Int, Nothing}
    intercolony_colony2_pos::Union{Int, Nothing}
    intercolony_separation_distance::Union{Float64, Nothing}
    L_push::Float64
end

function SimParams(D_nutrient, k_u, u_M, g, D_inhibitor, I_M, t2record;
                  seed=1, savedir="./results/", rerun_bool=false,
                  nutrient_threshold=1e-9, boundary_type="no_flux", boundary_value=0.0,
                  nx=100, dx=1.0,
                  gamma=0.0, mass_conserved=true,
                  k_Ig=0.0, k_I0=10.0,
                  gap_stability_steps=nothing, gap_tolerance=nothing, initial_colony_positions=nothing,
                  max_population=nothing,
                  surrogate_growth_threshold=nothing, surrogate_separation_distance=nothing, surrogate_center_pos=nothing,
                  intercolony_growth_threshold=nothing, intercolony_colony1_pos=nothing, intercolony_colony2_pos=nothing, intercolony_separation_distance=nothing,
                  L_push=Inf)
    tau = 1.0 / max(k_u, D_nutrient, k_I0, k_Ig, D_inhibitor, gamma)
    return SimParams(D_nutrient, k_u, u_M, g, D_inhibitor, k_Ig, k_I0, I_M, gamma, mass_conserved, t2record, seed, savedir, rerun_bool,
                     nutrient_threshold, boundary_type, boundary_value, nx, dx, tau,
                     gap_stability_steps, gap_tolerance, initial_colony_positions,
                     max_population,
                     surrogate_growth_threshold, surrogate_separation_distance, surrogate_center_pos,
                     intercolony_growth_threshold, intercolony_colony1_pos, intercolony_colony2_pos, intercolony_separation_distance,
                     L_push)
end

const MATRIX_CACHE = Dict{Tuple,Any}()
const LAPLACIAN_CACHE = Dict{Tuple,Any}()

include("ColonySimulation1D_helpers.jl")

function calculate_growth_rate_field(lattice::AbstractVector, nutrient::AbstractVector,
                                     inhibitor::AbstractVector, params)
    growth_rate_field = zeros(Float64, length(lattice))
    cell_mask = abs.(lattice) .> 0

    if any(cell_mask)
        nutrient_factor = nutrient[cell_mask] ./ (nutrient[cell_mask] .+ params.u_M)
        inhibitor_factor = params.I_M ./ (params.I_M .+ inhibitor[cell_mask])
        growth_rate_field[cell_mask] = params.g .* nutrient_factor .* inhibitor_factor
    end

    # Mechanical screening of the realized growth rate (symmetric soft pushing). With
    # L_push = Inf this multiplier is 1 in the bulk, recovering the rigid model exactly.
    if isfinite(params.L_push)
        nx = length(lattice)
        @inbounds for x in 1:nx
            if growth_rate_field[x] != 0.0
                growth_rate_field[x] *= compute_push_activity(lattice, x, nx, params.L_push)[1]
            end
        end
    end

    return growth_rate_field
end

function draw_birth_events(lattice::AbstractVector, nutrient::AbstractVector, inhibitor::AbstractVector,
                           tau::Float64, params)
    cell_indices = findall(x -> abs(x) > 0, lattice)

    if isempty(cell_indices)
        return Tuple{Int, Int}[], Float64[]
    end

    growth_rate_field = calculate_growth_rate_field(lattice, nutrient, inhibitor, params)
    growth_rates = growth_rate_field[cell_indices]
    lambda_values = growth_rates .* tau

    positive_indices = lambda_values .> 0
    num_births_all = zeros(Int, length(cell_indices))
    birth_weights = Float64[]

    if any(positive_indices)
        poisson_samples = [rand(Poisson(λ)) for λ in lambda_values[positive_indices]]
        num_births_all[positive_indices] = poisson_samples
    end

    birth_events = Tuple{Int, Int}[]
    for (i, num_births) in enumerate(num_births_all)
        if num_births > 0
            push!(birth_events, (cell_indices[i], num_births))
            push!(birth_weights, growth_rates[i])
        end
    end

    return birth_events, birth_weights
end

const DIRECTIONS = (-1, 1)

function find_available_directions(lattice::AbstractVector, x::Int, nx::Int)
    available_directions = Int[]
    for direction in DIRECTIONS
        new_x = x + direction
        if new_x >= 1 && new_x <= nx
            push!(available_directions, direction)
        end
    end
    return available_directions
end

function apply_boundary_conditions(x::Int, nx::Int)
    return max(1, min(x, nx))
end

function create_ray(x::Int, dx::Int, nx::Int, max_length::Int)
    x_ray = Int[]
    for i in 1:max_length
        new_x = x + i * dx
        if new_x >= 1 && new_x <= nx
            push!(x_ray, new_x)
        else
            break
        end
    end
    return x_ray
end

function apply_birth_events(lattice::Vector{Float64}, birth_events::Vector{Tuple{Int, Int}},
                            birth_weights::Vector{Float64}, nx::Int, L_push::Float64=Inf)
    if length(birth_events) != length(birth_weights)
        error("Birth events and birth weights must have the same length")
    end

    expanded_events = Tuple{Int, Int}[]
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
        if new_lattice[cell_idx] > 0
            parent_colony_id = Int(new_lattice[cell_idx])
            new_lattice = perform_cell_event(new_lattice, cell_idx, parent_colony_id, nx, L_push)
        end
    end

    return new_lattice
end

function perform_cell_event(lattice::Vector{Float64}, x::Int, parent_colony_id::Int, nx::Int, L_push::Float64=Inf)
    if isfinite(L_push)
        return perform_screened_division(lattice, x, parent_colony_id, nx, L_push)
    end

    available_directions = find_available_directions(lattice, x, nx)
    if isempty(available_directions)
        return lattice
    end

    direction_weights = calculate_direction_weights(lattice, x, available_directions)
    chosen_idx = rand(Categorical(direction_weights))
    direction = available_directions[chosen_idx]
    new_x = apply_boundary_conditions(x + direction, nx)

    if lattice[new_x] == 0
        new_lattice = copy(lattice)
        new_lattice[new_x] = Float64(parent_colony_id)
        return new_lattice
    else
        return perform_division_with_pushing(lattice, x, direction, parent_colony_id, nx)
    end
end

# Soft-pushing division: choose a direction in proportion to the screened weights `accw`
# (∝ w_dir · exp(-m_dir/L_push), blocked directions get 0), then shove the `m_dir`-cell chain
# outward by one. The realized growth rate already carries the P_push factor, so every sampled
# birth that reaches here pushes (no post-hoc rejection); a fully blocked cell has P_push = 0 and
# so is never sampled. Reachability/chain length are recomputed from the CURRENT lattice.
function perform_screened_division(lattice::Vector{Float64}, x::Int, parent_colony_id::Int,
                                   nx::Int, L_push::Float64)
    _, dirs, accw = compute_push_activity(lattice, x, nx, L_push)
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

    direction = dirs[chosen][1]
    m = dirs[chosen][2]
    new_lattice = copy(lattice)
    if m == 0
        new_lattice[x + direction] = Float64(parent_colony_id)
    else
        for i in m:-1:1
            new_lattice[x + (i + 1) * direction] = lattice[x + i * direction]
        end
        new_lattice[x + direction] = Float64(parent_colony_id)
    end
    return new_lattice
end

function perform_division_with_pushing(lattice::Vector{Float64}, x::Int, direction::Int,
                                       parent_colony_id::Int, nx::Int)
    new_lattice = copy(lattice)
    ray = create_ray(x, direction, nx, nx)

    if isempty(ray)
        return lattice
    end

    empty_pos = findfirst(i -> new_lattice[ray[i]] == 0, 1:length(ray))
    if isnothing(empty_pos)
        return lattice
    elseif empty_pos == 1
        new_lattice[ray[1]] = Float64(parent_colony_id)
    else
        for i in (empty_pos - 1):-1:1
            new_lattice[ray[i + 1]] = lattice[ray[i]]
        end
        new_lattice[ray[1]] = Float64(parent_colony_id)
    end

    new_lattice[x] = Float64(parent_colony_id)
    return new_lattice
end

function extract_colony_positions_by_lattice(lattice::Vector{Float64})
    colony_positions = Dict{Int, Vector{Int}}()
    for i in eachindex(lattice)
        if lattice[i] > 0
            colony_id = Int(lattice[i])
            if !haskey(colony_positions, colony_id)
                colony_positions[colony_id] = Int[]
            end
            push!(colony_positions[colony_id], i)
        end
    end
    return colony_positions
end

function compute_initial_gap_distance(lattice0::Vector{Float64}, initial_positions::Vector{Int})
    if length(initial_positions) < 2
        return Inf
    end
    return abs(initial_positions[1] - initial_positions[2])
end

function compute_boundary_gap_distance_vectorized(boundary1::Vector{Int}, boundary2::Vector{Int})
    if isempty(boundary1) || isempty(boundary2)
        return Inf
    end
    return minimum(abs.(Float64.(boundary1) .- Float64.(boundary2)'))
end

function find_colony_boundary_points_heterozygosity(lattice::Vector{Float64}, colony_id::Int)
    nx = length(lattice)
    boundary_points = Int[]
    colony_indices = findall(==(Float64(colony_id)), lattice)

    for idx in colony_indices
        if 2 <= idx <= nx - 1
            neighborhood = lattice[(idx - 1):(idx + 1)]
            colony_count = count(==(Float64(colony_id)), neighborhood)
            x = colony_count / 3
            if x * (1 - x) > 0
                push!(boundary_points, idx)
            end
        end
    end

    return boundary_points
end

function compute_current_gap_distance(lattice::Vector{Float64})
    try
        colony_positions = extract_colony_positions_by_lattice(lattice)
        if length(colony_positions) < 2
            return Inf
        end

        colony_ids = sort(collect(keys(colony_positions)))
        if length(colony_ids) < 2
            return Inf
        end

        boundary1 = find_colony_boundary_points_heterozygosity(lattice, colony_ids[1])
        boundary2 = find_colony_boundary_points_heterozygosity(lattice, colony_ids[2])

        if isempty(boundary1) || isempty(boundary2)
            return Inf
        end

        return compute_boundary_gap_distance_vectorized(boundary1, boundary2)
    catch
        return Inf
    end
end

function check_gap_stability(gap_distances, gap_stability_steps, gap_tolerance)
    if isempty(gap_distances)
        return false, "No gap history"
    end

    current_gap = gap_distances[end]
    if current_gap <= 1.0
        return true, "Colonies merged (gap distance ≤ 1.0)"
    end

    if length(gap_distances) < gap_stability_steps
        return false, "Not enough gap history ($(length(gap_distances))/$(gap_stability_steps))"
    end

    recent_gaps = gap_distances[end-gap_stability_steps+1:end]
    gap_range = maximum(recent_gaps) - minimum(recent_gaps)
    should_stop = gap_range <= gap_tolerance
    status = should_stop ? "Gap stabilized (range: $(round(gap_range, digits=4)))" :
                           "Gap still changing (range: $(round(gap_range, digits=4)))"

    return should_stop, status
end

function expand_trajectory_arrays!(lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj, tsnap)
    nx = size(lattice_traj, 1)
    new_lattice_traj = zeros(nx, tsnap)
    new_nutrient_traj = zeros(nx, tsnap)
    new_inhibitor_traj = zeros(nx, tsnap)
    new_growth_rate_traj = zeros(nx, tsnap)

    old_size = size(lattice_traj, 2)
    new_lattice_traj[:, 1:old_size] = lattice_traj
    new_nutrient_traj[:, 1:old_size] = nutrient_traj
    new_inhibitor_traj[:, 1:old_size] = inhibitor_traj
    new_growth_rate_traj[:, 1:old_size] = growth_rate_traj

    return new_lattice_traj, new_nutrient_traj, new_inhibitor_traj, new_growth_rate_traj
end

function setup_single_colony(nx::Int, colony_pos::Int, nutrient_concentration::Float64, inhibitor_concentration::Float64)
    lattice = zeros(Float64, nx)
    lattice[colony_pos] = 1.0
    nutrient = fill(nutrient_concentration, nx)
    inhibitor = fill(inhibitor_concentration, nx)
    return lattice, nutrient, inhibitor
end

function setup_two_colonies(nx::Int, colony1_pos::Int, colony2_pos::Int,
                            nutrient_concentration::Float64, inhibitor_concentration::Float64)
    lattice = zeros(Float64, nx)
    lattice[colony1_pos] = 1.0
    lattice[colony2_pos] = 2.0
    nutrient = fill(nutrient_concentration, nx)
    inhibitor = fill(inhibitor_concentration, nx)
    return lattice, nutrient, inhibitor
end

function evolve_colony_nutrient_inhibitor(lattice0::Vector{Float64}, nutrient0::Vector{Float64},
                                          inhibitor0::Vector{Float64}, initial_positions::Vector{Int}, params::SimParams)
    if !isdir(params.savedir)
        mkpath(params.savedir)
    end

    Random.seed!(params.seed)

    nx = length(lattice0)
    lattice_t = copy(lattice0)
    nutrient_t = copy(nutrient0)
    inhibitor_t = copy(inhibitor0)

    t = 0.0
    tsnap = length(params.t2record)
    lattice_traj = zeros(nx, tsnap)
    nutrient_traj = zeros(nx, tsnap)
    inhibitor_traj = zeros(nx, tsnap)
    growth_rate_traj = zeros(nx, tsnap)
    times_recorded = Float64[]

    gap_distances = Float64[]
    gap_distances_recorded = Float64[]
    initial_gap = compute_initial_gap_distance(lattice0, initial_positions)
    push!(gap_distances, initial_gap)
    push!(gap_distances_recorded, initial_gap)

    lattice_traj[:, 1] = lattice_t
    nutrient_traj[:, 1] = nutrient_t
    inhibitor_traj[:, 1] = inhibitor_t
    growth_rate_traj[:, 1] = calculate_growth_rate_field(lattice_t, nutrient_t, inhibitor_t, params)
    push!(times_recorded, t)

    next_record_idx = 2
    record_time = next_record_idx <= tsnap ? params.t2record[next_record_idx] : Inf
    max_time = params.t2record[end]
    total_growth_events = 0
    gap_based_stopping_enabled = !isnothing(params.gap_stability_steps) && !isnothing(params.gap_tolerance)

    while true
        birth_events, birth_event_weights = draw_birth_events(lattice_t, nutrient_t, inhibitor_t, params.tau, params)
        nutrient_t = update_nutrient_field_tau_step(nutrient_t, lattice_t, inhibitor_t, params.tau, params)
        inhibitor_t = update_inhibitor_field_tau_step(inhibitor_t, lattice_t, nutrient_t, params.tau, params)

        if !isempty(birth_events)
            lattice_t = apply_birth_events(lattice_t, birth_events, birth_event_weights, nx, params.L_push)
            total_growth_events += length(birth_events)
        end

        t += params.tau

        if check_boundary_hit(lattice_t)
            println("Boundary-hit stopping triggered at t=$(round(t, digits=2))")
            if next_record_idx > size(lattice_traj, 2)
                tsnap += 1
                lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj =
                    expand_trajectory_arrays!(lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj, tsnap)
            end

            if next_record_idx <= size(lattice_traj, 2)
                lattice_traj[:, next_record_idx] = lattice_t
                nutrient_traj[:, next_record_idx] = nutrient_t
                inhibitor_traj[:, next_record_idx] = inhibitor_t
                growth_rate_traj[:, next_record_idx] = calculate_growth_rate_field(lattice_t, nutrient_t, inhibitor_t, params)
                push!(times_recorded, t)
                gap_distance = compute_current_gap_distance(lattice_t)
                push!(gap_distances, gap_distance)
                push!(gap_distances_recorded, gap_distance)
                next_record_idx += 1
            end
            break
        end

        gap_distance = compute_current_gap_distance(lattice_t)
        push!(gap_distances, gap_distance)

        if gap_based_stopping_enabled
            should_stop, status = check_gap_stability(gap_distances, params.gap_stability_steps, params.gap_tolerance)
            if should_stop
                println("Gap-based stopping triggered at t=$(round(t, digits=2)): $status")
                if next_record_idx > size(lattice_traj, 2)
                    tsnap += 1
                    lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj =
                        expand_trajectory_arrays!(lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj, tsnap)
                end

                if next_record_idx <= size(lattice_traj, 2)
                    lattice_traj[:, next_record_idx] = lattice_t
                    nutrient_traj[:, next_record_idx] = nutrient_t
                    inhibitor_traj[:, next_record_idx] = inhibitor_t
                    growth_rate_traj[:, next_record_idx] = calculate_growth_rate_field(lattice_t, nutrient_t, inhibitor_t, params)
                    push!(times_recorded, t)
                    push!(gap_distances_recorded, gap_distance)
                    next_record_idx += 1
                end
                break
            end
        end

        if !isnothing(params.max_population)
            current_population = sum(lattice_t .> 0)
            if current_population >= params.max_population
                println("Population-based stopping triggered at t=$(round(t, digits=2)): population=$current_population >= $(params.max_population)")
                if next_record_idx > size(lattice_traj, 2)
                    tsnap += 1
                    lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj =
                        expand_trajectory_arrays!(lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj, tsnap)
                end

                if next_record_idx <= size(lattice_traj, 2)
                    lattice_traj[:, next_record_idx] = lattice_t
                    nutrient_traj[:, next_record_idx] = nutrient_t
                    inhibitor_traj[:, next_record_idx] = inhibitor_t
                    growth_rate_traj[:, next_record_idx] = calculate_growth_rate_field(lattice_t, nutrient_t, inhibitor_t, params)
                    push!(times_recorded, t)
                    push!(gap_distances_recorded, gap_distance)
                    next_record_idx += 1
                end
                break
            end
        end

        if !gap_based_stopping_enabled && t >= max_time
            println("Time-based stopping at t=$(round(t, digits=2)) (max_time=$(max_time))")
            if next_record_idx > size(lattice_traj, 2)
                tsnap += 1
                lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj =
                    expand_trajectory_arrays!(lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj, tsnap)
            end

            if next_record_idx <= size(lattice_traj, 2)
                lattice_traj[:, next_record_idx] = lattice_t
                nutrient_traj[:, next_record_idx] = nutrient_t
                inhibitor_traj[:, next_record_idx] = inhibitor_t
                growth_rate_traj[:, next_record_idx] = calculate_growth_rate_field(lattice_t, nutrient_t, inhibitor_t, params)
                push!(times_recorded, t)
                push!(gap_distances_recorded, gap_distance)
                next_record_idx += 1
            end
            break
        end

        if t >= record_time && next_record_idx <= tsnap
            lattice_traj[:, next_record_idx] = lattice_t
            nutrient_traj[:, next_record_idx] = nutrient_t
            inhibitor_traj[:, next_record_idx] = inhibitor_t
            growth_rate_traj[:, next_record_idx] = calculate_growth_rate_field(lattice_t, nutrient_t, inhibitor_t, params)
            push!(times_recorded, t)
            push!(gap_distances_recorded, gap_distance)
            next_record_idx += 1
            record_time = next_record_idx <= tsnap ? params.t2record[next_record_idx] : Inf
        end

        if next_record_idx > size(lattice_traj, 2)
            tsnap *= 2
            lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj =
                expand_trajectory_arrays!(lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj, tsnap)
        end
    end

    n_recorded = length(times_recorded)
    lattice_traj = lattice_traj[:, 1:n_recorded]
    nutrient_traj = nutrient_traj[:, 1:n_recorded]
    inhibitor_traj = inhibitor_traj[:, 1:n_recorded]
    growth_rate_traj = growth_rate_traj[:, 1:n_recorded]

    println("Evolution completed: $total_growth_events birth events, final time: $(round(t, digits=2))")
    return lattice_traj, nutrient_traj, inhibitor_traj, growth_rate_traj, gap_distances, gap_distances_recorded, times_recorded
end

end