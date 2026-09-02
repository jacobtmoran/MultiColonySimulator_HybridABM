"""
Helper functions for ColonySimulation1D.jl
"""

function sample_without_replacement_weighted(population, weights, n_samples)
    if length(population) != length(weights)
        error("Population and weights arrays must have same length")
    end

    if n_samples > length(population)
        error("Cannot sample more items than population size")
    end

    remaining_pop = copy(population)
    remaining_weights = copy(weights)
    selected = similar(population, n_samples)

    for i in 1:n_samples
        weight_sum = sum(remaining_weights)
        if weight_sum <= 0
            selected_idx = rand(1:length(remaining_pop))
        else
            probs = remaining_weights ./ weight_sum
            r = rand()
            cumulative_prob = 0.0
            selected_idx = 1
            for j in 1:length(probs)
                cumulative_prob += probs[j]
                if r <= cumulative_prob
                    selected_idx = j
                    break
                end
            end
        end

        selected[i] = remaining_pop[selected_idx]
        deleteat!(remaining_pop, selected_idx)
        deleteat!(remaining_weights, selected_idx)
    end

    return selected
end

function check_boundary_hit(lattice::AbstractVector)
    nx = length(lattice)
    occupied = findall(x -> abs(x) > 0, lattice)

    if isempty(occupied)
        return false
    end

    return any(occupied .<= 2) || any(occupied .>= nx - 1)
end

function count_cells_in_direction(lattice::AbstractVector, x_cell::Int, direction::Int)
    if direction == 0
        return 0
    end

    nx = length(lattice)
    max_steps = direction > 0 ? nx - x_cell : x_cell - 1
    if max_steps <= 0
        return 0
    end

    cell_count = 0
    for step in 1:max_steps
        x_pos = x_cell + direction * step
        if x_pos >= 1 && x_pos <= nx
            if !isnan(lattice[x_pos]) && lattice[x_pos] > 0
                cell_count += 1
            else
                break
            end
        end
    end

    return cell_count
end

function calculate_direction_weights(lattice::AbstractVector, x_cell::Int, all_valid_directions)
    if isempty(all_valid_directions)
        return Float64[]
    end

    cell_counts = [count_cells_in_direction(lattice, x_cell, dir) for dir in all_valid_directions]
    raw_weights = 1.0 ./ (1.0 .+ cell_counts)
    return raw_weights ./ sum(raw_weights)
end

"""
    compute_push_activity(lattice, x, nx, L_push) -> (P_push, dirs, accw)

Symmetric soft-pushing screening for cell `x`. For each lattice direction it counts the
contiguous chain of occupied cells `m_dir` that a division would have to shove and whether the
chain ends at an empty site within the lattice (`reachable`) or runs into the boundary.

Returns:
  - `P_push = sum_dir w_dir * (reachable ? exp(-m_dir / L_push) : 0)` with `w_dir ∝ 1/(1+m_dir)`
    (the same accessibility weighting used by the rigid model), normalized over directions.
  - `dirs`  :: Vector of `(direction, m_dir, reachable)` tuples.
  - `accw`  :: per-direction screened weights (sum to `P_push`); used to choose the push direction.

With `L_push = Inf`, `exp(-m_dir/Inf) = 1` for every reachable direction, so `P_push` reduces to the
rigid limit (≈ 1 for any cell that has an empty site reachable on either side, which holds for every
occupied cell until the colony touches the lattice boundary — where the simulation stops anyway).
"""
function compute_push_activity(lattice::AbstractVector, x::Int, nx::Int, L_push::Float64)
    dirs = Tuple{Int,Int,Bool}[]
    if x > 1
        c = 0; j = x - 1
        while j >= 1 && lattice[j] > 0; c += 1; j -= 1; end
        push!(dirs, (-1, c, j >= 1))
    end
    if x < nx
        c = 0; j = x + 1
        while j <= nx && lattice[j] > 0; c += 1; j += 1; end
        push!(dirs, (+1, c, j <= nx))
    end
    isempty(dirs) && return 0.0, dirs, Float64[]
    wraw = [1.0 / (1 + d[2]) for d in dirs]
    w = wraw ./ sum(wraw)
    accw = [w[k] * (dirs[k][3] ? exp(-dirs[k][2] / L_push) : 0.0) for k in eachindex(dirs)]
    return sum(accw), dirs, accw
end

function setup_boundary_conditions(nx::Int, dx::Float64, params, field_type)
    n_interior = max(nx - 2, 0)
    bc = zeros(Float64, n_interior)

    if n_interior == 0
        return bc
    end

    if params.boundary_type == "no_flux"
        return bc
    elseif params.boundary_type == "fixed"
        boundary_val = field_type == "nutrient" ? params.boundary_value : 0.0
        bc[1] += boundary_val / (dx^2)
        bc[end] += boundary_val / (dx^2)
        scale = field_type == "nutrient" ? params.D_nutrient : params.D_inhibitor
        return scale .* bc
    else
        error("Unknown boundary type: $(params.boundary_type). Use 'no_flux' or 'fixed'.")
    end
end

function get_cached_laplacian_matrix(nx::Int, dx::Float64)
    laplacian_key = (nx, dx)
    if haskey(LAPLACIAN_CACHE, laplacian_key)
        return LAPLACIAN_CACHE[laplacian_key]
    end

    n_interior = max(nx - 2, 0)
    if n_interior <= 0
        A = spzeros(0, 0)
        LAPLACIAN_CACHE[laplacian_key] = A
        return A
    end

    main_diag = fill(-2.0, n_interior)
    main_diag[1] = -1.0
    main_diag[end] = -1.0
    off_diag = fill(1.0, max(n_interior - 1, 0))
    A = spdiagm(-1 => off_diag, 0 => main_diag, 1 => off_diag) / (dx^2)
    LAPLACIAN_CACHE[laplacian_key] = A
    return A
end

function setup_diffusion_matrix(nx::Int, dx::Float64, D::Float64, dt::Float64)
    cache_key = (nx, dx, D, dt)
    if haskey(MATRIX_CACHE, cache_key)
        return MATRIX_CACHE[cache_key]
    end

    n_interior = max(nx - 2, 0)
    if n_interior <= 0
        D_matrix = spzeros(0, 0)
    else
        A = get_cached_laplacian_matrix(nx, dx)
        D_matrix = I(n_interior) - D * dt * A
    end

    MATRIX_CACHE[cache_key] = D_matrix
    return D_matrix
end

function solve_nutrient_step(nutrient, lattice, inhibitor, diffusion_matrix, bc, dt, params)
    nx = length(nutrient)
    if nx <= 2
        return nutrient
    end

    U = nutrient[2:nx-1] .+ dt .* bc
    U_vec = copy(U)

    cell_mask = abs.(lattice[2:nx-1]) .> 0
    if any(cell_mask)
        U_interior = nutrient[2:nx-1]
        I_interior = inhibitor[2:nx-1]
        nutrient_factor = U_interior ./ (U_interior .+ params.u_M)

        if params.mass_conserved
            inhibitor_factor = params.I_M ./ (params.I_M .+ I_interior)
            consumption_rate = params.k_u .* nutrient_factor .* inhibitor_factor
        else
            consumption_rate = params.k_u .* nutrient_factor
        end

        # Screen consumption by the SAME mechanical activity as growth (mass conservation): a
        # jammed cell that cannot push neither grows nor consumes. L_push = Inf -> factor 1 (rigid).
        if isfinite(params.L_push)
            push_factor = [compute_push_activity(lattice, x, nx, params.L_push)[1] for x in 2:nx-1]
            consumption_rate = consumption_rate .* push_factor
        end

        U_vec .-= dt .* consumption_rate .* cell_mask
    end

    U_vec = diffusion_matrix \ U_vec
    nutrient[2:nx-1] = U_vec

    if params.boundary_type == "no_flux"
        nutrient[1] = nutrient[2]
        nutrient[end] = nutrient[end - 1]
    elseif params.boundary_type == "fixed"
        nutrient[1] = params.boundary_value
        nutrient[end] = params.boundary_value
    else
        error("Unknown boundary type: $(params.boundary_type). Use 'no_flux' or 'fixed'.")
    end

    nutrient .= max.(nutrient, 0.0)
    return nutrient
end

function solve_inhibitor_step(inhibitor, lattice, growth_rate_field, diffusion_matrix, bc, dt, params)
    nx = length(inhibitor)
    if nx <= 2
        return inhibitor
    end

    U = inhibitor[2:nx-1] .+ dt .* bc
    U_vec = copy(U)

    cell_mask = abs.(lattice[2:nx-1]) .> 0
    if any(cell_mask)
        growth_rates_interior = growth_rate_field[2:nx-1]
        k_i_field = params.k_Ig .* growth_rates_interior .+ params.k_I0
        U_vec .+= dt .* k_i_field .* cell_mask
    end

    if params.gamma > 0.0
        U_vec .-= dt * params.gamma .* U_vec
    end

    U_vec = diffusion_matrix \ U_vec
    inhibitor[2:nx-1] = U_vec

    if params.boundary_type == "no_flux"
        inhibitor[1] = inhibitor[2]
        inhibitor[end] = inhibitor[end - 1]
    elseif params.boundary_type == "fixed"
        inhibitor[1] = 0.0
        inhibitor[end] = 0.0
    else
        error("Unknown boundary type: $(params.boundary_type). Use 'no_flux' or 'fixed'.")
    end

    return inhibitor
end

function update_nutrient_field_tau_step(nutrient::AbstractVector, lattice::AbstractVector, inhibitor::AbstractVector,
                                        tau::Float64, params)
    nx = length(nutrient)
    diffusion_matrix = setup_diffusion_matrix(nx, params.dx, params.D_nutrient, tau)
    bc = setup_boundary_conditions(nx, params.dx, params, "nutrient")
    return solve_nutrient_step(nutrient, lattice, inhibitor, diffusion_matrix, bc, tau, params)
end

function update_inhibitor_field_tau_step(inhibitor::AbstractVector, lattice::AbstractVector, nutrient::AbstractVector,
                                         tau::Float64, params)
    nx = length(inhibitor)
    growth_rate_field = calculate_growth_rate_field(lattice, nutrient, inhibitor, params)
    diffusion_matrix = setup_diffusion_matrix(nx, params.dx, params.D_inhibitor, tau)
    bc = setup_boundary_conditions(nx, params.dx, params, "inhibitor")
    return solve_inhibitor_step(inhibitor, lattice, growth_rate_field, diffusion_matrix, bc, tau, params)
end
