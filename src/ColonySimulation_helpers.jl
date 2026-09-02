# Helper functions for ColonySimulation.jl

"""
    sample_without_replacement_weighted(population, weights, n_samples)

Sample n_samples items from population without replacement according to weights.
"""
function sample_without_replacement_weighted(population, weights, n_samples)
    if length(population) != length(weights)
        error("Population and weights arrays must have same length")
    end
    
    if n_samples > length(population)
        error("Cannot sample more items than population size")
    end
    
    # Create working copies
    remaining_pop = copy(population)
    remaining_weights = copy(weights)
    selected = similar(population, n_samples)
    
    for i in 1:n_samples
        # Normalize current weights
        weight_sum = sum(remaining_weights)
        if weight_sum <= 0
            # Fallback to uniform random if weights become invalid
            selected_idx = rand(1:length(remaining_pop))
        else
            probs = remaining_weights ./ weight_sum
            
            # Sample according to probabilities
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
        
        # Record selection
        selected[i] = remaining_pop[selected_idx]
        
        # Remove selected item from remaining lists
        deleteat!(remaining_pop, selected_idx)
        deleteat!(remaining_weights, selected_idx)
    end
    
    return selected
end

"""
    check_boundary_hit(lattice)

Check if any cells have hit the boundary (within 2 pixels of edge).
"""
function check_boundary_hit(lattice)
    nx, ny = size(lattice)
    cell_positions = findall(x -> abs(x) > 0, lattice)
    
    if !isempty(cell_positions)
        cell_rows = [pos[1] for pos in cell_positions]
        cell_cols = [pos[2] for pos in cell_positions]
        
        return any(cell_rows .<= 2) || any(cell_rows .>= nx-1) || 
               any(cell_cols .<= 2) || any(cell_cols .>= ny-1)
    end
    
    return false
end

"""
    count_cells_in_direction(lattice, x_cell, y_cell, direction)

Count only the first contiguous occupied block in a given direction,
starting at the adjacent site and stopping at the first empty site.
"""
function count_cells_in_direction(lattice, x_cell, y_cell, direction)
    dx, dy = direction
    nx, ny = size(lattice)
    
    # Handle edge case: zero direction vectors
    if dx == 0 && dy == 0
        return 0
    end
    
    # Calculate maximum steps we can take in this direction before hitting boundary
    if dx > 0
        max_steps_x = nx - x_cell
    elseif dx < 0
        max_steps_x = x_cell - 1
    else
        max_steps_x = typemax(Int)
    end
    
    if dy > 0
        max_steps_y = ny - y_cell
    elseif dy < 0
        max_steps_y = y_cell - 1
    else
        max_steps_y = typemax(Int)
    end
    
    max_steps = min(max_steps_x, max_steps_y)
    
    # Early return if no steps possible
    if max_steps <= 0
        return 0
    end
    
    # Count only the contiguous occupied run from the adjacent site.
    cell_count = 0
    for step in 1:max_steps
        x_pos = x_cell + dx * step
        y_pos = y_cell + dy * step
        
        # Double-check bounds (should be guaranteed by max_steps calculation)
        if x_pos >= 1 && x_pos <= nx && y_pos >= 1 && y_pos <= ny
            if !isnan(lattice[x_pos, y_pos]) && lattice[x_pos, y_pos] > 0
                cell_count += 1
            else
                break
            end
        end
    end
    
    return cell_count
end

"""
    calculate_direction_weights(lattice, x_cell, y_cell, all_valid_directions)

Calculate weights for direction selection based on cell density.
"""
function calculate_direction_weights(lattice, x_cell, y_cell, all_valid_directions)
    if isempty(all_valid_directions)
        return Float64[]
    end
    
    # Count cells in each direction
    cell_counts = [count_cells_in_direction(lattice, x_cell, y_cell, dir) 
                   for dir in all_valid_directions]
    
    raw_weights = 1.0 ./ (1.0 .+ cell_counts)

    # Normalize to probabilities
    weights = raw_weights ./ sum(raw_weights)

    return weights
end

"""
    compute_push_activity_2d(lattice, x, y, nx, ny, L_push) -> (P_push, dirs, accw)

Symmetric soft-pushing screening for cell (x, y) (2D analogue of the 1D version). For each of the
8 lattice directions whose adjacent site is in-bounds, walk outward counting the contiguous chain of
`m` occupied cells a division would have to shove, and record whether the chain ends at an empty
site within the lattice (`reachable`) or runs into the boundary.

Returns:
  - `P_push = sum_dir w_dir * (reachable ? exp(-m/L_push) : 0)`, `w_dir ∝ 1/(1+m)` normalized over the
    available directions (same accessibility weighting as the rigid model).
  - `dirs` :: Vector of `(dx, dy, m)` tuples (one per available direction).
  - `accw` :: per-direction screened weights (sum to `P_push`); used to choose the push direction.

`L_push = Inf` gives `exp(-m/Inf) = 1` for every reachable direction (rigid limit).
"""
function compute_push_activity_2d(lattice, x::Int, y::Int, nx::Int, ny::Int, L_push::Float64)
    dirs = Tuple{Int,Int,Int}[]
    reach = Bool[]
    for (dx, dy) in DIRECTIONS
        ax = x + dx; ay = y + dy
        (ax < 1 || ax > nx || ay < 1 || ay > ny) && continue   # adjacent site off-lattice: skip
        m = 0; step = 1; reachable = false
        while true
            px = x + dx * step; py = y + dy * step
            if px < 1 || px > nx || py < 1 || py > ny
                reachable = false; break                       # ran into the boundary: blocked
            elseif lattice[px, py] > 0
                m += 1; step += 1                              # occupied: extend the chain
            else
                reachable = true; break                        # empty site reached: pushable
            end
        end
        push!(dirs, (dx, dy, m)); push!(reach, reachable)
    end
    isempty(dirs) && return 0.0, dirs, Float64[]
    wraw = [1.0 / (1 + d[3]) for d in dirs]
    w = wraw ./ sum(wraw)
    accw = [w[k] * (reach[k] ? exp(-dirs[k][3] / L_push) : 0.0) for k in eachindex(dirs)]
    return sum(accw), dirs, accw
end

"""
    update_nutrient_field_tau_step(nutrient, lattice, inhibitor, tau, params)

Update nutrient field for a fixed time step tau using implicit diffusion solver.
"""
function update_nutrient_field_tau_step(nutrient, lattice, inhibitor, tau, params)
    nx, ny = size(nutrient)
    dx, dy = params.dx, params.dy
    
    # Setup diffusion matrix for this tau step
    diffusion_matrix = setup_diffusion_matrix(nx, ny, dx, dy, params.D_nutrient, tau)
    bc = setup_boundary_conditions(nx, ny, dx, dy, params, "nutrient")
    
    # Solve nutrient step with inhibitor-dependent consumption
    nutrient_updated = solve_nutrient_step(nutrient, lattice, inhibitor, diffusion_matrix, bc, tau, params)
    
    return nutrient_updated
end

"""
    update_inhibitor_field_tau_step(inhibitor, lattice, nutrient, tau, params)

Update inhibitor field for a fixed time step tau using implicit diffusion solver with growth-dependent production.
"""
function update_inhibitor_field_tau_step(inhibitor, lattice, nutrient, tau, params)
    nx, ny = size(inhibitor)
    dx, dy = params.dx, params.dy
    
    # Compute growth rate field for growth-dependent production
    growth_rate_field = calculate_growth_rate_field(lattice, nutrient, inhibitor, params)
    
    # Setup diffusion matrix for this tau step
    diffusion_matrix = setup_diffusion_matrix(nx, ny, dx, dy, params.D_inhibitor, tau)
    bc = setup_boundary_conditions(nx, ny, dx, dy, params, "inhibitor")
    
    # Solve inhibitor step with growth-dependent production
    inhibitor_updated = solve_inhibitor_step(inhibitor, lattice, growth_rate_field, diffusion_matrix, bc, tau, params)
    
    return inhibitor_updated
end

"""
    solve_inhibitor_step(inhibitor, lattice, growth_rate_field, diffusion_matrix, bc, dt, params)

Solve inhibitor diffusion-production equation for one time step.
Production rate: k_i(g) = k_Ig * g + k_I0 (growth-rate-dependent)
Includes optional degradation term (-gamma*I) when params.gamma > 0.
"""
function solve_inhibitor_step(inhibitor, lattice, growth_rate_field, diffusion_matrix, bc, dt, params)
    nx, ny = size(inhibitor)
    
    # Extract interior points and add BC
    U = inhibitor[2:nx-1, 2:ny-1] + dt * bc  # bc is 2D matrix, multiply by dt here
    U_vec = U[:]  # Flatten to vector
    
    # Add growth-rate-dependent production term: k_i(g) = k_Ig * g + k_I0
    # Production only occurs where cells are present
    cell_mask = abs.(lattice[2:nx-1, 2:ny-1]) .> 0
    if any(cell_mask)
        growth_rates_interior = growth_rate_field[2:nx-1, 2:ny-1]
        k_i_field = params.k_Ig .* growth_rates_interior .+ params.k_I0
        production_term = dt .* k_i_field .* cell_mask
        U_vec = U_vec .+ production_term[:]
    end
    
    # Add degradation term if gamma > 0: -gamma*I
    if params.gamma > 0.0
        degradation_term = dt * params.gamma * U_vec
        U_vec = U_vec - degradation_term
    end
    
    # Solve implicit system
    U_vec = diffusion_matrix \ U_vec
    
    # Reshape back to 2D
    inhibitor[2:nx-1, 2:ny-1] = reshape(U_vec, nx-2, ny-2)
    
    # Apply boundary conditions based on type
    if params.boundary_type == "no_flux"
        # Zero-flux (von Neumann) boundary conditions
        inhibitor[1,:] = inhibitor[2,:]        # Left boundary
        inhibitor[nx,:] = inhibitor[nx-1,:]    # Right boundary
        inhibitor[:,1] = inhibitor[:,2]       # Bottom boundary  
        inhibitor[:,ny] = inhibitor[:,ny-1]   # Top boundary
    elseif params.boundary_type == "fixed"
        # Fixed (Dirichlet) boundary conditions (assume inhibitor = 0 at boundary)
        inhibitor[1,:] .= 0.0     # Left boundary
        inhibitor[nx,:] .= 0.0    # Right boundary
        inhibitor[:,1] .= 0.0     # Bottom boundary  
        inhibitor[:,ny] .= 0.0    # Top boundary
    else
        error("Unknown boundary type: $(params.boundary_type). Use 'no_flux' or 'fixed'.")
    end
    
    return inhibitor
end

"""
    setup_boundary_conditions(nx, ny, dx, dy, params, field_type)

Setup boundary condition vector for different boundary types and field types.
"""
function setup_boundary_conditions(nx, ny, dx, dy, params, field_type)
    if params.boundary_type == "no_flux"
        # MATLAB-style boundary condition vector for no-flux (zero flux BCs)
        bc = zeros(nx-2, ny-2)
        UnW = 0.0; UnE = 0.0; UnS = 0.0; UnN = 0.0  # Zero flux values
        bc[1,:] .= -UnW/dx        # Left boundary
        bc[end,:] .= UnE/dx       # Right boundary
        bc[:,1] .= -UnS/dy        # Bottom boundary
        bc[:,end] .= UnN/dy       # Top boundary
        
        # Apply correct diffusion coefficient
        if field_type == "nutrient"
            bc = params.D_nutrient * bc
        elseif field_type == "inhibitor"
            bc = params.D_inhibitor * bc
        end
        
        return bc
    elseif params.boundary_type == "fixed"
        # For fixed boundary conditions, we need to account for boundary values
        bc = zeros(nx-2, ny-2)
        
        if field_type == "nutrient"
            boundary_val = params.boundary_value
            D_field = params.D_nutrient
        elseif field_type == "inhibitor"
            boundary_val = 0.0  # Assume inhibitor = 0 at boundaries
            D_field = params.D_inhibitor
        end
        
        # Add boundary contributions to interior points adjacent to boundaries
        bc[1,:] .= boundary_val / (dx^2)      # Left boundary contribution
        bc[end,:] .= boundary_val / (dx^2)    # Right boundary contribution
        bc[:,1] .= boundary_val / (dy^2)      # Bottom boundary contribution
        bc[:,end] .= boundary_val / (dy^2)    # Top boundary contribution
        bc = D_field * bc  # Note: dt will be applied in solve step
        
        return bc
    else
        error("Unknown boundary type: $(params.boundary_type). Use 'no_flux' or 'fixed'.")
    end
end

function get_cached_laplacian_matrix(nx, ny, dx, dy)
    # Same as original - create cache key for Laplacian
    laplacian_key = (nx, ny, dx, dy)

    # MATRIX_CACHE/LAPLACIAN_CACHE/CACHE_LOCK are module-level globals declared in the including
    # module (ColonySimulation.jl). Dict is not thread-safe for concurrent mutation: two threads racing to populate the SAME
    # (miss-then-insert) cache entry can corrupt its internal hash table, which surfaces as
    # UndefRefError/segfaults deep inside SparseArrays/CHOLMOD when a torn matrix is later used.
    # The whole check-compute-insert sequence is serialized under one lock to prevent that race.
    lock(CACHE_LOCK) do
        # Check cache (re-check inside the lock -- another thread may have populated it while we waited)
        if haskey(LAPLACIAN_CACHE, laplacian_key)
            return LAPLACIAN_CACHE[laplacian_key]
        end

        # Build Laplacian matrix
        n_interior = (nx-2) * (ny-2)

        if n_interior <= 0
            A = sparse(I, 1, 1)
            LAPLACIAN_CACHE[laplacian_key] = A
            return A
        end

        # X-direction operator with Neumann BCs (MATLAB-style)
        Ex = sparse(2:nx-2, 1:nx-3, 1, nx-2, nx-2)
        Ax = Ex + Ex' - 2*I(nx-2)
        Ax[1,1] = -1      # Neumann BC modification
        Ax[end,end] = -1  # Neumann BC modification

        # Y-direction operator with Neumann BCs (MATLAB-style)
        Ey = sparse(2:ny-2, 1:ny-3, 1, ny-2, ny-2)
        Ay = Ey + Ey' - 2*I(ny-2)
        Ay[1,1] = -1      # Neumann BC modification
        Ay[end,end] = -1  # Neumann BC modification

        # 2D Laplacian using Kronecker products
        A = kron(Ay/dy^2, I(nx-2)) + kron(I(ny-2), Ax/dx^2)

        # Cache for reuse
        LAPLACIAN_CACHE[laplacian_key] = A

        return A
    end
end

function setup_diffusion_matrix(nx, ny, dx, dy, D, dt)
    # Same as original - create cache key for full diffusion matrix
    cache_key = (nx, ny, dx, dy, D, dt)

    # See get_cached_laplacian_matrix above: serialized under CACHE_LOCK to prevent concurrent
    # Threads.@threads calls from racing on MATRIX_CACHE's internal hash table.
    lock(CACHE_LOCK) do
        # Check cache (re-check inside the lock)
        if haskey(MATRIX_CACHE, cache_key)
            return MATRIX_CACHE[cache_key]
        end

        # Get cached Laplacian matrix (independent of D and dt)
        A = get_cached_laplacian_matrix(nx, ny, dx, dy)

        # Build implicit diffusion matrix: I - D*dt*A
        n_interior = (nx-2) * (ny-2)
        D_matrix = I(n_interior) - D * dt * A

        # Cache for reuse
        MATRIX_CACHE[cache_key] = D_matrix

        return D_matrix
    end
end

"""
    solve_nutrient_step(nutrient, lattice, inhibitor, diffusion_matrix, bc, dt, params)

Solve nutrient diffusion-consumption equation for one time step.
MODIFIED: Added inhibitor parameter and made inhibitor factor inclusion optional based on params.mass_conserved.
"""
function solve_nutrient_step(nutrient, lattice, inhibitor, diffusion_matrix, bc, dt, params)
    nx, ny = size(nutrient)
    
    # Extract interior points and add BC (MATLAB-style with 2D bc matrix)
    U = nutrient[2:nx-1, 2:ny-1] + dt * bc  # bc is now 2D matrix, multiply by dt here
    U_vec = U[:]  # Flatten to vector
    
    # Add consumption term (sink where cells are present) - MODIFIED FOR OPTIONAL MASS CONSERVATION
    cell_mask = abs.(lattice[2:nx-1, 2:ny-1]) .> 0
    if any(cell_mask)
        U_interior = nutrient[2:nx-1, 2:ny-1]
        I_interior = inhibitor[2:nx-1, 2:ny-1]  # Get inhibitor field
        
        # Consumption rate calculation - conditionally include inhibitor factor for mass conservation
        nutrient_factor = U_interior ./ (U_interior .+ params.u_M)
        
        if params.mass_conserved
            # Mass-conserved consumption: includes both nutrient AND inhibitor Monod factors
            inhibitor_factor = params.I_M ./ (params.I_M .+ I_interior)  # Bacteriostatic factor
            consumption_rate = params.k_u * nutrient_factor .* inhibitor_factor  # Include inhibitor factor
        else
            # Non-mass-conserved consumption: only nutrient Monod factor
            consumption_rate = params.k_u * nutrient_factor  # No inhibitor factor
        end

        # Mechanical screening of consumption by the SAME P_push as growth (mass conservation):
        # a jammed cell that cannot push neither grows nor consumes. Applied only when the params
        # carry a finite L_push (the Lpush module); the base module has no L_push field, so
        # hasproperty(...) is false there and consumption is unchanged. L_push=Inf -> factor 1.
        if hasproperty(params, :L_push) && isfinite(params.L_push)
            push_factor = ones(Float64, nx - 2, ny - 2)
            @inbounds for jj in 1:ny-2, ii in 1:nx-2
                if abs(lattice[ii+1, jj+1]) > 0
                    push_factor[ii, jj] = compute_push_activity_2d(lattice, ii+1, jj+1, nx, ny, params.L_push)[1]
                end
            end
            consumption_rate = consumption_rate .* push_factor
        end

        sink_term = dt * consumption_rate .* cell_mask
        U_vec = U_vec - sink_term[:]
    end
    
    # Solve implicit system
    U_vec = diffusion_matrix \ U_vec
    
    # Reshape back to 2D
    nutrient[2:nx-1, 2:ny-1] = reshape(U_vec, nx-2, ny-2)
    
    # Apply boundary conditions based on type
    if params.boundary_type == "no_flux"
        # Zero-flux (von Neumann) boundary conditions
        nutrient[1,:] = nutrient[2,:]        # Left boundary
        nutrient[nx,:] = nutrient[nx-1,:]    # Right boundary
        nutrient[:,1] = nutrient[:,2]       # Bottom boundary  
        nutrient[:,ny] = nutrient[:,ny-1]   # Top boundary
    elseif params.boundary_type == "fixed"
        # Fixed (Dirichlet) boundary conditions
        nutrient[1,:] .= params.boundary_value     # Left boundary
        nutrient[nx,:] .= params.boundary_value    # Right boundary
        nutrient[:,1] .= params.boundary_value     # Bottom boundary  
        nutrient[:,ny] .= params.boundary_value    # Top boundary
    else
        error("Unknown boundary type: $(params.boundary_type). Use 'no_flux' or 'fixed'.")
    end
    
    # Enforce non-negativity constraint
    nutrient .= max.(nutrient, 0.0)
    
    return nutrient
end