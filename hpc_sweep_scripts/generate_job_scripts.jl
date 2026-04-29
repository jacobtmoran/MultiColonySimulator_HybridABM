#!/usr/bin/env julia
"""
Generate HPC Job Scripts for Colony Simulation Parameter Sweep

This script generates individual Julia sweep scripts for each combination of
k_Ig, k_I0, and gamma values. Each generated script will sweep over u_0 values,
separation distances, and replicates.
"""

using Printf

# =============================================================================
# PARAMETERS
# =============================================================================

# Grid and diffusion parameters
const GRID_SIZE = 250
const D = 5.0  # Diffusion coefficient
const L = Float64(GRID_SIZE)
const K_U = 10.0  # For k_I0 when k_Ig = 0

# Gamma values based on D/L^2 scaling
const GAMMA_VALUES = [
    D / L^2,           # D/L^2
    D / (L/2)^2,       # D/(L/2)^2
    D / (L/100)^2      # D/(L/100)^2
]

const GAMMA_LABELS = [
    "D/L^2",
    "D/(L/2)^2",
    "D/(L/100)^2"
]

# k_Ig values
const K_IG_VALUES = [0, 5, 10, 20, 100]

# k_I0 values depend on k_Ig
function get_k_i0_values(k_ig)
    """Get k_I0 values for a given k_Ig"""
    if k_ig == 0
        # For k_Ig = 0, include both nutrient-only (k_I0=0) and baseline inhibitor (k_I0=k_u)
        return [0.0, K_U]
    else
        # For k_Ig != 0, use k_I0 = 0
        return [0.0]
    end
end

# Gamma values depend on model type
function get_gamma_values(k_ig, k_i0)
    """Get gamma values for a given k_Ig and k_I0 combination"""
    if k_ig == 0.0 && k_i0 == 0.0
        # Nutrient-only model: only gamma=0 matters (no inhibitor to degrade)
        return [0.0]
    else
        # Inhibitor models: use all gamma values
        return GAMMA_VALUES
    end
end

# Initial nutrient values (u_0) depend on model type
# Nutrient-only model (k_Ig=0, k_I0=0)
const U0_VALUES_NUTRIENT_ONLY = [1.0, 2.0, 5.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 15.0, 20.0]

# Inhibitor models (k_Ig≠0 or k_I0≠0)
const U0_VALUES_INHIBITOR = [5.0, 9.0, 10.0, 11.0, 12.0, 15.0, 20.0, 50.0, 75.0, 100.0, 
                             125.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0, 550.0]

# Function to get u_0 values based on k_Ig and k_I0
function get_u0_values(k_ig, k_i0)
    """Get u_0 values for a given k_Ig and k_I0 combination"""
    if k_ig == 0.0 && k_i0 == 0.0
        # Nutrient-only model
        return U0_VALUES_NUTRIENT_ONLY
    else
        # Inhibitor models
        return U0_VALUES_INHIBITOR
    end
end

# =============================================================================
# SCRIPT GENERATION
# =============================================================================

function generate_sweep_script(k_ig, k_i0, gamma, gamma_idx, script_dir)
    """
    Generate a sweep script for fixed k_Ig, k_I0, gamma that sweeps over u_0.
    """
    
    # Read the template
    template_path = joinpath(script_dir, "sweep_template.jl")
    template_content = read(template_path, String)
    
    # Get u_0 values based on model type (nutrient-only vs inhibitor)
    u0_values = get_u0_values(k_ig, k_i0)
    
    # Generate script for each u_0 value
    for u0 in u0_values
        # Create filename
        k_ig_str = @sprintf("%02d", Int(k_ig))
        k_i0_str = replace(@sprintf("%.1f", k_i0), "." => "p")
        gamma_str = "gam$(gamma_idx)"
        u0_str = replace(@sprintf("%.1f", u0), "." => "p")
        
        script_name = "sweep_kig$(k_ig_str)_kio$(k_i0_str)_$(gamma_str)_uo$(u0_str).jl"
        script_path = joinpath(script_dir, script_name)
        
        # Replace placeholders in template
        script_content = replace(template_content, "__U0_VALUE__" => string(u0))
        script_content = replace(script_content, "__K_IG_VALUE__" => string(k_ig))
        script_content = replace(script_content, "__K_I0_VALUE__" => string(k_i0))
        script_content = replace(script_content, "__GAMMA_VALUE__" => @sprintf("%.10f", gamma))
        script_content = replace(script_content, "__GRID_SIZE_VALUE__" => string(GRID_SIZE))
        
        # Write script
        open(script_path, "w") do f
            write(f, script_content)
        end
        
        println("  ✓ Generated: $script_name")
    end
    
    return length(u0_values)
end

function main()
    """Generate all job scripts"""
    
    println("=" ^ 80)
    println("HPC Job Script Generator for Colony Simulation")
    println("=" ^ 80)
    println()
    
    # Get script directory
    script_dir = @__DIR__
    
    println("Script directory: $script_dir")
    println()
    
    # Generate parameter combinations
    println("Parameter combinations:")
    println("  grid size L: $GRID_SIZE")
    println("  k_Ig values: $K_IG_VALUES")
    println("  gamma values: $(length(GAMMA_VALUES))")
    for (i, g) in enumerate(GAMMA_VALUES)
        label = i <= length(GAMMA_LABELS) ? GAMMA_LABELS[i] : "gamma[$i]"
        println("    gamma[$i] ($label): $(@sprintf("%.10f", g))")
    end
    println()
    println("u_0 value sets:")
    println("  Nutrient-only (k_Ig=0, k_I0=0): $(length(U0_VALUES_NUTRIENT_ONLY)) values")
    println("    Values: $U0_VALUES_NUTRIENT_ONLY")
    println("  Inhibitor models (k_Ig≠0 or k_I0≠0): $(length(U0_VALUES_INHIBITOR)) values")
    println("    Values: $U0_VALUES_INHIBITOR")
    println()
    
    total_scripts = 0
    total_jobs = 0
    
    # Generate scripts for each combination
    for k_ig in K_IG_VALUES
        k_i0_values = get_k_i0_values(k_ig)
        
        for k_i0 in k_i0_values
            gamma_values_for_model = get_gamma_values(k_ig, k_i0)
            model_type = (k_ig == 0.0 && k_i0 == 0.0) ? "nutrient-only" : "inhibitor"
            u0_count = length(get_u0_values(k_ig, k_i0))
            
            println("\nk_Ig=$k_ig, k_I0=$k_i0 ($model_type):")
            println("  u_0 values: $(u0_count)")
            println("  gamma values: $(length(gamma_values_for_model))")
            
            for (gamma_idx, gamma) in enumerate(gamma_values_for_model)
                if model_type == "nutrient-only"
                    println("    gamma: $gamma (nutrient-only, degradation irrelevant)")
                else
                    label = gamma_idx <= length(GAMMA_LABELS) ? GAMMA_LABELS[gamma_idx] : "gamma[$gamma_idx]"
                    println("    gamma[$gamma_idx] ($label): $(@sprintf("%.10f", gamma))")
                end
                
                num_scripts = generate_sweep_script(
                    k_ig, k_i0, gamma, gamma_idx, script_dir
                )
                
                total_scripts += num_scripts
                total_jobs += 1
            end
        end
    end
    
    println()
    println("=" ^ 80)
    println("GENERATION COMPLETE")
    println("=" ^ 80)
    println("Total parameter combinations (jobs): $total_jobs")
    println("Total scripts generated: $total_scripts")
    println()
    println("Each script:")
    println("  - Fixed: k_Ig, k_I0, gamma, u_0")
    println("  - Varies: separation distances, replicates (in parallel)")
    println()
    println("Scripts saved to: $script_dir")
    println("=" ^ 80)
end

# Run the generator
main()
