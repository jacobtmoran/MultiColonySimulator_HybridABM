#!/usr/bin/env julia
"""
Generate Heatmap Plots from Colony Simulation Results

This script reads the serialized simulation results and generates heatmap plots
of the final lattice states for visualization and analysis.

The script will:
1. Scan the results directory for all .jls files
2. Load each result
3. Generate 4-panel heatmap plots showing:
   - Cell distribution (lattice)
   - Nutrient field
   - Inhibitor field
   - Growth rate field (if available)
4. Save plots to the plots directory
"""

using Pkg
Pkg.activate(".")

using Serialization
using Plots
using Printf
using Dates

println("=" ^ 80)
println("Colony Simulation Results Plotter")
println("=" ^ 80)
println("Start time: ", Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))
println()

# =============================================================================
# CONFIGURATION
# =============================================================================

const BASE_DIR = "/scratch/zamanlh_root/zamanlh0/jtmoran/2025_12_20_results"
const DATA_DIR = joinpath(BASE_DIR, "data")
const PLOTS_DIR = joinpath(BASE_DIR, "plots")

println("Directories:")
println("  Data: $DATA_DIR")
println("  Plots: $PLOTS_DIR")
println()

# Ensure plots directory exists
mkpath(PLOTS_DIR)

# Configure plotting backend
try
    gr(show=false)
    println("✓ GR plotting backend configured")
catch e
    println("⚠️ Could not configure GR backend: $e")
end
println()

# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

"""
Create 4-panel heatmap plot of simulation final state.
"""
function create_final_state_plot(lattice, nutrient, inhibitor, growth_rate, 
                                 title_text=""; initial_nutrient=nothing)
    
    # Panel 1: Cells (lattice)
    p1 = heatmap(lattice, title="Cells", aspect_ratio=:equal, 
                 color=:viridis, colorbar_title="Colony ID")
    
    # Panel 2: Nutrient
    if !isnothing(initial_nutrient)
        p2 = heatmap(nutrient, title="Nutrient", aspect_ratio=:equal, 
                     color=:plasma, clims=(0, initial_nutrient), 
                     colorbar_title="Concentration")
    else
        p2 = heatmap(nutrient, title="Nutrient", aspect_ratio=:equal, 
                     color=:plasma, colorbar_title="Concentration")
    end
    
    # Panel 3: Inhibitor
    max_inhibitor = maximum(inhibitor)
    p3 = heatmap(inhibitor, title="Inhibitor", aspect_ratio=:equal, 
                 color=:reds, clims=(0, max_inhibitor), 
                 colorbar_title="Concentration")
    
    # Panel 4: Growth rate
    if !isnothing(growth_rate)
        # Mask empty areas
        growth_rate_display = copy(growth_rate)
        growth_rate_display[lattice .== 0] .= NaN
        
        p4 = heatmap(growth_rate_display, title="Growth Rate", aspect_ratio=:equal, 
                     color=:inferno, clims=(0, 1), colorbar_title="Rate")
    else
        # If no growth rate, show empty plot
        p4 = plot(title="Growth Rate (N/A)", framestyle=:none)
    end
    
    # Combine plots
    combined_plot = plot(p1, p2, p3, p4, layout=(2,2), size=(1000, 800))
    
    # Add overall title if provided
    if !isempty(title_text)
        plot!(combined_plot, plot_title=title_text)
    end
    
    return combined_plot
end

"""
Parse filename to extract parameters.
"""
function parse_filename(filename)
    # Expected format: nonConserv_kigXX_kioXX_gamXX_uoXX_sepXX_repXX.jls
    parts = split(replace(filename, ".jls" => ""), "_")
    
    params = Dict{String, Any}()
    
    for part in parts
        if startswith(part, "kig")
            params["k_Ig"] = parse(Float64, part[4:end])
        elseif startswith(part, "kio")
            params["k_I0"] = parse(Float64, replace(part[4:end], "p" => "."))
        elseif startswith(part, "gam")
            params["gamma"] = parse(Float64, replace(part[4:end], "p" => "."))
        elseif startswith(part, "uo")
            params["u_0"] = parse(Float64, replace(part[3:end], "p" => "."))
        elseif startswith(part, "sep")
            params["separation"] = parse(Int, part[4:end])
        elseif startswith(part, "rep")
            params["replicate"] = parse(Int, part[4:end])
        end
    end
    
    return params
end

"""
Process a single result file and generate plot.
"""
function process_result_file(filepath, filename)
    try
        # Load result
        result = deserialize(filepath)
        
        # Extract data (handle different result formats)
        if haskey(result, :result) && haskey(result.result, :lattice)
            # New format with nested result
            lattice = result.result.lattice[:,:,end]
            nutrient = result.result.nutrient[:,:,end]
            inhibitor = result.result.inhibitor[:,:,end]
            growth_rate = haskey(result.result, :growth_rate) ? result.result.growth_rate[:,:,end] : nothing
            params = result.parameters
        elseif haskey(result, :trajectories)
            # Alternative format with trajectories key
            lattice = result.trajectories.lattice[:,:,end]
            nutrient = result.trajectories.nutrient[:,:,end]
            inhibitor = result.trajectories.inhibitor[:,:,end]
            growth_rate = haskey(result.trajectories, :growth_rate) ? result.trajectories.growth_rate[:,:,end] : nothing
            params = result.parameters
        else
            # Try to extract from filename
            params = parse_filename(filename)
            
            # Try to get arrays from result directly
            if haskey(result, :lattice)
                lattice = result.lattice[:,:,end]
                nutrient = result.nutrient[:,:,end]
                inhibitor = result.inhibitor[:,:,end]
                growth_rate = haskey(result, :growth_rate) ? result.growth_rate[:,:,end] : nothing
            else
                println("  ⚠️  Could not extract data from result structure for $filename")
                return false
            end
        end
        
        # Get initial nutrient for color scaling
        initial_nutrient = haskey(params, "u0") ? params["u0"] : 
                          (haskey(params, "u_0") ? params["u_0"] : nothing)
        
        # Create title
        k_ig_str = haskey(params, "k_Ig") ? @sprintf("%.0f", params["k_Ig"]) : "?"
        k_i0_str = haskey(params, "k_I0") ? @sprintf("%.1f", params["k_I0"]) : "?"
        gamma_str = haskey(params, "gamma") ? @sprintf("%.6f", params["gamma"]) : "?"
        u0_str = !isnothing(initial_nutrient) ? @sprintf("%.1f", initial_nutrient) : "?"
        sep_str = haskey(params, "separation") ? @sprintf("%.0f", params["separation"]) : "?"
        rep_str = haskey(params, "replicate") ? @sprintf("%.0f", params["replicate"]) : "?"
        
        title_text = "k_Ig=$k_ig_str, k_I0=$k_i0_str, γ=$gamma_str, u₀=$u0_str, sep=$sep_str, rep=$rep_str"
        
        # Create plot
        plot_result = create_final_state_plot(
            lattice, nutrient, inhibitor, growth_rate, 
            title_text; initial_nutrient=initial_nutrient
        )
        
        # Save plot
        plot_filename = replace(filename, ".jls" => "_final.png")
        plot_filepath = joinpath(PLOTS_DIR, plot_filename)
        savefig(plot_result, plot_filepath)
        
        return true
        
    catch e
        println("  ❌ Error processing $filename: $e")
        return false
    end
end

# =============================================================================
# MAIN EXECUTION
# =============================================================================

println("=" ^ 80)
println("PROCESSING RESULTS")
println("=" ^ 80)
println()

# Find all result files
result_files = filter(f -> endswith(f, ".jls"), readdir(DATA_DIR))

println("Found $(length(result_files)) result files")
println()

if isempty(result_files)
    println("⚠️  No result files found in $DATA_DIR")
    println("   Make sure simulations have been run first.")
    exit(0)
end

# Process each file
success_count = 0
failed_count = 0

for (i, filename) in enumerate(result_files)
    filepath = joinpath(DATA_DIR, filename)
    
    println("[$i/$(length(result_files))] Processing: $filename")
    
    if process_result_file(filepath, filename)
        success_count += 1
        println("  ✓ Plot saved")
    else
        failed_count += 1
    end
    
    # Progress update every 10 files
    if i % 10 == 0
        progress_pct = round(100 * i / length(result_files), digits=1)
        println()
        println("  📊 Progress: [$i/$(length(result_files))] $progress_pct%")
        println("     Success: $success_count | Failed: $failed_count")
        println()
    end
end

# =============================================================================
# SUMMARY
# =============================================================================

println()
println("=" ^ 80)
println("PLOTTING COMPLETE")
println("=" ^ 80)
println("Total files processed: $(length(result_files))")
println("Successfully plotted: $success_count")
println("Failed: $failed_count")
println()
println("Plots saved to: $PLOTS_DIR")
println("End time: ", Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))
println("=" ^ 80)
