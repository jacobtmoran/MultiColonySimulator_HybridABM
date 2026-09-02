#!/usr/bin/env julia
"""
Generate Heatmap Plots from Colony Simulation Results

Reads the serialized results produced by main_sweep/sweep_template.jl or
gamma_sweep/sweep_template_gamma_array.jl and generates a 4-panel summary plot
per simulation:
  - Cell distribution (final_lattice)
  - Nutrient field (final_nutrient)
  - Inhibitor field (final_inhibitor)
  - Gap distance vs. time (gap_distances_recorded vs. times_recorded)

Unlike the very first version of this script, the sweep scripts here only save
each simulation's FINAL field state (not the full spatiotemporal trajectory) to
keep per-simulation file size small (~0.5-1 MB), so there is no growth-rate
field or trajectory of lattice/nutrient/inhibitor snapshots to show -- the gap
trajectory (saved at full resolution regardless) is shown instead, since it is
often more informative for judging whether a run merged or stabilized.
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
# CONFIGURATION -- EDIT FOR YOUR CLUSTER
# =============================================================================

const BASE_DIR = "/scratch/your_account/your_results_dir"
const DATA_DIR = joinpath(BASE_DIR, "data")
const PLOTS_DIR = joinpath(BASE_DIR, "plots")

println("Directories:")
println("  Data: $DATA_DIR")
println("  Plots: $PLOTS_DIR")
println()

mkpath(PLOTS_DIR)

try
    gr(show=false)
    println("GR plotting backend configured")
catch e
    println("Could not configure GR backend: $e")
end
println()

# =============================================================================
# PLOTTING
# =============================================================================

function create_final_state_plot(final_lattice, final_nutrient, final_inhibitor,
                                  times_recorded, gap_distances_recorded,
                                  title_text=""; initial_nutrient=nothing)
    p1 = heatmap(final_lattice, title="Cells", aspect_ratio=:equal,
                 color=:viridis, colorbar_title="Colony ID")

    if !isnothing(initial_nutrient)
        p2 = heatmap(final_nutrient, title="Nutrient", aspect_ratio=:equal,
                     color=:plasma, clims=(0, initial_nutrient), colorbar_title="Concentration")
    else
        p2 = heatmap(final_nutrient, title="Nutrient", aspect_ratio=:equal,
                     color=:plasma, colorbar_title="Concentration")
    end

    max_inhibitor = maximum(final_inhibitor)
    p3 = heatmap(final_inhibitor, title="Inhibitor", aspect_ratio=:equal,
                 color=:reds, clims=(0, max(max_inhibitor, 1e-9)), colorbar_title="Concentration")

    p4 = plot(times_recorded, gap_distances_recorded, title="Gap distance vs. time",
              xlabel="time", ylabel="gap", lw=2, color=:steelblue, legend=false)

    combined_plot = plot(p1, p2, p3, p4, layout=(2, 2), size=(1000, 800))
    isempty(title_text) || plot!(combined_plot, plot_title=title_text)
    return combined_plot
end

"""
Fallback: parse parameters out of the filename if a result has no `parameters`
field. Handles the `twoCol_r{r}_uo{u0}_gap{gap0}_rep{rep}.jls` convention used
by both sweep scripts here.
"""
function parse_filename(filename)
    parts = split(replace(filename, ".jls" => ""), "_")
    params = Dict{String,Any}()
    for part in parts
        if startswith(part, "r") && length(part) <= 3 && all(isdigit, part[2:end])
            params["r"] = parse(Int, part[2:end])
        elseif startswith(part, "uo")
            params["u0"] = parse(Float64, replace(part[3:end], "p" => "."))
        elseif startswith(part, "gap")
            params["gap0"] = parse(Int, part[4:end])
        elseif startswith(part, "rep")
            params["replicate"] = parse(Int, part[4:end])
        end
    end
    return params
end

function process_result_file(filepath, filename)
    try
        payload = deserialize(filepath)

        if hasproperty(payload, :parameters) && hasproperty(payload, :result)
            params = payload.parameters
            res = payload.result
        else
            println("  Unrecognized result structure for $filename, attempting filename-only fallback")
            params = parse_filename(filename)
            res = payload
        end

        final_lattice   = res.final_lattice
        final_nutrient  = res.final_nutrient
        final_inhibitor = res.final_inhibitor
        times_recorded          = res.times_recorded
        gap_distances_recorded  = res.gap_distances_recorded

        initial_nutrient = get(params, "u0", nothing)
        r_str    = haskey(params, "r") ? string(params["r"]) : "?"
        u0_str   = !isnothing(initial_nutrient) ? @sprintf("%.1f", initial_nutrient) : "?"
        gap_str  = haskey(params, "gap0") ? string(params["gap0"]) : "?"
        rep_str  = haskey(params, "replicate") ? string(params["replicate"]) : "?"

        title_text = "r=$r_str, u0=$u0_str, gap0=$gap_str, rep=$rep_str"

        plot_result = create_final_state_plot(
            final_lattice, final_nutrient, final_inhibitor,
            times_recorded, gap_distances_recorded,
            title_text; initial_nutrient=initial_nutrient
        )

        plot_filename = replace(filename, ".jls" => "_final.png")
        savefig(plot_result, joinpath(PLOTS_DIR, plot_filename))
        return true
    catch e
        println("  Error processing $filename: $e")
        return false
    end
end

# =============================================================================
# MAIN
# =============================================================================

println("=" ^ 80)
println("PROCESSING RESULTS")
println("=" ^ 80)
println()

result_files = filter(f -> endswith(f, ".jls"), readdir(DATA_DIR))
println("Found $(length(result_files)) result files")
println()

if isempty(result_files)
    println("No result files found in $DATA_DIR")
    println("Make sure simulations have been run first.")
    exit(0)
end

success_count = 0
failed_count = 0

for (i, filename) in enumerate(result_files)
    filepath = joinpath(DATA_DIR, filename)
    println("[$i/$(length(result_files))] Processing: $filename")

    if process_result_file(filepath, filename)
        success_count += 1
        println("  Plot saved")
    else
        failed_count += 1
    end

    if i % 10 == 0
        progress_pct = round(100 * i / length(result_files), digits=1)
        println()
        println("  Progress: [$i/$(length(result_files))] $progress_pct%")
        println("  Success: $success_count | Failed: $failed_count")
        println()
    end
end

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
