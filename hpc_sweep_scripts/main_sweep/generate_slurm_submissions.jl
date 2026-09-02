#!/usr/bin/env julia
# =============================================================================
# Generate SLURM batch scripts for the v2 (matched-u0 x gap0) sweep
# =============================================================================
# Creates one .slurm file per generated sweep_r*.jl job script, plus a master
# submit_all_jobs.sh. Each job runs one sweep script multithreaded (14 gap0 x 10
# seeds = 140 sims per job).
#
# EDIT the SLURM_CONFIG / MODULE_LOAD_COMMANDS below to match your cluster before
# submitting. (Defaults mirror the preprint's UMich Great Lakes-style settings.)
# =============================================================================

using Printf, Dates

const SLURM_CONFIG = Dict(
    "partition"     => "standard",
    "cpus_per_task" => 36,          # threads per job (julia --threads=$SLURM_CPUS_PER_TASK)
    "mem"           => "64G",
    "time"          => "24:00:00",  # wall limit; low-u0 inhibitor jobs are the slowest (~2-3 h)
    "account"       => "zamanlh0",  # <-- EDIT: allocation/account (empty string to omit)
    "email"         => "",          # <-- EDIT: notification email (empty to omit)
    "email_type"    => "BEGIN,END",
)

const MODULE_LOAD_COMMANDS = [
    "module load julia",   # <-- EDIT: pin a version if your cluster requires, e.g. julia/1.11.6
]

function generate_slurm_script(sweep_script_name, output_dir)
    job_name = replace(sweep_script_name, ".jl" => "")
    L = String[]
    push!(L, "#!/bin/bash")
    push!(L, "")
    push!(L, "#SBATCH --job-name=$(job_name)")
    push!(L, "#SBATCH --partition=$(SLURM_CONFIG["partition"])")
    push!(L, "#SBATCH --nodes=1")
    push!(L, "#SBATCH --cpus-per-task=$(SLURM_CONFIG["cpus_per_task"])")
    push!(L, "#SBATCH --mem=$(SLURM_CONFIG["mem"])")
    push!(L, "#SBATCH --time=$(SLURM_CONFIG["time"])")
    isempty(SLURM_CONFIG["account"]) || push!(L, "#SBATCH --account=$(SLURM_CONFIG["account"])")
    if !isempty(SLURM_CONFIG["email"])
        push!(L, "#SBATCH --mail-user=$(SLURM_CONFIG["email"])")
        push!(L, "#SBATCH --mail-type=$(SLURM_CONFIG["email_type"])")
    end
    push!(L, "#SBATCH --output=slurm_logs/$(job_name)_%j.out")
    push!(L, "#SBATCH --error=slurm_logs/$(job_name)_%j.err")
    push!(L, "")
    push!(L, "echo \"Job started: \$(date) on \$HOSTNAME (JobID \$SLURM_JOB_ID, \$SLURM_CPUS_PER_TASK cpus)\"")
    push!(L, "")
    for cmd in MODULE_LOAD_COMMANDS; push!(L, cmd); end
    push!(L, "")
    push!(L, "cd \$SLURM_SUBMIT_DIR")
    push!(L, "julia --threads=\$SLURM_CPUS_PER_TASK $(sweep_script_name)")
    push!(L, "")
    push!(L, "echo \"Job completed: \$(date)\"")

    slurm_name = replace(sweep_script_name, ".jl" => ".slurm")
    open(joinpath(output_dir, slurm_name), "w") do f
        for line in L; println(f, line); end
    end
    return slurm_name
end

function generate_master(slurm_scripts, output_dir)
    master = joinpath(output_dir, "submit_all_jobs.sh")
    open(master, "w") do f
        println(f, "#!/bin/bash")
        println(f, "# Master submission script for v2 matched-u0 x gap0 sweep")
        println(f, "# Generated: $(now())")
        println(f, "# Submits $(length(slurm_scripts)) jobs (3 models x 18 u0).")
        println(f, "")
        println(f, "mkdir -p slurm_logs")
        println(f, "echo \"Submitting $(length(slurm_scripts)) jobs...\"")
        println(f, "")
        for (i, s) in enumerate(slurm_scripts)
            println(f, "echo \"[$i/$(length(slurm_scripts))] sbatch $s\"")
            println(f, "sbatch $s")
            i < length(slurm_scripts) && println(f, "sleep 0.1")
        end
        println(f, "")
        println(f, "echo \"All jobs submitted. Check: squeue -u \$USER\"")
    end
    try; chmod(master, 0o755); catch; end   # chmod may be a no-op/unsupported on Windows
    return master
end

function main()
    script_dir = @__DIR__
    println("="^80); println("v2 SLURM Submission Generator"); println("="^80)

    sweep_scripts = sort(filter(f -> startswith(f, "sweep_r") && endswith(f, ".jl"), readdir(script_dir)))
    if isempty(sweep_scripts)
        println("No sweep_r*.jl scripts found -- run generate_job_scripts_v2.jl first."); return
    end
    println("Found $(length(sweep_scripts)) sweep scripts")
    println("SLURM: partition=$(SLURM_CONFIG["partition"]), cpus=$(SLURM_CONFIG["cpus_per_task"]), mem=$(SLURM_CONFIG["mem"]), time=$(SLURM_CONFIG["time"]), account=$(SLURM_CONFIG["account"])")
    println()

    slurm_scripts = String[]
    for s in sweep_scripts
        push!(slurm_scripts, generate_slurm_script(s, script_dir))
    end
    println("✓ Generated $(length(slurm_scripts)) .slurm files")

    master = generate_master(slurm_scripts, script_dir)
    println("✓ Generated master: $(basename(master))")
    mkpath(joinpath(script_dir, "slurm_logs"))
    println("✓ Created slurm_logs/ directory")
    println()
    println("="^80)
    println("NEXT STEPS")
    println("="^80)
    println("  1. Verify SLURM_CONFIG (account, partition, mem, time) + MODULE_LOAD_COMMANDS match your cluster")
    println("  2. Verify SRC_PATH and BASE_OUTPUT_DIR inside the sweep_r*.jl scripts")
    println("  3. Copy hpc_sweep_v2/ (incl. src module) to the cluster")
    println("  4. Submit: bash submit_all_jobs.sh   (monitor: squeue -u \$USER)")
    println("="^80)
end

main()
