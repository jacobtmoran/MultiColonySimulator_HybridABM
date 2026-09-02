#!/usr/bin/env julia
# =============================================================================
# Generate SLURM job-array scripts for the r=2 x gamma(L_I) extension sweep
# =============================================================================
# One .slurm file per tier (tier1_near_threshold, tier2_saturated), each using
# --array=1-N. Each array task runs CLUMP_SIZE simulations IN PARALLEL (one per
# thread -- see sweep_template_gamma_array.jl), so cpus-per-task and mem below
# scale with CLUMP_SIZE. This is what lets both tiers be submitted together in
# a single "submit_all_jobs.sh": at CLUMP_SIZE=2 the two tiers need only ~2520
# array tasks total (instead of 5040 with one sim/task), comfortably clearing a
# cluster's submitted-jobs-per-account cap (e.g. Great Lakes' ~5000) with room
# to spare for anything else you have queued.
#
# %THROTTLE below caps how many array tasks run concurrently (`--array=1-N%T`),
# which is considerate of shared cluster/filesystem load when many small jobs
# land at once -- tune for your account's fairshare/QOS. This is unrelated to
# CLUMP_SIZE and does not affect the submitted-jobs count.
#
# EDIT SLURM_CONFIG / MODULE_LOAD_COMMANDS / THROTTLE below to match your cluster.
# =============================================================================

using Printf, Dates

const THROTTLE = 200   # max concurrently-running array tasks per tier

const SLURM_CONFIG = Dict(
    "partition"     => "standard",
    "cpus_per_task" => 2,             # = CLUMP_SIZE in sweep_template_gamma_array.jl (1 thread/sim)
    "mem"           => "8G",          # ~2x the single-sim estimate (4G) for CLUMP_SIZE=2 concurrent sims
    "account"       => "zamanlh0",    # <-- EDIT: allocation/account (empty string to omit)
    "email"         => "jtmoran@umich.edu",
    "email_type"    => "END,FAIL",    # BEGIN omitted -- would fire once per array task (thousands of emails)
)

const MODULE_LOAD_COMMANDS = [
    "module load julia",   # <-- EDIT: pin a version if your cluster requires
]

# read back the array size and walltime request from the generated .jl file itself -- both were
# computed by generate_job_scripts_gamma.jl and embedded there as marker comments
# ("# ARRAY_TASKS: N", "# PLANNED_WALLTIME: HH:MM:SS"), so nothing needs to be hand-duplicated here.
function read_marker(src, key)
    m = match(Regex("^# $(key):\\s*(\\S+)", "m"), src)
    m === nothing && error("could not find a '# $key: ...' marker in sweep script")
    return m.captures[1]
end

function generate_slurm_script(sweep_script_name, output_dir)
    job_name = replace(sweep_script_name, ".jl" => "")
    src = read(joinpath(output_dir, sweep_script_name), String)
    total_tasks = parse(Int, read_marker(src, "ARRAY_TASKS"))
    time_req = read_marker(src, "PLANNED_WALLTIME")

    L = String[]
    push!(L, "#!/bin/bash")
    push!(L, "")
    push!(L, "#SBATCH --job-name=$(job_name)")
    push!(L, "#SBATCH --partition=$(SLURM_CONFIG["partition"])")
    push!(L, "#SBATCH --array=1-$(total_tasks)%$(THROTTLE)")
    push!(L, "#SBATCH --nodes=1")
    push!(L, "#SBATCH --cpus-per-task=$(SLURM_CONFIG["cpus_per_task"])")
    push!(L, "#SBATCH --mem=$(SLURM_CONFIG["mem"])")
    push!(L, "#SBATCH --time=$(time_req)")
    isempty(SLURM_CONFIG["account"]) || push!(L, "#SBATCH --account=$(SLURM_CONFIG["account"])")
    if !isempty(SLURM_CONFIG["email"])
        push!(L, "#SBATCH --mail-user=$(SLURM_CONFIG["email"])")
        push!(L, "#SBATCH --mail-type=$(SLURM_CONFIG["email_type"])")
    end
    push!(L, "#SBATCH --output=slurm_logs/$(job_name)_%A_%a.out")
    push!(L, "#SBATCH --error=slurm_logs/$(job_name)_%A_%a.err")
    push!(L, "")
    push!(L, "echo \"Task started: \$(date) on \$HOSTNAME (JobID \$SLURM_ARRAY_JOB_ID, TaskID \$SLURM_ARRAY_TASK_ID)\"")
    push!(L, "")
    for cmd in MODULE_LOAD_COMMANDS; push!(L, cmd); end
    push!(L, "")
    push!(L, "cd \$SLURM_SUBMIT_DIR")
    push!(L, "julia --threads=\$SLURM_CPUS_PER_TASK $(sweep_script_name)")
    # Capture and propagate julia's exit code explicitly -- without this, a crash (e.g. a native
    # segfault inside a C library like CHOLMOD, which bypasses Julia's own exception handling and
    # exit(1)-on-failure logic entirely) is silently swallowed by the trailing echo below, and
    # SLURM/sacct reports the task as COMPLETED even though it did nothing.
    push!(L, "EXIT_CODE=\$?")
    push!(L, "")
    push!(L, "echo \"Task completed: \$(date) (exit code \$EXIT_CODE)\"")
    push!(L, "exit \$EXIT_CODE")

    slurm_name = replace(sweep_script_name, ".jl" => ".slurm")
    open(joinpath(output_dir, slurm_name), "w") do f
        for line in L; println(f, line); end
    end
    return slurm_name, total_tasks, time_req
end

# Great Lakes (and most SLURM sites) count EVERY array task as its own submitted job the moment
# `sbatch` runs -- the %THROTTLE above only caps how many tasks may be RUNNING at once, it does
# NOT reduce how many count against the account's MaxSubmitJobs limit. At CLUMP_SIZE=2 (see
# sweep_template_gamma_array.jl), tier1 (1400 tasks) + tier2 (1120 tasks) = 2520 total, comfortably
# under a 5000-job account cap with room left for anything else you have queued -- this safety cap
# is kept as a general guard (and this logic still auto-splits into staged batches if CLUMP_SIZE or
# the grids are ever changed enough to no longer fit).
const JOB_SUBMIT_SAFETY_CAP = 4500

function batch_submission_scripts(entries, output_dir)
    # entries = [(slurm_name, total_tasks), ...] in the order tiers were generated (tier1 first).
    # Greedily pack tiers into batches, each kept under JOB_SUBMIT_SAFETY_CAP total tasks.
    batches = Vector{Vector{Tuple{String,Int}}}()
    running_total = 0
    for e in entries
        if isempty(batches) || running_total + e[2] > JOB_SUBMIT_SAFETY_CAP
            push!(batches, Tuple{String,Int}[])
            running_total = 0
        end
        push!(batches[end], e)
        running_total += e[2]
    end

    scripts = String[]
    for (i, batch) in enumerate(batches)
        batch_total = sum(e[2] for e in batch)
        name = length(batches) == 1 ? "submit_all_jobs.sh" : "submit_batch$(i)_of_$(length(batches)).sh"
        open(joinpath(output_dir, name), "w") do f
            println(f, "#!/bin/bash")
            println(f, "# Batch $i/$(length(batches)) submission for the r=2 x gamma(L_I) extension sweep")
            println(f, "# Generated: $(now())")
            println(f, "# Submits $(length(batch)) job array(s), $batch_total tasks total (account cap ~5000).")
            println(f, "")
            if i > 1
                println(f, "echo \"Before running this: check that enough of the previous batch has\"")
                println(f, "echo \"finished to free up job slots (this batch needs room for $batch_total more).\"")
                println(f, "echo \"  squeue -u \$USER -h -t pending,running | wc -l\"")
                println(f, "echo \"Press Ctrl+C now if you haven't checked yet; continuing in 10s...\"")
                println(f, "sleep 10")
                println(f, "")
            end
            println(f, "mkdir -p slurm_logs")
            println(f, "echo \"Submitting $(length(batch)) job array(s)...\"")
            println(f, "")
            for (s, _) in batch
                println(f, "echo \"sbatch $s\"")
                println(f, "sbatch $s")
            end
            println(f, "")
            println(f, "echo \"Batch $i/$(length(batches)) submitted. Check: squeue -u \$USER\"")
            if i < length(batches)
                nxt = "submit_batch$(i+1)_of_$(length(batches)).sh"
                println(f, "echo \"Once this batch is mostly/fully finished, run: bash $nxt\"")
            end
        end
        try; chmod(joinpath(output_dir, name), 0o755); catch; end
        push!(scripts, name)
    end
    return scripts, batches
end

function main()
    script_dir = @__DIR__
    println("="^80); println("r=2 x gamma(L_I) extension: SLURM array submission generator"); println("="^80)

    sweep_scripts = sort(filter(f -> startswith(f, "sweep_gamma_tier") && endswith(f, ".jl"), readdir(script_dir)))
    if isempty(sweep_scripts)
        println("No sweep_gamma_tier*.jl scripts found -- run generate_job_scripts_gamma.jl first."); return
    end
    println("Found $(length(sweep_scripts)) tier scripts")
    println("SLURM: partition=$(SLURM_CONFIG["partition"]), cpus=$(SLURM_CONFIG["cpus_per_task"]), mem=$(SLURM_CONFIG["mem"]), throttle=$THROTTLE, account=$(SLURM_CONFIG["account"])")
    println()

    entries = Tuple{String,Int}[]
    for s in sweep_scripts
        name, total_tasks, time_req = generate_slurm_script(s, script_dir)
        push!(entries, (name, total_tasks))
        println("  ✓ $name  (--array=1-$total_tasks%$THROTTLE, time=$time_req)")
    end
    total_all = sum(e[2] for e in entries)
    println()
    println("Total tasks across all tiers: $total_all  (account submit-limit safety cap: $JOB_SUBMIT_SAFETY_CAP)")

    batch_scripts, batches = batch_submission_scripts(entries, script_dir)
    mkpath(joinpath(script_dir, "slurm_logs"))
    println("✓ Created slurm_logs/ directory")
    println()
    if length(batch_scripts) == 1
        println("✓ Generated: $(batch_scripts[1])  (all $total_all tasks fit in one batch under the safety cap)")
    else
        println("✓ Generated $(length(batch_scripts)) staged batch scripts (tiers don't all fit under the safety cap at once):")
        for (name, batch) in zip(batch_scripts, batches)
            println("    $name : $(join(first.(batch), ", "))  ($(sum(last.(batch))) tasks)")
        end
    end
    println()
    println("="^80)
    println("NEXT STEPS")
    println("="^80)
    println("  1. Verify SLURM_CONFIG (account, partition, mem) + THROTTLE + MODULE_LOAD_COMMANDS match your cluster")
    println("  2. Verify SRC_PATH and BASE_OUTPUT_DIR inside the sweep_gamma_tier*.jl scripts")
    println("  3. Copy hpc_sweep_v2_gamma/ (incl. src module) to the cluster")
    if length(batch_scripts) == 1
        println("  4. Submit: bash $(batch_scripts[1])   (monitor: squeue -u \$USER)")
    else
        println("  4. Submit batch 1: bash $(batch_scripts[1])   (monitor: squeue -u \$USER)")
        println("  5. Once batch 1 has mostly/fully finished (check `squeue -u \$USER -h -t pending,running | wc -l`")
        println("     is comfortably below 5000), submit the next batch: bash $(batch_scripts[2])")
        length(batch_scripts) > 2 && println("     ...and so on for any remaining batches.")
    end
    println("  " * string(length(batch_scripts) == 1 ? 5 : 6) * ". After the first batch of tasks lands, sanity-check wall-clock usage with")
    println("     sacct --format=JobID,Elapsed,MaxRSS -j <array_job_id> and adjust TIER1/TIER2 estimates in")
    println("     generate_job_scripts_gamma.jl if needed (SEC_PER_TIMEUNIT/SAFETY_FACTOR), then regenerate.")
    println("="^80)
end

main()
