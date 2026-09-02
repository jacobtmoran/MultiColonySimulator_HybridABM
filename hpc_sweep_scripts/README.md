# HPC Sweep Scripts for Colony Simulation

This directory contains scripts for running the large-scale parameter sweeps
used in the paper on HPC clusters, using the mechanically-screened (`L_push`)
`ColonySimulation` (2D) module.

## Overview

Two sweep types are provided, each varying initial colony separation (`gap0`)
and replicate seed within a script, across scripts fixed at:

- **`main_sweep/`** — model scenario: nutrient-only (`r=0`) vs. two
  inhibitor-on scenarios (`r=2`, `r=3`, differing in `I_M`), across a grid of
  initial nutrient `u0`.
- **`gamma_sweep/`** — inhibitor degradation rate `gamma`, expressed via its
  characteristic length scale `L_I` (`gamma = D/L_I^2`), for the `r=2` model
  only, extending `main_sweep`'s implicit `L_I=100` with `L_I` in `{50, 3}`.

## File Structure

```
hpc_sweep_scripts/
├── README.md                              # This file
├── generate_plots.jl                      # Plot final-state + gap trajectory for either sweep's results
├── main_sweep/
│   ├── sweep_template.jl                  # Template for one (model, u0) job
│   ├── generate_job_scripts.jl            # Fills in the template -> sweep_r{r}_uo{u0}.jl (54 scripts)
│   └── generate_slurm_submissions.jl      # Generates the corresponding .slurm files
└── gamma_sweep/
    ├── sweep_template_gamma_array.jl      # Template for one time-tier job array
    ├── generate_job_scripts.jl            # Fills in the template -> sweep_gamma_{tier}.jl (2 scripts)
    └── generate_slurm_submissions.jl      # Generates the corresponding job-array .slurm files

<your_results_dir>/
├── data/                                  # Serialized simulation results (.jls files)
└── plots/                                 # Generated summary plots (.png files)
```

## Workflow

### 1. Generate job scripts

```bash
cd hpc_sweep_scripts/main_sweep    # or gamma_sweep
julia generate_job_scripts.jl
```

`main_sweep` produces one script per (model, `u0`) combination
(`sweep_r{r}_uo{u0}.jl`, 54 total: 3 models × 18 `u0` values); each sweeps
`gap0` (25:5:90) × 10 replicate seeds internally (140 simulations/script,
7,560 total). `gamma_sweep` instead produces one script per time-budget tier
(`sweep_gamma_tier1_near_threshold.jl`, `sweep_gamma_tier2_saturated.jl`),
each a SLURM job array over its own `(u0, gap0, L_I, seed)` combinations
(5,040 simulations total, split by whether `u0` is near or well above the
nutrient-stall threshold `u0 = k_u/g0 = 10`, since near-threshold runs take
much longer to merge or stabilize).

**Before running the generator**, edit the "EDIT FOR YOUR CLUSTER" markers in
`sweep_template.jl` (or `sweep_template_gamma_array.jl`): the `push!(LOAD_PATH, ...)`
path to this repo's `src/`, and the output `BASE_OUTPUT_DIR`.

### 2. Generate SLURM submission scripts

```bash
julia generate_slurm_submissions.jl
```

Edit the `SLURM_CONFIG`/`MODULE_LOAD_COMMANDS` constants at the top of this
file first (partition, account, module-load command, etc.) — defaults mirror
the settings used for the paper's own runs and will not match your cluster.

### 3. Submit and run

```bash
sbatch sweep_r0_uo10p0.slurm   # or use the generated submit_all_jobs.sh, if present
```

Each job runs its script multithreaded (`julia --threads=$SLURM_CPUS_PER_TASK`);
already-completed simulations (matching output filename already present) are
skipped, so a job can safely be resubmitted after a partial failure.

### 4. Generate plots

From `hpc_sweep_scripts/` (after editing `BASE_DIR` at the top of the script):

```bash
julia generate_plots.jl
```

Produces a 4-panel plot per simulation: final cell/nutrient/inhibitor field
states, plus gap distance vs. time.

## Parameter details

Fixed across both sweeps (see `sweep_template.jl` for the authoritative
values): grid `250x250`, `L_push=5.0`, `D_nutrient=D_inhibitor=5.0`, `k_u=10.0`,
`u_M=1.0`, `g0=1.0`, `k_Ig=0.0` (baseline-only inhibitor production),
`mass_conserved=false`.

### `main_sweep` model scenarios (`r`)

| `r` | `k_I0` | `I_M` | `gamma` | Description |
|-----|--------|-------|---------|-------------|
| 0 | 0.0 | 1.0 (unused) | 0.0 | nutrient-only |
| 2 | 10.0 | 5.0 | `D/(L/2)^2` | inhibitor-on |
| 3 | 10.0 | 10/3 | `D/(L/2)^2` | inhibitor-on |

### `gamma_sweep` degradation-rate values (`r=2` only)

| `L_I` | `gamma = D/L_I^2` | Description |
|-------|-------------------|-------------|
| 100 | 0.0005 | already covered by `main_sweep` (not repeated here) |
| 50 | 0.002 | intermediate |
| 3 | 0.5556 | strongly localized |

### Shared sweep grid

- `u0`: `[2, 3, 4, 5, 7, 9, 10, 11, 13, 15, 25, 50, 75, 100, 125, 150, 200, 300]` (18 values)
- `gap0`: `25:5:90` (14 values)
- Replicate seeds: 10 (`main_sweep`) or as configured (`gamma_sweep`)

## Output files

Format: `twoCol_r{r}_uo{u0}_gap{gap0}_rep{rep}.jls` (Julia `Serialization`),
e.g. `twoCol_r2_uo10p0_gap50_rep03.jls`.

Each file is a `(filename, parameters, result)` named tuple. `result` is a
**lean** save (~0.5-1 MB/simulation) containing:

- `final_lattice`, `final_nutrient`, `final_inhibitor` — final 2D field states only (not full spatiotemporal trajectories)
- `gap_distances` (every raw step), `gap_distances_recorded` (subsampled at recording times), `times_recorded`
- `final_time`, `final_gap`, `final_npop`

`parameters` records every simulation setting (`u0`, `r`, `k_I0`, `I_M`,
`gamma`, `gap0`, `replicate`, `seed`, `grid_size`, `L_push`, ...) needed to
reproduce the run.

## Gap-based stopping criteria

Simulations stop when:
- Colonies merge (gap `<= 1.0`), OR
- Gap distance stabilizes (range `<= 1.0` lattice unit over a trailing
  100-time-unit window), OR
- A colony reaches the lattice boundary, or the population backstop
  (`~90%` of grid sites) is hit.

## Customization

To modify the sweep grid, edit the constants at the top of
`generate_job_scripts.jl` (`U0_VALUES`, `MODELS`/`LI_VALUES`) and/or
`sweep_template.jl`/`sweep_template_gamma_array.jl` (`GAP0_VALUES`,
`NUM_REPLICATES`), then regenerate:

```bash
julia generate_job_scripts.jl
julia generate_slurm_submissions.jl
```

## Notes

- Each generated script is independent and can run in parallel with the others.
- Results are saved immediately after each simulation completes; already-completed
  simulations are skipped on rerun.
- All scripts use the `ColonySimulation` module from `../../src/` (relative to
  `main_sweep/`/`gamma_sweep/`) — update the `push!(LOAD_PATH, ...)` line if
  you relocate the scripts.

## Troubleshooting

**Problem**: Simulations are slow
- **Solution**: Increase Julia threads (`julia --threads=N`, or `--cpus-per-task` in SLURM_CONFIG)

**Problem**: Memory errors
- **Solution**: Reduce `CLUMP_SIZE` (gamma_sweep) or the number of concurrent threads

**Problem**: Module not found
- **Solution**: Check the `push!(LOAD_PATH, ...)` path at the top of the script points to this repo's `src/`

**Problem**: Missing plots
- **Solution**: Check that `Plots` is installed and the GR backend is available

## Contact

For questions about these scripts or the simulation model, refer to the main
project README and the paper's Methods section.
