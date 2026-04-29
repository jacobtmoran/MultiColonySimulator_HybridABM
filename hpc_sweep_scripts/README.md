# HPC Sweep Scripts for Colony Simulation

This directory contains scripts for running large-scale parameter sweeps of the colony simulation model on HPC clusters.

## Overview

The sweep is designed to study the effects of:
- **k_Ig**: Growth-dependent inhibitor production
- **k_I0**: Baseline inhibitor production (k_u for k_Ig=0, 0 otherwise)
- **gamma**: Inhibitor degradation rate (D/L², D/(L/2)², D/(L/100)²)
- **u_0**: Initial nutrient levels
- **separation**: Initial colony separation distances
- **replicates**: Multiple runs with different seeds

## File Structure

```
hpc_sweep_scripts/
├── README.md                          # This file
├── generate_job_scripts.jl            # Generates all sweep scripts
├── sweep_template.jl                  # Template for individual jobs
├── sweep_kig*_kio*_gam*_uo*.jl       # Generated sweep scripts (100 files)
├── generate_plots.jl                  # Generate heatmap plots from results
└── generate_slurm_submissions.jl      # Generate SLURM submission scripts

YYYY_MM_DD_results/
├── data/                              # Serialized simulation results (.jls files)
└── plots/                             # Generated heatmap plots (.png files)
```

## Workflow

### 1. Generate Job Scripts

The job scripts have already been generated. If you need to regenerate them:

```bash
cd hpc_sweep_scripts
julia generate_job_scripts.jl
```

This creates individual sweep scripts, one for each combination of (k_Ig, k_I0, gamma, u_0).

### 2. Run Simulations

Each generated script can be run independently. For local testing:

```bash
julia --threads=auto sweep_kig00_kio10p0_gam1_uo10p0.jl
```

For HPC submission, use the appropriate job scheduler. Example SLURM script:

```bash
#!/bin/bash
#SBATCH --job-name=colony_sim
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --mem=32G

module load julia

julia --threads=$SLURM_CPUS_PER_TASK sweep_kig00_kio10p0_gam1_uo10p0.jl
```

### 3. Generate Plots

After simulations complete, generate visualization plots:

```bash
julia generate_plots.jl
```

This creates 4-panel heatmap plots for each simulation showing:
- Cell distribution (lattice with colony IDs)
- Nutrient field
- Inhibitor field
- Growth rate field

## Parameter Details

### Fixed Parameters (Global)
- Grid size: 220×220
- Diffusion coefficients: D_nutrient = D_inhibitor = 5.0
- K_U (nutrient consumption): 10.0
- U_M (nutrient Monod constant): 1.0
- G (basal growth rate): 1.0
- I_M (inhibitor Monod constant): 1.0
- Mass conservation: FALSE (non-conserved model)

### Gamma Values
| Index | Expression | Value | Description |
|-------|-----------|--------|-------------|
| 1 | D/L² | 0.0001033058 | Slow degradation |
| 2 | D/(L/2)² | 0.0004132231 | Medium-slow |
| 3 | D/(L/10)² | 0.0103305785 | Medium-fast |
| 4 | D/(L/100)² | 1.0330578512 | Fast degradation |

### k_Ig/k_I0 Combinations
| k_Ig | k_I0 | Description |
|------|------|-------------|
| 0 | 10.0 | Baseline production only (k_u) |
| 5 | 0.0 | Low growth-dependent |
| 10 | 0.0 | Medium growth-dependent |
| 20 | 0.0 | High growth-dependent |
| 100 | 0.0 | Very high growth-dependent |

### Within Each Job
- Separation distances: 20, 30, 40, 46, 50 (run in parallel)
- Replicates: 3 per separation (run in parallel)
- Total: 5 × 3 = 15 simulations per job

## Total Simulation Count

- Parameter combinations: 5 k_Ig cases × 4 gamma values × 5 u_0 values = 100 jobs
- Simulations per job: 5 separations × 3 replicates = 15
- **Total simulations: 1,500**

## Output Files

### Data Files
Format: `nonConserv_kigXX_kioXX_gamXX_uoXX_sepXX_repXX.jls`

Example: `nonConserv_kig05_kio0p0_gam0p000103_uo50p0_sep30_rep02.jls`

Each file contains:
- Simulation parameters
- Full trajectories (lattice, nutrient, inhibitor, growth rate)
- Time points
- Gap analysis data (if available)

### Plot Files
Format: `nonConserv_kigXX_kioXX_gamXX_uoXX_sepXX_repXX_final.png`

4-panel heatmap showing final state of:
1. Cell distribution (colony lineage)
2. Nutrient concentration
3. Inhibitor concentration  
4. Growth rate

## Gap-Based Stopping Criteria

Simulations stop when:
- Gap distance stabilizes (range ≤ 0.0 for 10,000 steps), OR
- Colonies merge (gap ≤ 1.0 for orthogonal adjacency), OR
- Maximum time reached (10,000 time units)

Gap distance is computed between convex hulls of colony boundaries detected using heterozygosity-based methods.

## Customization

To modify parameters:

1. **Change u_0 values**: Edit `U0_VALUES_BY_GAMMA` in `generate_job_scripts.jl`
2. **Change separation distances**: Edit `SEPARATION_DISTANCES` in `sweep_template.jl`
3. **Change number of replicates**: Edit `NUM_REPLICATES` in `sweep_template.jl`
4. **Change gamma values**: Edit `GAMMA_VALUES` in `generate_job_scripts.jl`

After modifications, regenerate scripts:
```bash
julia generate_job_scripts.jl
```

## Notes

- Each job script is independent and can be run in parallel
- Results are saved immediately after each simulation completes
- Scripts automatically skip already-completed simulations
- Progress updates are printed during execution
- All scripts use the unified `ColonySimulation` module from `../src/`

## Troubleshooting

**Problem**: Simulations are slow
- **Solution**: Increase number of Julia threads (`julia --threads=N`)

**Problem**: Memory errors
- **Solution**: Reduce number of parallel simulations by adjusting separation sweep or replicates

**Problem**: Module not found
- **Solution**: Ensure you're running from the project root or `hpc_sweep_scripts/` directory with proper `LOAD_PATH`

**Problem**: Missing plots
- **Solution**: Check that `Plots` package is installed and GR backend is available

## Contact

For questions about these scripts or the simulation model, refer to the main project documentation.
