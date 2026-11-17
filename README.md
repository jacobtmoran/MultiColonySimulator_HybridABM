# ColonySimulation

Hybrid agent-based multi-colony growth simulator (Julia) with tau-leaping stochastic birth events and reaction–diffusion dynamics of nutrient/inhibitor fields studied in Moran et al. (2026), "Minding the gap: collective determinants of multiscale structure across interacting bacterial colonies"

## Update (v1.1.0)

This revision replaces the growth/division rule with a friction-screened ("`L_push`") mechanical pushing rule (a division that would push a chain of `m` occupied cells to reach empty space is accepted with probability `exp(-m/L_push)`, rather than unconditionally succeeding), matching the model described in the main text. `L_push -> Inf` recovers the original unconditional-pushing behavior, so existing code that doesn't pass `L_push` is unaffected. It also adds `ColonySimulation1D`, the one-dimensional reduction used for the Damköhler-number analysis (Fig. 4 and SI).

## System requirements and installation

**Operating system:** None of the code is platform-specific; it has been run on Windows, and should work identically on macOS and Linux since it relies only on Julia and its standard/registered packages.

**Programming language:** Julia (tested on v1.12.6; no language features are used that would be expected to break on other reasonably recent 1.x releases).

**Dependencies:** `Distributions`, `LinearAlgebra`, `Random`, `Serialization`, `SparseArrays`, `Statistics` (all part of the Julia standard library or installable via `Pkg.add`); optionally `CSV`, `DataFrames`, `MAT`, `Plots` for data I/O and visualization (see Dependencies, below).

**Non-standard hardware:** None required. The model runs on a single CPU core; no GPU or specialized hardware is needed. The large parameter sweeps reported in the paper were run on an HPC cluster (see `hpc_sweep_scripts/`) purely for throughput across many independent conditions, not because any individual simulation requires cluster-scale resources.

**Typical install time:** There is no package to build -- the module is distributed as plain `.jl` source files (see Quick start, below), so "installation" is just downloading them, which takes seconds. If Julia itself is not already installed, installing it separately takes a few minutes (see https://julialang.org/downloads/).

## Quick start

Download `ColonySimulation.jl` and `ColonySimulation_helpers.jl` (2D model), and/or `ColonySimulation1D.jl` and `ColonySimulation1D_helpers.jl` (1D reduction), then in a Julia REPL:

```julia
push!(LOAD_PATH, "./path/to/files")
using ColonySimulation      # 2D model
using ColonySimulation1D    # 1D reduction (optional)
```

Alternatively, copy the `.jl` files into your working directory and use the
same `push!` command with `"."` as the path.

## Minimal usage examples

These examples assume you've executed `push!(LOAD_PATH, "./")` (or the
appropriate path) and `using ColonySimulation`.

### 1) Nutrient-only simulation

Set inhibitor production parameters to zero (`k_Ig=0.0`, `k_I0=0.0`) to run a
nutrient-only simulation.

```julia
using ColonySimulation

nx, ny = 200, 200
colony1 = (75, 100); colony2 = (125, 100)

l0, u0, i0 = ColonySimulation.setup_two_colonies(nx, ny, colony1, colony2, 10.0, 0.0)

params = SimParams(
    D_nutrient=5.0, k_u=10.0, u_M=1.0, g=1.0,
    D_inhibitor=5.0, I_M=1.0,
    t2record=collect(0.0:0.5:10.0);
    nx=nx, ny=ny,
    gamma=0.0, mass_conserved=true,
    k_Ig=0.0, k_I0=0.0,
    gap_stability_steps=500, gap_tolerance=0.0,
    initial_colony_positions=[colony1, colony2]
)

l_traj, u_traj, i_traj, growth_traj, gap_all, gap_recorded, t_rec =
    ColonySimulation.evolve_colony_nutrient_inhibitor(l0, u0, i0, [colony1, colony2], params)
```

### 2) Nutrient + inhibitor simulation, with mechanical screening (gap-based stopping)

Enable inhibitor production via `k_Ig`/`k_I0`, set `gap_stability_steps` to
allow gap-based stopping, and pass `L_push` to enable the friction-screened
pushing rule used in the paper (`L_push=5.0` there; omit this argument, or
pass `L_push=Inf`, to recover unconditional rigid pushing).

```julia
using ColonySimulation

nx, ny = 200, 200
colony1 = (75, 100); colony2 = (125, 100)

l0, u0, i0 = ColonySimulation.setup_two_colonies(nx, ny, colony1, colony2, 250.0, 0.0)

params = SimParams(
    D_nutrient=5.0, k_u=10.0, u_M=1.0, g=1.0,
    D_inhibitor=5.0, I_M=1.0,
    t2record=collect(0.0:10.0:1000.0);
    nx=nx, ny=ny,
    gamma=0.0001, mass_conserved=false,
    k_Ig=20.0, k_I0=0.0,
    gap_stability_steps=500, gap_tolerance=0.0,
    initial_colony_positions=[colony1, colony2],
    L_push=5.0
)

l_traj, u_traj, i_traj, growth_traj, gap_all, gap_recorded, t_rec =
    ColonySimulation.evolve_colony_nutrient_inhibitor(l0, u0, i0, [colony1, colony2], params)
```

### 3) 1D reduction (`ColonySimulation1D`)

Used to efficiently sweep a wide range of inhibitor kinetics near the gap
midline between two large colonies, where the fronts are locally flat (see
Methods and SI of the paper). Positions are 1D lattice indices (`Int`), not
`(x,y)` tuples, and fields are vectors, not matrices; the rest of the API
mirrors the 2D model.

```julia
using ColonySimulation1D

nx = 600
colony1_pos = 250; colony2_pos = 350

l0, u0, i0 = ColonySimulation1D.setup_two_colonies(nx, colony1_pos, colony2_pos, 100.0, 0.0)

params = ColonySimulation1D.SimParams(
    5.0, 10.0, 1.0, 1.0, 5.0, 5.0, collect(0.0:0.5:3000.0);
    seed=1, nx=nx,
    gamma=0.0, mass_conserved=false,
    k_Ig=0.0, k_I0=10.0,
    gap_stability_steps=1000, gap_tolerance=1.0,
    initial_colony_positions=[colony1_pos, colony2_pos],
    L_push=5.0
)

l_traj, u_traj, i_traj, growth_traj, gap_all, gap_recorded, t_rec =
    ColonySimulation1D.evolve_colony_nutrient_inhibitor(l0, u0, i0, [colony1_pos, colony2_pos], params)
```

## HPC / sweep script notes

Example HPC setup scripts are provided under `hpc_sweep_scripts/`, organized
into two sweep types:

- `hpc_sweep_scripts/main_sweep/` — `sweep_template.jl` (2D, `ColonySimulation`)
  sweeps initial separation × replicate seeds at fixed nutrient/inhibitor
  parameters; `generate_job_scripts.jl` fills in the template's placeholders
  (`u0`, model scenario, grid size, `L_push`, ...) to produce one script per
  condition; `generate_slurm_submissions.jl` generates the corresponding
  SLURM submission scripts.
- `hpc_sweep_scripts/gamma_sweep/` — the same idea, varying the inhibitor
  degradation rate `gamma` (via its characteristic length scale `L_I`)
  instead of the model scenario. Uses SLURM job arrays (`sweep_template_gamma_array.jl`)
  to keep the total submitted-job count manageable at this sweep's larger
  parameter count.
- `hpc_sweep_scripts/generate_plots.jl` — reads the `.jls` result files
  produced by either sweep and renders a 4-panel summary plot per simulation
  (final cell/nutrient/inhibitor fields, plus gap distance vs. time).

To adapt these scripts for your cluster:

1. Ensure the module files (`ColonySimulation.jl`, `ColonySimulation_helpers.jl`,
   and/or `ColonySimulation1D.jl`, `ColonySimulation1D_helpers.jl`) are in a
   path accessible to your job scripts.
2. Each script has a `push!(LOAD_PATH, "...")` line and output-directory
   constants marked "EDIT FOR YOUR CLUSTER" — update these to point to the
   correct directories.
3. Adjust any cluster-specific SLURM settings (partition, account, time
   limits, module-load commands) in `generate_slurm_submissions.jl`.

## Key exported API

Both `ColonySimulation` (2D) and `ColonySimulation1D` (1D) export:

- `SimParams` — simulation configuration struct
- `evolve_colony_nutrient_inhibitor(lattice, nutrient, inhibitor, init_positions, params)` — main simulation runner
- `setup_two_colonies(...)` — helper to initialize a two-colony setup

`ColonySimulation1D` additionally exports `setup_single_colony(...)`.

Returned objects (typical): `lattice_traj`, `nutrient_traj`, `inhibitor_traj`,
`growth_rate_traj`, `gap_distances`, `gap_distances_recorded`, `times_recorded`.

## Files included

- `ColonySimulation.jl` — main 2D module
- `ColonySimulation_helpers.jl` — 2D helper functions
- `ColonySimulation1D.jl` — 1D reduction module
- `ColonySimulation1D_helpers.jl` — 1D helper functions
- `hpc_sweep_scripts/main_sweep/` — example 2D HPC sweep template + job/SLURM generators
- `hpc_sweep_scripts/gamma_sweep/` — example inhibitor-degradation-rate HPC sweep template + job/SLURM generators
- `hpc_sweep_scripts/generate_plots.jl` — quick-look plotting utility for either sweep's results

## Dependencies

The code uses standard Julia packages: `Distributions`, `LinearAlgebra`,
`Random`, `Serialization`, `SparseArrays`, `Statistics`. These are part of the
Julia standard library or can be added via `using Pkg; Pkg.add("PackageName")`.
If you need CSV, DataFrames, MAT, or Plots for data I/O and visualization,
install them as needed.

## License

MIT License

Copyright (c) 2026 Jacob Moran

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
