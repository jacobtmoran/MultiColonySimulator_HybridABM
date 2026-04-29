# ColonySimulation

Hybrid agent-based multi-colony growth simulator (Julia) with tau-leaping stochastic birth events and reaction–diffusion dynamics of nutrient/inhibitor fields studied in Moran et al. (2026), "Minding the gap: collective determinants of multiscale structure across interacting bacterial colonies"

## Quick start

Download `ColonySimulation.jl` and `ColonySimulation_helpers.jl`, then in a
Julia REPL:

```julia
push!(LOAD_PATH, "./path/to/files")
using ColonySimulation
```

Alternatively, copy the two `.jl` files into your working directory and use
the same `push!` command with `"."` as the path.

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

### 2) Nutrient + inhibitor simulation (gap-based stopping)

Enable inhibitor production via `k_Ig`/`k_I0`, and set `gap_stability_steps`
to allow gap-based stopping.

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
    initial_colony_positions=[colony1, colony2]
)

l_traj, u_traj, i_traj, growth_traj, gap_all, gap_recorded, t_rec =
    ColonySimulation.evolve_colony_nutrient_inhibitor(l0, u0, i0, [colony1, colony2], params)
```

## HPC / sweep script notes

Example HPC setup scripts are provided: `sweep_template.jl` (for running
parameter sweeps) and `generate_job_scripts.jl` (for generating SLURM job
submissions).

To adapt these scripts for your cluster:

1. Ensure the module files (`ColonySimulation.jl`, `ColonySimulation_helpers.jl`)
   are in a path accessible to your job scripts.
2. Update the `push!(LOAD_PATH, "...")` line in the script to point to the
   correct directory. For example:

```julia
push!(LOAD_PATH, "/path/to/colony/files")
# or for a local test:
push!(LOAD_PATH, "./")
```

3. Adjust any hardcoded paths, data directories, or cluster-specific settings
   (job name, queue, time limits, etc.) to match your environment.

## Key exported API

- `SimParams` — simulation configuration struct
- `evolve_colony_nutrient_inhibitor(lattice, nutrient, inhibitor, init_positions, params)` — main simulation runner
- `setup_two_colonies(...)` — helper to initialize a two-colony setup

Returned objects (typical): `lattice_traj`, `nutrient_traj`, `inhibitor_traj`,
`growth_rate_traj`, `gap_distances`, `gap_distances_recorded`, `times_recorded`.

## Files included

- `ColonySimulation.jl` — main module
- `ColonySimulation_helpers.jl` — helper functions
- `sweep_template.jl` — example HPC sweep script
- `generate_job_scripts.jl` — helper to generate SLURM job submissions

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
