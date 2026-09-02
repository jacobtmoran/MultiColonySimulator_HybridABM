#!/usr/bin/env julia
# =============================================================================
# Generate v2 HPC job scripts: matched-u0 x gap0 sweep (ColonySimulation)
# =============================================================================
# Produces one sweep script per (model, u0). Each script internally sweeps
# gap0 (25:5:90) x 10 seeds. Three model scenarios share the SAME u0 grid:
#   r = 0 : nutrient-only  (k_I0 = 0,  I_M = 1.0 [unused], gamma = 0)
#   r = 2 : inhibitor-on   (k_I0 = 10, I_M = 5.0,          gamma = D/L_I^2)
#   r = 3 : inhibitor-on   (k_I0 = 10, I_M = 10/3,         gamma = D/L_I^2)
#
# Job count: 3 models x 18 u0 = 54 scripts.
# Sims per script: 14 gap0 x 10 seeds = 140.  Total: 54 x 140 = 7560 simulations.
# =============================================================================

using Printf

# ---- fixed geometry / rate constants (must match sweep_template.jl constants) ----
const GRID_SIZE = 250
const L_PUSH    = 5.0
const D         = 5.0
const K_U       = 10.0
const L_I       = 100.0                 # inhibitor interaction length -> gamma = D/L_I^2
const GAMMA_INH = D / L_I^2             # = 0.0005  (fixed; single value for inhibitor models)

# ---- shared sweep grids ----
const U0_VALUES = [2.0, 3.0, 4.0, 5.0, 7.0, 9.0, 10.0, 11.0, 13.0, 15.0,
                   25.0, 50.0, 75.0, 100.0, 125.0, 150.0, 200.0, 300.0]   # 18 values

# ---- model scenarios: (r, k_I0, I_M, gamma) ----
# r is the label/ratio k_I0/I_M. Nutrient-only is r=0 (k_I0=0 => no inhibitor; gamma irrelevant).
const MODELS = [
    (r=0, k_I0=0.0,  I_M=1.0,      gamma=0.0),          # nutrient-only
    (r=2, k_I0=K_U,  I_M=5.0,      gamma=GAMMA_INH),    # inhibitor, r=2
    (r=3, k_I0=K_U,  I_M=K_U/3,    gamma=GAMMA_INH),    # inhibitor, r=3  (I_M = 10/3 = 3.3333...)
]

function generate_one(model, u0, script_dir)
    template = read(joinpath(script_dir, "sweep_template.jl"), String)
    s = template
    s = replace(s, "__U0_VALUE__"        => @sprintf("%.4f", u0))
    s = replace(s, "__R_VALUE__"         => string(model.r))
    s = replace(s, "__K_I0_VALUE__"      => @sprintf("%.4f", model.k_I0))
    s = replace(s, "__I_M_VALUE__"       => @sprintf("%.10f", model.I_M))
    s = replace(s, "__GAMMA_VALUE__"     => @sprintf("%.10f", model.gamma))
    s = replace(s, "__GRID_SIZE_VALUE__" => string(GRID_SIZE))
    s = replace(s, "__L_PUSH_VALUE__"    => @sprintf("%.4f", L_PUSH))

    u0_str = replace(@sprintf("%.1f", u0), "." => "p")
    name = "sweep_r$(model.r)_uo$(u0_str).jl"
    open(joinpath(script_dir, name), "w") do f; write(f, s); end
    return name
end

function main()
    script_dir = @__DIR__
    println("="^80)
    println("v2 HPC Job Script Generator (matched-u0 x gap0, Lpush)")
    println("="^80)
    println("grid L=$GRID_SIZE, L_push=$L_PUSH, L_I=$L_I -> gamma_inhibitor=$(@sprintf("%.6f", GAMMA_INH))")
    println("u0 grid ($(length(U0_VALUES))): $U0_VALUES")
    println("models: ", [(m.r, m.k_I0, m.I_M, m.gamma) for m in MODELS])
    println("gap0 grid + seeds are set inside sweep_template.jl (25:5:90 x 10)")
    println()

    n = 0
    for m in MODELS
        label = m.r == 0 ? "nutrient-only" : "inhibitor r=$(m.r)"
        println("Model $label (k_I0=$(m.k_I0), I_M=$(m.I_M), gamma=$(m.gamma)):")
        for u0 in U0_VALUES
            name = generate_one(m, u0, script_dir)
            n += 1
            println("  ✓ $name")
        end
    end

    println()
    println("="^80)
    println("GENERATED $n job scripts  (expected 3 models x $(length(U0_VALUES)) u0 = $(3*length(U0_VALUES)))")
    println("Sims/script: $(length(25:5:90)) gap0 x 10 seeds = $(length(collect(25:5:90))*10)")
    println("TOTAL simulations: $(n * length(collect(25:5:90)) * 10)")
    println("="^80)
end

main()
