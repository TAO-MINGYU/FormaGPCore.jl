<div align="center">
  <img src="assets/formagpcore-lockup.svg" alt="FormaGPCore.jl" width="472">
  <p><strong>Symbolic regression with native Julia expression trees.</strong></p>
  <p>FormaGPCore.jl is derived from <a href="https://github.com/astroautomata/SymbolicRegression.jl">SymbolicRegression.jl</a>. We thank its contributors for the work that made this project possible.</p>
  <p>
    <a href="#installation">Install</a> ·
    <a href="#quickstart">Quickstart</a> ·
    <a href="#search-controls">Search controls</a> ·
    <a href="#loss-functions">Loss functions</a> ·
    <a href="#core-gpsr-algorithms">Search algorithms</a> ·
    <a href="#guides">Guides</a>
  </p>
</div>

## Installation

Install FormaGPCore 0.3.1 from the General registry with Julia 1.10 or later.

```julia
using Pkg
Pkg.add(name="FormaGPCore", version="0.3.1")
using FormaGPCore
```

To install the [matching Git tag](https://github.com/TAO-MINGYU/FormaGPCore.jl/tree/0.3.1) directly, use
`Pkg.add(url="https://github.com/TAO-MINGYU/FormaGPCore.jl", rev="0.3.1")`.

## From data to equations

Supply a feature matrix, a target vector, and the operators the search may use. FormaGPCore evolves expression trees across populations, checks their structural and numerical validity, and optimizes their constants. The Hall of Fame records the best expressions by complexity. Its Pareto frontier shows which reductions in loss require a more complex expression.

<div align="center">
  <img src="assets/formagpcore-search.svg" alt="Candidate trees enter constrained evolutionary search, which archives the trade-off between expression complexity and loss." width="860">
</div>

## Search initialization in 0.3.0

A fresh single-output search with squared error can start from fitted
combinations of raw input columns. When division is available, Core can fit
a numerator and denominator together without fixing the constant term of
the denominator. For supported unary operators it can also search on an
inverse transform of the target. It can first remove a measured factor
or a trend and then fit the remaining expression. Sparse fits keep the
terms needed to reproduce a polynomial and can factor it to reduce tree
size. Paired nonlinear terms can be fitted as a sum, product or quotient.

For periodic signals, the search can vary the phase, amplitude and trend
with the inputs. It can fit the carrier and its modulation on separate
variables. The residual search screens additional terms and refits their
coefficients together, using sample weights when supplied. For a noisy
frontier, the default recommendation uses the same sample-size penalty
for extra structure as the initial risk estimate. This can change the
selected equation even when two candidates have similar training errors.

These proposals use the operators enabled for the search. The extra steps
require ordinary real expressions, addition, multiplication and at least 24
observations. They screen at most 512 training rows and can select a subset
of variables for wide inputs. Core checks the complete expression against
the configured constraints and scores it on the training data before it
enters the populations or hall of fame. Evaluation limits apply to the
screening work. Custom losses, dimensional search, population profiles and
user guesses bypass these steps.

## Quickstart

Each column of `X` is one observation. This example gives the search two features and the operators `+`, `-`, `*`, and `cos`. In a serial run on Julia 1.10.3, the search recovered the expression used to generate the targets.

```julia
using FormaGPCore, Random

rng = MersenneTwister(7)
X = 6f0 .* rand(rng, Float32, 2, 160) .- 3f0
y = X[1, :] .^ 2 .+ 2f0 .* cos.(X[2, :]) .- 0.5f0

options = Options(;
    binary_operators=[+, -, *],
    unary_operators=[cos],
    populations=4,
    population_size=32,
    ncycles_per_iteration=35,
    deterministic=true,
    seed=7,
    verbosity=0,
    progress=false,
    save_to_file=false,
)
hall = equation_search(X, y; options, niterations=35, parallelism=:serial)
frontier = calculate_pareto_frontier(hall)

for member in frontier
    println((;
        complexity=compute_complexity(member, options),
        loss=member.loss,
        equation=string_tree(member.tree, options),
    ))
end
```

| Complexity | Training loss | Expression |
| --- | --- | --- |
| 3 | 1.92027 | `x1 * x1` |
| 6 | 0.63319 | `x1 * x1 + cos(x2)` |
| 10 | 0.0 | `x1 * x1 + 2 * cos(x2) - 0.5` |

### Read the result

Each frontier member exposes its tree and loss. Choose a candidate from the frontier and evaluate it on new columns. The second return value indicates whether the numerical evaluation succeeded.

```julia
best = argmin(member -> member.loss, frontier)
X_new = Float32[0 1 2; 0 0.5 1]
prediction, success = eval_tree_array(best.tree, X_new, options)
# prediction ≈ Float32[1.5, 2.255165, 4.580605]
# success == true
```

## Search controls

### Formula type

FormaGPCore infers dimensions through each expression tree. For distance `d`, time `t`, and a speed target, the formula type controls which candidates are admissible.

| `formula_type` | Rule | Example |
| --- | --- | --- |
| `:empirical` | Search without dimensional restrictions. | `d + t` |
| `:semi_theoretical` | Check the internal expression and allow one dimensionful outer coefficient to match the target. | `C_dim * d` |
| `:theoretical` | Require the expression itself to match the target dimension. | `d / t` |

<details>
<summary>Run a dimension-aware search in Julia</summary>

Supply exponents in the order length, mass, time, current, temperature, luminous intensity, and amount of substance. Here the feature has units of length and the target has units of length squared.

```julia
using FormaGPCore

X_length = reshape(Float64[1, 2, 3, 4], 1, :)
y_area = 3 .* vec(X_length) .^ 2
area_options = Options(;
    formula_type=:theoretical,
    binary_operators=[+, *, /, -],
    default_plugins=(),
    populations=1,
    population_size=8,
    tournament_selection_n=3,
    ncycles_per_iteration=2,
    save_to_file=false,
)
area_hall = equation_search(
    X_length, y_area;
    options=area_options,
    niterations=1,
    variable_names=["x1"],
    X_dimensions=[[1, 0, 0, 0, 0, 0, 0]],
    y_dimensions=[2, 0, 0, 0, 0, 0, 0],
    parallelism=:serial,
    verbosity=0,
    progress=false,
)
```

</details>

### Affinity

`feature_affinity` and `operator_affinity` weight legal replacements during mutation. For two available replacements weighted 4 to 1, a 20% uniform exploration share gives selection probabilities of 74% and 26%. `operator_generation_weights` controls a separate choice, the operator drawn when a new node is created.

### Semantic backpropagation

The search can work backward from target values to a subtree's desired outputs. For a tree of the form `x1 + h`, the desired output of `h` is `y - x1` on each observation. The engine can rank eligible replacement subtrees by their agreement with those outputs, then check and score the complete expression. This guides semantic mutation and crossover where the surrounding operators support inversion.

### Population profiles

An `IslandProfile` can give some populations their own search settings, such as affinity matrices, mutation controls, or parent selection. `PopulationProfileGroup` assigns shares of the population count. With five populations and shares of 0.65 and 0.35, the groups receive three and two populations. Within-group migration, between-group migration, and Hall of Fame injection each pass incoming expressions through the receiving population's feature-scope check.

<div align="center">
  <img src="assets/profile-settings-and-migration.svg" alt="Profiles have local search settings. Within-profile, cross-profile, and Hall of Fame migration check the receiving population's allowed features." width="680">
</div>

### Native initialization and RNN-GPSR integration

The backend can score supplied `guesses` and build seed expressions from the training data before formal evolution. Where the operator set permits, it can fit constants in structures such as additive, multiplicative, or periodic terms. With `rnn_gpsr_seeding=true`, an optional `rnn_generator` callback receives tokenized expressions and costs from a short preliminary GPSR run. The backend validates the proposed expressions and admits eligible seeds to the configured populations.

### Search surrogate

For expensive evaluations, enable the optional k-nearest-neighbor surrogate with `Options(surrogate_enabled=true, surrogate_stages=(:offspring,))`. It learns from candidates that received a true evaluation and can screen weak offspring after warmup. An exploration share keeps some screened candidates eligible for evaluation. The Hall of Fame stores true loss values. The surrogate can also guide parent selection or run as a standalone refinement stage.

## Loss functions

Loss determines how each expression is scored. Standard regression uses mean squared error. To reduce the effect of large residuals, use `Options(loss_preset=:pseudo_huber, robust_delta=1.0)`, or choose Huber or log-cosh. The threshold `robust_delta` sets the scale at which the robust loss reduces the influence of larger residuals.

| Data or objective | Julia configuration |
| --- | --- |
| Per-observation weights | Pass `weights` to `equation_search`. |
| Symmetric uncertainty | Use `uncertainty_mode=:symmetry` and pass `extra=(; sigma)`, with one uncertainty per observation. |
| Asymmetric uncertainty | Use `uncertainty_mode=:asymmetry` and pass `extra=(; sigma_minus, sigma_plus)`. The loss uses the uncertainty for the residual's side. |
| Custom objective | Supply an `elementwise_loss` for scalar predictions and targets, or a `loss_function` to score the complete candidate. |

See the [loss reference](docs/src/losses.md) for available loss functions and the [Julia API](docs/src/api.md) for the objective hooks.

## Core GPSR algorithms

| Stage | What the engine does |
| --- | --- |
| Parent selection | Tournament selection samples competitors. Epsilon-lexicase selection filters candidates observation by observation using a loss tolerance, which can be estimated from the median absolute deviation. |
| Mutation and crossover | Tree edits and subtree exchange produce new expressions. The engine can use cheap probes to compare candidate children before scoring selected children on the search data. |
| Constant refinement | Numerical optimization fits expression constants. Bounded child refinement can simplify or refit a new expression before acceptance. An optional final pass can propose reusable subtrees after evolution. |
| Population survival | Age-fitness Pareto survival considers both age and fitness when choosing which trees to keep. |
| Parallel dispatch | Use serial, multithreaded, or distributed search. When a timeout is supplied and no cycle count is set, the engine sizes each dispatch from the time budget and the number of populations. |
| Archive finalization | The Hall of Fame keeps the best eligible tree at each complexity. The Pareto frontier selects the candidates that improve loss as complexity increases. |

## Guides

| For | Start here |
| --- | --- |
| Native Julia search and API signatures | [Examples](docs/src/examples.md) · [Julia API](docs/src/api.md) |
| Custom operators and expression structures | [Customization](docs/src/customization.md) · [Types](docs/src/types.md) |
| Search integrations and cluster execution | [Plugins](docs/src/plugins.md) · [Slurm](docs/src/slurm.md) |

## Architecture

`FormaGPCore` exports the native Julia search API, expression evaluation, and the Hall of Fame interface. The companion [FormaGP](https://github.com/TAO-MINGYU/FormaGP) project calls this engine from Python.

FormaGPCore is derived from [SymbolicRegression.jl](https://github.com/astroautomata/SymbolicRegression.jl), version 2.0.0-beta.8 at commit `35d45fd625dc8df0067df60c72b615d83518ed44`. See [NOTICE](NOTICE), [VENDORING.md](VENDORING.md), and [FORK_CHANGES.md](FORK_CHANGES.md) for attribution and independent changes.

<details>
<summary>Develop or test the Julia package</summary>

Run these commands from the repository checkout.

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia --project=docs -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

</details>

## Citation and license

See [CITATION.md](CITATION.md) for how to cite the software. FormaGPCore is released under the [Apache License 2.0](LICENSE), with upstream copyright and attribution retained.
