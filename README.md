<div align="center">
  <img src="assets/formagpcore-lockup.svg" alt="FormaGPCore.jl" width="472">
  <p><strong>An inspectable symbolic regression engine for Julia.</strong></p>
  <p>
    <a href="#installation">Install</a> ·
    <a href="#quickstart">Quickstart</a> ·
    <a href="#capabilities">Capabilities</a> ·
    <a href="#architecture">Architecture</a> ·
    <a href="https://github.com/TAO-MINGYU/FormaGP">Python frontend</a>
  </p>
</div>

## Overview

FormaGPCore.jl implements the expression search used by [FormaGP](https://github.com/TAO-MINGYU/FormaGP). In Julia, you can work directly with candidate trees, configure the evolutionary search, and inspect equations on the Pareto frontier. The public package is imported as `FormaGPCore`.

<div align="center">
  <img src="assets/formagpcore-search.svg" alt="Schematic of candidate trees, constrained evolution, and the Pareto frontier" width="860">
</div>

## Installation

Install the [0.1.0 GitHub release](https://github.com/TAO-MINGYU/FormaGPCore.jl/releases/tag/0.1.0) with Julia's package manager.

```julia
using Pkg
Pkg.add(url="https://github.com/TAO-MINGYU/FormaGPCore.jl", rev="0.1.0")
using FormaGPCore
```

The FormaGP Python wheel resolves the same Core tag through JuliaPkg.

## Quickstart

The low-level interface accepts column-major data with shape `features x rows`:

```julia
using FormaGPCore

X = randn(Float32, 2, 100)
y = 2 * cos.(X[2, :]) + X[1, :] .^ 2 .- 2

options = Options(
    binary_operators=[+, *, /, -],
    unary_operators=[cos, exp],
    populations=20,
)

hall_of_fame = equation_search(
    X,
    y;
    niterations=40,
    options=options,
    parallelism=:multithreading,
)

dominating = calculate_pareto_frontier(hall_of_fame)

for member in dominating
    complexity = compute_complexity(member, options)
    equation = string_tree(member.tree, options)
    println("complexity=$(complexity)\tloss=$(member.loss)\t$(equation)")
end
```

Each `PopMember` stores an expression tree and its loss. The Pareto frontier provides a compact view of the accuracy-complexity tradeoff, and the expression tree can be evaluated directly:

```julia
tree = dominating[end].tree
prediction, did_succeed = eval_tree_array(tree, X, options)
```

## Inspect the result

Each row of the Pareto frontier pairs an expression tree with its loss and complexity. Use `string_tree` to inspect a candidate and `eval_tree_array` to evaluate it on new data. The evaluator reports whether the values are numerically valid.

## Capabilities

| Area | What FormaGPCore provides |
| --- | --- |
| Expression search | Evolutionary symbolic regression with configurable operators and search budgets. |
| Evaluation | Fast expression evaluation with explicit success flags for invalid numerical results. |
| Complexity control | Complexity scoring and Pareto-frontier maintenance for interpretable model selection. |
| Constant optimization | Backend-owned optimization of numeric constants in candidate expressions. |
| Child refinement | Optional bounded optimization and simplification of newly generated children before acceptance. |
| Parent selection | Tournament or epsilon-lexicase selection with adaptive MAD, absolute, or relative epsilon thresholds. |
| Surrogate-assisted evaluation | Optional local KNN gating of expensive candidate evaluations; disabled by default, trained only from true evaluations, and synchronized between populations through immutable round snapshots. |
| Dimensional analysis | Static dimension inference and hard candidate checks for constrained formula types. |
| Initialization | User guesses and optional RNN-GPSR proposal callbacks before formal search. |
| Core integration | Direct API plus compatibility with the FormaGP Python frontend through JuliaPkg. |

When `rnn_gpsr_seeding=true`, the callback seeding stage uses an independent
lightweight GPSR budget: `rnn_gpsr_populations=1`,
`rnn_gpsr_population_size=8`, `rnn_gpsr_niterations=1`, and
`rnn_gpsr_ncycles_per_iteration=4` by default. These values do not inherit the
formal search population or iteration settings. `rnn_gpsr_cycles` is retained
as a compatibility alias for `rnn_gpsr_ncycles_per_iteration`.

## Population profiles and migration

<div align="center">
  <img src="assets/profile-settings-and-migration.svg" alt="Population profile settings and migration" width="860">
</div>

Local search settings vary by population profile. Both peer migration and Hall of Fame migration are subject to the recipient feature check.

## Dimensional workflows

For dimension-aware search, pass seven-component exponent vectors in the order length, mass, time, current, temperature, luminosity, and amount. The policy is selected by `formula_type`:

- `:empirical` ignores dimensions.
- `:semi_theoretical` requires dimension metadata and permits a single dimensionful outer coefficient after the internal expression is validated.
- `:theoretical` requires dimension metadata and validates the final expression against the target dimension.

```julia
using FormaGPCore

X = reshape(Float64[1, 2, 3, 4], 1, :)
y = 3 .* vec(X) .^ 2

options = Options(
    formula_type=:theoretical,
    binary_operators=[+, *, /, -],
    default_plugins=(),
)

hall_of_fame = equation_search(
    X,
    y;
    options=options,
    niterations=20,
    variable_names=["x1"],
    X_dimensions=[[1, 0, 0, 0, 0, 0, 0]],
    y_dimensions=[2, 0, 0, 0, 0, 0, 0],
    parallelism=:serial,
)
```

These checks are backend contracts. They are also used when FormaGP's Python feature-engineering and RNN-GPSR layers propose candidates for the formal search.

## FormaGP integration

The two repositories have deliberately separate responsibilities:

| Repository | Public role |
| --- | --- |
| [FormaGP](https://github.com/TAO-MINGYU/FormaGP) | Python frontend, data preparation, feature proposals, prediction replay, and exports. |
| **FormaGPCore** | Expression search, evaluation, dimensional legality, constant optimization, and HOF maintenance. |

Use FormaGP when you want a Python and scikit-learn style workflow. Use FormaGPCore directly when you need low-level search control, custom integration, or direct access to expression and search internals.

The Python bridge forwards the canonical `populations` and `population_size`
fields and exposes the optional `child_refinement`, `epsilon`, and
`epsilon_mode` controls without changing their backend defaults. FormaGPCore remains
the authority for validating these search options.

## Architecture

`FormaGPCore` re-exports the retained SymbolicRegression.jl search interface. Julia callers control expression search directly. The [FormaGP frontend](https://github.com/TAO-MINGYU/FormaGP) uses the same search engine for Python data preparation, feature proposals, predictions, and exports.

## Relationship to SymbolicRegression.jl

FormaGPCore is derived from [SymbolicRegression.jl](https://github.com/astroautomata/SymbolicRegression.jl), version 2.0.0-beta.8 at commit `35d45fd625dc8df0067df60c72b615d83518ed44`. Upstream attribution and the independent changes are recorded in [NOTICE](https://github.com/TAO-MINGYU/FormaGPCore.jl/blob/main/NOTICE), [VENDORING.md](https://github.com/TAO-MINGYU/FormaGPCore.jl/blob/main/VENDORING.md), and [FORK_CHANGES.md](https://github.com/TAO-MINGYU/FormaGPCore.jl/blob/main/FORK_CHANGES.md).

FormaGPCore preserves the upstream algorithmic lineage while maintaining its own package identity, release version, dimensional contracts, and FormaGP bridge. It does not represent the upstream project's official release channel.

## Development

From the backend checkout, install the project dependencies and run its tests:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
```

To build the documentation locally on Julia 1.10, run the following commands from the backend checkout:

```bash
julia --project=docs -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

For joint development, follow the local JuliaPkg setup in the [Python frontend](https://github.com/TAO-MINGYU/FormaGP#development).



## Citation

For software citations, see [CITATION.md](CITATION.md). FormaGPCore retains
upstream attribution and documents the independent package changes in
[NOTICE](NOTICE), [VENDORING.md](VENDORING.md), and [FORK_CHANGES.md](FORK_CHANGES.md).

## License

FormaGPCore is released under the [Apache License 2.0](https://github.com/TAO-MINGYU/FormaGPCore.jl/blob/main/LICENSE). Upstream copyright and attribution are retained.
