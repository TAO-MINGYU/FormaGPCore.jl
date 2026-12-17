# FormaGPCore changelog

## 0.3.1

- Report the FormaGPCore package name, UUID, repository and model paths in
  MLJ. Load the regressors directly from FormaGPCore in the examples.
- Link the Julia guides to the versioned source examples and document
  installation from General. Search behavior is unchanged.

## 0.3.0

- Initialize ordinary squared-error searches from combinations of raw inputs
  and permitted operators. Jointly fit coefficients, including weak residual
  terms, and use sample weights or variable costs when supplied.
- Fit rational expressions with a free denominator scale, invert eligible
  output transformations and estimate periodic phases, amplitudes and trends.
- Refit sparse polynomial supports, factor separable expressions and refine
  the arguments and coefficients of nonlinear terms together. Fit products
  and quotients of two nonlinear terms and allow an independent input to
  modulate a periodic signal.
- Preserve subtraction and square when evolving compatible parent subtrees.
  No new options are required.
- Keep parameter-free combinations as candidates on unweighted data. For
  noisy fits, use the number of observations when penalizing additional
  tree structure during default model selection.

## 0.2.0

- Screen interacting inputs and evolve subtrees using their predictions
  on a sample of training observations. Preserve alternative structures
  across populations and refit coefficients when exchanging branches.
- Account for feature scales, weak terms, small samples and noisy rows
  during search and frontier selection for eligible squared-error fits.
- Reuse projection workspaces, simplify products, and search for integer
  and fractional powers within the configured exponent policy.
- Recombine interacting components of large expressions after removing
  estimated lower-order effects. Allow a nested nonlinear link to inherit
  subtrees and refit them with the surrounding expression.
- Adapt implicit dispatch length to the expression size and time budget.
  An explicit cycle count still takes precedence. Apply one timeout to
  initialization and evolution. Serial searches check the deadline when
  each initial frontier becomes available. Work in progress can finish
  after the requested time.

## 0.1.0

Introduce the `FormaGPCore` Julia package and UUID, with the search engine available at `FormaGPCore.SymbolicRegression`.

## Predecessor release history

## 0.3.1 — 2026-12-04

- Add training-data initialization for nested links, sparse quotients,
  multivariate phases, and compositional expressions.
- Shorten default population dispatches under finite search time limits.
- Integrate these search changes with the 0.2.5 dimensional initializers and
  opt-in exact child-refinement reuse.

## 0.1.4 — 2026-11-26

In bounded subtree crossover, select the best legal offspring separately for
each lineage and allow reciprocal swaps at two context-aligned sites.

## 0.1.3 — 2026-11-25

Variable mutation can compare two legal replacements on up to 16 training rows before passing the selected expression to the usual evaluation and constant optimization.

## 0.1.2 — 2026-11-21

Release the broodcopy1 search snapshot, paired with MySR 0.1.2.

- Add bounded brood subtree crossover as the default crossover for supported
  standard L2 searches. Each crossover evaluates a bounded set of legal child
  pairs on a sampled probe and preserves the existing fallback path for
  unsupported configurations.
- Add the retained bounded initialization proposals used by the released
  broodcopy1 benchmark snapshot.
- Preserve the source-matched tests for crossover, initialization, and existing
  Core contracts.

The release selection is based on the preserved 24-task recovery-first
comparison. The benchmark-scoped result was 16 wins, 7 ties, and 1 loss against
PySR. This evidence does not establish universal performance superiority.

# Changelog

## 0.1.1 — 2026-10-27

Record the retained G116 cumulative enhancements with MySR 0.1.1.

- Linear/residual constant optimization and stable affine/rational finalization.
- Weighted and dimensional feature priors and physical optimizer-work accounting.
- Search statistics, independent initialized population snapshots, and serial
  loss stopping between initial population searches.

Production code and tests retain the qualified G116 implementation. Its completed
package suite recorded 54,939 passed assertions across 196 testsets; version
metadata does not represent a new full-suite run or a general performance claim.

## 0.1.0 — 2026-10-16

First official paired release with MySR 0.1.0, starting from the completed local
codebase. Previous development labels are retired; the full Git history remains.

- Evolutionary expression search, HOF/Pareto state, constant optimization,
  expression/template support and dimensional contracts.
- Configurable selection/survival, profiles, migration, mutation/crossover,
  semantic refinement and optional AFE/RNN-GPSR integration.
- Optional parent/offspring surrogate scoring with true-score verification.
- Synchronized MySR bridge and Agent handbook/skill.

This version reset changes product identity and release metadata. It does not
establish a new algorithmic speed or quality claim. Earlier development notes
remain in [the historical changelog](docs/history/pre-0.1-development-changelog.md).
