# Upstream source baseline

FormaGPCore is an independent derivative of
[SymbolicRegression.jl](https://github.com/astroautomata/SymbolicRegression.jl).

| Field | Value |
| --- | --- |
| Upstream version | `2.0.0-beta.8` |
| Upstream commit | `35d45fd625dc8df0067df60c72b615d83518ed44` |
| Upstream license | Apache License 2.0 |
| FormaGPCore package UUID | `2f3e6290-2e47-47bb-9210-7339612df57d` |

The retained algorithm implementation is the nested
`FormaGPCore.SymbolicRegression` module under `src/SymbolicRegression.jl` and its
included source files. FormaGPCore-specific package identity, namespace routing,
release metadata, and later algorithm changes are recorded in
[FORK_CHANGES.md](FORK_CHANGES.md).

Future upstream updates must be reviewed and merged against the pinned commit.
Do not replace the FormaGPCore source tree wholesale, because doing so would discard
the independent package namespace and FormaGP-specific changes.
