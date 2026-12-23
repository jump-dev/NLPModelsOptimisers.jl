# NLPModelsOptimisers.jl

[![Build Status](https://github.com/jump-dev/NLPModelsOptimisers.jl/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jump-dev/NLPModelsOptimisers.jl/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/jump-dev/NLPModelsOptimisers.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/jump-dev/NLPModelsOptimisers.jl)

NLPModelsOptimisers.jl applies [Optimisers.jl](https://github.com/FluxML/Optimisers.jl)
update rules such as Adam and gradient descent to unconstrained
[NLPModels.jl](https://github.com/JuliaSmoothOptimizers/NLPModels.jl) problems.
It uses [NLPModelsJuMP.jl](https://github.com/JuliaSmoothOptimizers/NLPModelsJuMP.jl)
to solve models written in [JuMP](https://jump.dev).

## Affiliation

The JuMP community maintains NLPModelsOptimisers.jl. The FluxML community
develops Optimisers.jl.

## Getting help

Ask questions on the [JuMP community forum](https://jump.dev/forum).
To report a bug, [open a GitHub issue](https://github.com/jump-dev/NLPModelsOptimisers.jl/issues/new)
with a reproducible example.

## License

NLPModelsOptimisers.jl is licensed under the [MIT License](LICENSE.md).
Optimisers.jl is also [MIT licensed](https://github.com/FluxML/Optimisers.jl/blob/master/LICENSE).

## Installation

The JuMP interface requires the model format API in NLPModelsJuMP 0.16.
To try the example from a checkout of this repository, run the following in
the Julia REPL from the repository root in a fresh environment.

```julia
import Pkg
Pkg.add(name = "NLPModelsJuMP", rev = "main")
Pkg.add(url = "https://github.com/jump-dev/ArrayDiff.jl")
Pkg.add(["JuMP", "Optimisers"])
Pkg.develop(path = ".")
```

## Use with JuMP

Fit a linear model to three observations, one per column of `X`.
[ArrayDiff.jl](https://github.com/jump-dev/ArrayDiff.jl) keeps the matrix
product and the sum in the objective and computes its gradient.

```julia
using JuMP
import ArrayDiff
import NLPModelsJuMP
import NLPModelsOptimisers
import Optimisers

model = Model(NLPModelsJuMP.Optimizer)
set_attribute(model, "solver", NLPModelsOptimisers.optimisers)
set_attribute(model, MOI.AutomaticDifferentiationBackend(), ArrayDiff.Mode())
set_attribute(model, "rule", Optimisers.Descent(0.1))

X = [1.0 0.0 1.0; 0.0 1.0 1.0]
Y = [2.0 -1.0 1.0]
@variable(model, W[1:1, 1:2], container = ArrayDiff.ArrayOfVariables)
prediction = W * X
@objective(model, Min, sum((prediction .- Y) .^ 2))
optimize!(model)
termination_status(model)  # LOCALLY_SOLVED
value.(W)                  # approximately [2.0 -1.0]
```

### Options

| Attribute | Default | Description |
| --- | --- | --- |
| `"rule"` | `Optimisers.Adam(0.05)` | Optimisers.jl update rule |
| `"max_iter"` | `10_000` | Maximum number of updates |
| `"tol"` | `1e-6` | Stopping tolerance on the Euclidean norm of the gradient |
| `"batch_size"` | `nothing` | Number of sample columns per update, or all columns by default |

Use `set_start_value` to initialize individual variables. The default is zero.
Use `set_silent(model)` to suppress the solution summary.

### Mini-batches

For the example above, insert `set_attribute(model, "batch_size", 2)`
before `optimize!(model)` to sample two of the three columns at each update.
The gradient is taken on the **sum** over those columns, without rescaling.
Each draw samples without replacement. The stopping test checks the full
gradient before declaring convergence, and `objective_value(model)` always
reports the full sum.

Mini-batching supports a matrix of losses built with broadcasts and matrix
products, with an AD backend for array expressions such as `ArrayDiff.Mode()`
or `ArrayDiff.DifferentiationBackend`. For example, given matrix variables `W1` and `W2`, the following objective keeps the samples
in columns.

```julia
prediction = W2 * tanh.(W1 * X)
@objective(model, Min, sum((prediction .- Y) .^ 2))
```

The batch model is built once. Each update copies matching columns of `X` and
`Y` into its data buffers and keeps both weight matrices intact. With
`ArrayDiff.Mode()`, computing the batch gradient does not allocate. Operations that mix sample columns, such as a
transpose of the prediction, are unsupported.

## MathOptInterface API

`NLPModelsJuMP.Optimizer` uses `NLPModelsOptimisers.SumFormat` with this solver.

 * The objective must minimize an `MOI.ScalarNonlinearFunction` with head
   `:sum`. The summands can be any differentiable losses supported by the
   backend. Ordinary JuMP sums often simplify to quadratic functions or
   expressions with head `:+`, which this format rejects.
 * Variables must be free and continuous (`MOI.Reals`).
 * Constraints and variable bounds are unsupported.

## Use with NLPModels

For an unconstrained minimization problem `nlp` with an objective and
gradient, call `NLPModelsOptimisers.optimisers(nlp; rule = Optimisers.Adam())`.
The result is a `SolverCore.GenericExecutionStats`. The sum requirement
applies only to the JuMP interface.
