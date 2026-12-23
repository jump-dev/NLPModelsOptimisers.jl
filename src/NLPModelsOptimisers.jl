# Copyright (c) 2026: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

module NLPModelsOptimisers

import LinearAlgebra
import MathOptInterface as MOI
import NLPModels
import NLPModelsJuMP
import Optimisers
import SolverCore

"""
    optimisers(nlp; rule = Optimisers.Adam(0.05), max_iter = 10_000,
               tol = 1e-6, verbose = 0)

Minimize an unconstrained NLPModels objective with an Optimisers.jl update
rule, starting from the model's initial point. Stop when the gradient norm
is at most `tol` or after `max_iter` updates.
"""
function optimisers(nlp::NLPModels.AbstractNLPModel; kwargs...)
    return _solve(nlp, nothing; kwargs...)
end

function _solve(
    nlp,
    batch_gradient!;
    rule::Optimisers.AbstractRule = Optimisers.Adam(0.05),
    max_iter::Int = 10_000,
    tol::Real = 1e-6,
    verbose::Int = 0,
)
    if !NLPModels.unconstrained(nlp) || !NLPModels.get_minimize(nlp)
        error("Optimisers requires an unconstrained minimization problem.")
    end
    start = time()
    x = copy(NLPModels.get_x0(nlp))
    g = similar(x)
    state = Optimisers.setup(rule, x)
    iter = 0
    status = :max_iter
    while true
        full = isnothing(batch_gradient!) || iter >= max_iter
        if full
            NLPModels.grad!(nlp, x, g)
        else
            batch_gradient!(x, g)
        end
        stationary = LinearAlgebra.norm(g) <= tol
        if stationary && !full
            # Keep the sampled gradient for the update if the check fails.
            stationary = LinearAlgebra.norm(NLPModels.grad(nlp, x)) <= tol
        end
        if stationary
            status = :first_order
            break
        elseif iter >= max_iter
            break
        end
        state, x = Optimisers.update!(state, x, g)
        iter += 1
    end
    stats = SolverCore.GenericExecutionStats(nlp)
    SolverCore.set_iter!(stats, iter)
    SolverCore.set_status!(stats, status)
    SolverCore.set_solution!(stats, x)
    SolverCore.set_objective!(stats, NLPModels.obj(nlp, x))
    SolverCore.set_time!(stats, time() - start)
    if verbose > 0
        @info "Optimisers" iter objective = stats.objective status
    end
    return stats
end

"""
    SumFormat()

An unconstrained minimization with a nonlinear `sum` objective.
"""
struct SumFormat <: NLPModelsJuMP.AbstractFormat end

# `terms` is the argument of the `sum` in terms of the variables of `src`.
struct SumModel{N,M,F,B}
    nlp::N
    src::M
    terms::F
    backend::B
end

function NLPModelsJuMP.model_format(::typeof(optimisers))
    return SumFormat()
end

function NLPModelsJuMP.supports_constraint(::SumFormat, model, F, S)
    return false
end

function NLPModelsJuMP.nlp_model(::SumFormat, src, dest, backend)
    types = MOI.get(src, MOI.ListOfConstraintTypesPresent())
    if !isempty(types)
        F, S = first(types)
        msg = "SumFormat does not support constraints or variable bounds."
        throw(MOI.UnsupportedConstraint{F,S}(msg))
    end
    msg = "SumFormat requires the minimization of a nonlinear sum."
    if MOI.get(src, MOI.ObjectiveSense()) != MOI.MIN_SENSE
        throw(MOI.SetAttributeNotAllowed(MOI.ObjectiveSense(), msg))
    end
    F = MOI.get(src, MOI.ObjectiveFunctionType())
    attr = MOI.ObjectiveFunction{F}()
    f = MOI.get(src, attr)
    if F != MOI.ScalarNonlinearFunction || f.head != :sum || length(f.args) != 1
        throw(MOI.SetAttributeNotAllowed(attr, msg))
    end
    nlp, indices = NLPModelsJuMP.nlp_model(src, dest, backend; hessian = false)
    return SumModel(nlp, src, only(f.args), backend.inner), indices
end

# Array expressions such as `ArrayDiff.ArrayNonlinearFunction` share the `head`
# and `args` of `MOI.ScalarNonlinearFunction` and add `size` and `broadcasted`.
_is_matrix(::Any) = false

function _is_matrix(f::MOI.AbstractVectorFunction)
    return hasproperty(f, :broadcasted) && length(f.size) == 2
end

# Data matrix and the buffer holding its sampled columns. The AD backend keeps a
# reference to the buffer so it acts as an array of parameters.
struct BatchData{M<:AbstractMatrix{<:Real}}
    data::M
    buffer::Matrix{Float64}
end

function _load!(batch::BatchData, permutation)
    for j in axes(batch.buffer, 2), i in axes(batch.buffer, 1)
        batch.buffer[i, j] = batch.data[i, permutation[j]]
    end
    return
end

# Restrict `f` to `batch_size` columns. Each output column depends on the
# corresponding columns of the broadcast arguments, or just the right operand
# of a matrix product.
_columns!(batches, f::Real, batch_size) = f

function _columns!(batches, f::AbstractMatrix{<:Real}, batch_size)
    if size(f, 2) == 1
        return f
    end
    buffer = zeros(size(f, 1), batch_size)
    push!(batches, BatchData(f, buffer))
    return buffer
end

function _columns!(batches, f, batch_size)
    if !_is_matrix(f)
        error("Expected a column-wise matrix expression for mini-batching.")
    elseif f.broadcasted
        args = Any[_columns!(batches, a, batch_size) for a in f.args]
    elseif f.head == :*
        A, B = f.args
        args = Any[A, _columns!(batches, B, batch_size)]
    else
        error("Cannot batch the array operation $(f.head).")
    end
    return typeof(f)(f.head, args, (f.size[1], batch_size), f.broadcasted)
end

# Return a function computing the gradient of the sum over a random batch. The
# model is built once, then each call only changes the data in its buffers.
function _batch_gradient(model::SumModel, batch_size)
    if !_is_matrix(model.terms)
        error("Mini-batching requires a matrix of losses.")
    end
    n = model.terms.size[2]
    if !(1 <= batch_size <= n)
        throw(ArgumentError("batch_size must be between 1 and $n."))
    elseif batch_size == n
        return nothing
    end
    batches = BatchData[]
    terms = _columns!(batches, model.terms, batch_size)
    nlp, _ = NLPModelsJuMP.nlp_model(
        model.src;
        model.backend,
        hessian = false,
        objective = MOI.ScalarNonlinearFunction(:sum, Any[terms]),
    )
    permutation = collect(1:n)
    last_x = fill(NaN, NLPModels.get_nvar(nlp))
    return function (x, g)
        # Partially shuffle the indices shared by all the data matrices.
        for i in 1:batch_size
            j = rand(i:n)
            permutation[i], permutation[j] = permutation[j], permutation[i]
        end
        for batch in batches
            _load!(batch, permutation)
        end
        if x == last_x
            # Evaluators may reuse the results of the last point, unaware that
            # the data changed. Move to another point to discard them.
            NLPModels.grad!(nlp, fill!(last_x, NaN), g)
        end
        copyto!(last_x, x)
        return NLPModels.grad!(nlp, x, g)
    end
end

function optimisers(
    model::SumModel;
    batch_size::Union{Nothing,Int} = nothing,
    kwargs...,
)
    if isnothing(batch_size)
        return optimisers(model.nlp; kwargs...)
    end
    grad! = _batch_gradient(model, batch_size)
    return _solve(model.nlp, grad!; kwargs...)
end

end
