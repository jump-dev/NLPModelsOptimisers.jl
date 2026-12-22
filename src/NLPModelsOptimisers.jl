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

struct SumModel{N,F,B}
    nlp::N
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
    terms = MOI.Utilities.map_indices(indices, only(f.args))
    return SumModel(nlp, terms, backend.inner), indices
end

function _batch_gradient(backend, terms, nvar, batch_size)
    return error(
        "Mini-batching requires a matrix of losses and ArrayDiff.Mode().",
    )
end

function optimisers(
    model::SumModel;
    batch_size::Union{Nothing,Int} = nothing,
    kwargs...,
)
    if isnothing(batch_size)
        return optimisers(model.nlp; kwargs...)
    end
    nvar = NLPModels.get_nvar(model.nlp)
    grad! = _batch_gradient(model.backend, model.terms, nvar, batch_size)
    return _solve(model.nlp, grad!; kwargs...)
end

end
