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
function optimisers(
    nlp::NLPModels.AbstractNLPModel;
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
        NLPModels.grad!(nlp, x, g)
        if LinearAlgebra.norm(g) <= tol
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
    if F != MOI.ScalarNonlinearFunction || MOI.get(src, attr).head != :sum
        throw(MOI.SetAttributeNotAllowed(attr, msg))
    end
    return NLPModelsJuMP.nlp_model(src, dest, backend; hessian = false)
end

end
