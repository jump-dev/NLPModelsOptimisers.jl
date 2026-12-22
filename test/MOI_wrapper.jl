# Copyright (c) 2026: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

module TestMOI

using JuMP
using Test
import ArrayDiff
import MathOptInterface as MOI
import NLPModelsJuMP
import NLPModelsOptimisers
import Optimisers

function _model()
    model = Model(NLPModelsJuMP.Optimizer)
    set_attribute(model, "solver", NLPModelsOptimisers.optimisers)
    set_attribute(
        model,
        MOI.AutomaticDifferentiationBackend(),
        ArrayDiff.Mode(),
    )
    return model
end

@testset "MathOptInterface" begin
    model = MOI.instantiate(NLPModelsJuMP.Optimizer; with_cache_type = Float64)
    MOI.set(
        model,
        MOI.RawOptimizerAttribute("solver"),
        NLPModelsOptimisers.optimisers,
    )
    # The standard solve tests have no array sum objectives. Exercise solves
    # with ArrayDiff below. NLPModelsJuMP does not report a solver version.
    config = MOI.Test.Config(; exclude = Any[MOI.optimize!, MOI.SolverVersion])
    MOI.Test.runtests(
        model,
        config;
        include = [
            "test_attribute_",
            "test_model_",
            "test_objective_",
            "test_variable_",
        ],
    )
end

@testset "Neural network" begin
    model = _model()
    set_silent(model)
    X = [1.0 0.5; 0.3 0.8]
    target = [0.5 0.2; 0.1 0.7]
    @variable(model, W1[1:2, 1:2], container = ArrayDiff.ArrayOfVariables)
    @variable(model, W2[1:2, 1:2], container = ArrayDiff.ArrayOfVariables)
    set_start_value.(collect(W1), [0.3 -0.2; 0.1 0.4])
    set_start_value.(collect(W2), [-0.1 0.5; 0.2 -0.3])
    Y = W2 * tanh.(W1 * X)
    @objective(model, Min, sum((Y .- target) .^ 2))
    optimize!(model)
    @test is_solved_and_feasible(model)
    @test solve_time(model) >= 0
    @test raw_status(model) == "first-order stationary"
    @test objective_value(model) < 1e-8
    @test value.(W2) * tanh.(value.(W1) * X) ≈ target atol = 1e-4
end

@testset "Non-quadratic summands" begin
    model = _model()
    @variable(model, x[1:2], start = 1, container = ArrayDiff.ArrayOfVariables)
    @objective(model, Min, sum(x .^ 4))
    set_attribute(model, "rule", Optimisers.Descent(0.125))
    set_attribute(model, "max_iter", 1)
    optimize!(model)
    @test termination_status(model) == MOI.ITERATION_LIMIT
    @test value.(x) ≈ [0.5, 0.5]
    @test objective_value(model) ≈ 0.125
    set_attribute(model, "tol", 1.0)
    optimize!(model)
    @test termination_status(model) == MOI.LOCALLY_SOLVED
end

@testset "Unsupported problems" begin
    model = _model()
    @variable(model, x[1:2], container = ArrayDiff.ArrayOfVariables)
    for f in (x[1]^2, sin(x[1]) + cos(x[2]))
        @objective(model, Min, f)
        @test_throws "nonlinear sum" optimize!(model)
    end
    @objective(model, Max, sum(x .^ 2))
    @test_throws "nonlinear sum" optimize!(model)
    @test !MOI.supports_constraint(
        backend(model),
        MOI.VariableIndex,
        MOI.GreaterThan{Float64},
    )
    other = Model()
    @variable(other, y >= 0)
    @test_throws "constraints" NLPModelsJuMP.nlp_model(
        NLPModelsOptimisers.SumFormat(),
        other,
    )
    @test_throws "unconstrained" NLPModelsOptimisers.optimisers(
        NLPModelsJuMP.MathOptNLPModel(other),
    )
end

end
