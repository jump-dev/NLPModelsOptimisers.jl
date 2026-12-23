# Copyright (c) 2026: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

module TestMiniBatch

using JuMP
using Test
import ArrayDiff
import DifferentiationInterface as DI
import ForwardDiff
import NLPModelsJuMP
import NLPModelsOptimisers
import Optimisers
import Random

function _model(batch_size; backend = ArrayDiff.Mode())
    model = Model(NLPModelsJuMP.Optimizer)
    set_attribute(model, "solver", NLPModelsOptimisers.optimisers)
    set_attribute(model, MOI.AutomaticDifferentiationBackend(), backend)
    set_attribute(model, "batch_size", batch_size)
    set_silent(model)
    return model
end

const BACKENDS =
    [ArrayDiff.Mode(), ArrayDiff.DifferentiationBackend(DI.AutoForwardDiff())]

@testset "One update on two of three columns" for backend in BACKENDS
    model = _model(2; backend)
    set_attribute(model, "rule", Optimisers.Descent(0.1))
    set_attribute(model, "max_iter", 1)
    X = [1.0 0.5 0.2; 0.3 0.8 -0.5]
    Y = [0.5 0.2 0.4; 0.1 0.7 -0.3]
    A = [0.3 -0.2; 0.1 0.4]
    B = [-0.1 0.5; 0.2 -0.3]
    @variable(
        model,
        W1[i=1:2, j=1:2],
        start = A[i, j],
        container = ArrayDiff.ArrayOfVariables
    )
    @variable(
        model,
        W2[i=1:2, j=1:2],
        start = B[i, j],
        container = ArrayDiff.ArrayOfVariables
    )
    prediction = W2 * tanh.(W1 * X)
    @objective(model, Min, sum((prediction .- Y) .^ 2))
    optimize!(model)
    @test termination_status(model) == MOI.ITERATION_LIMIT
    U, V = value.(W1), value.(W2)
    @test any(([1, 2], [1, 3], [2, 3])) do cols
        H = tanh.(A * X[:, cols])
        D = 2 * (B * H - Y[:, cols])
        g1 = (B' * D .* (1 .- H .^ 2)) * X[:, cols]'
        g2 = D * H'
        return U ≈ A - 0.1 * g1 && V ≈ B - 0.1 * g2
    end
    @test objective_value(model) ≈ sum((V * tanh.(U * X) .- Y) .^ 2)
end

@testset "A zero batch gradient need not be stationary" begin
    model = _model(1)
    set_attribute(model, "rule", Optimisers.Descent(0.5))
    set_attribute(model, "max_iter", 40)
    @variable(model, W[1:1, 1:3], container = ArrayDiff.ArrayOfVariables)
    X = [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
    prediction = W * X
    Y = [1.0 2.0 3.0]
    @objective(model, Min, sum((prediction .- Y) .^ 2))
    # Each step fits one column exactly. Drawing it again leaves W unchanged.
    Random.seed!(6)
    optimize!(model)
    @test is_solved_and_feasible(model)
    @test value.(W) ≈ Y
    @test 3 <= get_attribute(model, NLPModelsJuMP.RawStatus(:iter)) < 40
    set_attribute(model, "batch_size", 3)
    set_attribute(model, "max_iter", 1)
    optimize!(model)
    @test is_solved_and_feasible(model)
    @test value.(W) ≈ Y
    for b in (0, 4)
        set_attribute(model, "batch_size", b)
        @test_throws ArgumentError optimize!(model)
    end
end

_allocated(f, x, g) = @allocated f(x, g)

@testset "Allocation-free batch gradient" begin
    model = Model()
    @variable(model, W1[1:3, 1:2], container = ArrayDiff.ArrayOfVariables)
    @variable(model, W2[1:2, 1:3], container = ArrayDiff.ArrayOfVariables)
    X, Y = rand(2, 10), rand(2, 10)
    prediction = W2 * tanh.(W1 * X)
    @objective(model, Min, sum((prediction .- Y) .^ 2))
    sum_model, _ = NLPModelsJuMP.nlp_model(
        NLPModelsOptimisers.SumFormat(),
        model;
        backend = ArrayDiff.Mode(),
    )
    grad! = NLPModelsOptimisers._batch_gradient(sum_model, 4)
    x, g = rand(12), zeros(12)
    grad!(x, g)
    # The second call is at the same point and the third one at a new point.
    grad!(x, g)
    @test _allocated(grad!, x, g) == 0
    x .+= 1
    @test _allocated(grad!, x, g) == 0
end

@testset "Unsupported batches" begin
    model = _model(1)
    @variable(model, W[1:2, 1:2], container = ArrayDiff.ArrayOfVariables)
    @objective(model, Min, sum(W .^ 2))
    @test_throws "column-wise" optimize!(model)
    transposed = transpose(W)
    @objective(model, Min, sum(transposed .^ 2))
    @test_throws "Cannot batch" optimize!(model)
    @variable(model, x[1:2], container = ArrayDiff.ArrayOfVariables)
    @objective(model, Min, sum(x .^ 2))
    @test_throws "matrix of losses" optimize!(model)
end

end
