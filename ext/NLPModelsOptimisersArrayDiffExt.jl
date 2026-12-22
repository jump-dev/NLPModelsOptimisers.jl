# Copyright (c) 2026: Benoît Legat and contributors
#
# Use of this source code is governed by an MIT-style license that can be found
# in the LICENSE.md file or at https://opensource.org/licenses/MIT.

module NLPModelsOptimisersArrayDiffExt

import ArrayDiff
import MathOptInterface as MOI
import NLPModelsOptimisers

# Each output column depends on the corresponding columns of the broadcast
# arguments, or just the right operand of a matrix product.
function _columns(f, cols)
    if f isa Real
        return f
    elseif f isa AbstractMatrix{<:Real}
        return size(f, 2) == 1 ? f : view(f, :, cols)
    elseif f isa ArrayDiff.ArrayNonlinearFunction{2}
        if f.broadcasted
            args = Any[_columns(a, cols) for a in f.args]
        elseif f.head == :*
            A, B = f.args
            args = Any[A, _columns(B, cols)]
        else
            error("Cannot batch the array operation $(f.head).")
        end
        return ArrayDiff.ArrayNonlinearFunction{2}(
            f.head,
            args,
            (f.size[1], length(cols)),
            f.broadcasted,
        )
    end
    return error("Expected a column-wise matrix expression for mini-batching.")
end

function NLPModelsOptimisers._batch_gradient(
    mode::ArrayDiff.Mode{Vector{Float64}},
    terms::ArrayDiff.ArrayNonlinearFunction{2},
    nvar,
    batch_size,
)
    n = terms.size[2]
    if !(1 <= batch_size <= n)
        throw(ArgumentError("batch_size must be between 1 and $n."))
    elseif batch_size == n
        return nothing
    end
    permutation = collect(1:n)
    losses = _columns(terms, view(permutation, 1:batch_size))
    model = ArrayDiff.model(mode)
    ArrayDiff.set_residual!(model, losses)
    evaluator = ArrayDiff.Evaluator(model, mode, MOI.VariableIndex.(1:nvar))
    MOI.initialize(evaluator, [:JacVec])
    # J' * 1 is the gradient of the sum of the selected losses.
    seed = ones(MOI.output_dimension(losses))
    return function (x, g)
        # Partially shuffle the indices shared by all the column views.
        for i in 1:batch_size
            j = rand(i:n)
            permutation[i], permutation[j] = permutation[j], permutation[i]
        end
        return ArrayDiff.eval_residual_jtprod!(evaluator, g, x, seed)
    end
end

end
