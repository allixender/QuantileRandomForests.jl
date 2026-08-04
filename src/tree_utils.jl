# ---- data helpers -------------------------------------------------------------
#
# Coerce user input to a `Float64` feature matrix (rows = samples). Accepts an
# `AbstractMatrix` of any real element type or any Tables.jl table. A matrix that is
# already `Matrix{Float64}` is returned unchanged — `convert` is a no-op there, so the
# common path allocates nothing.

_matrix64(X::Matrix{Float64}) = X
_matrix64(X::AbstractMatrix{<:Real}) = convert(Matrix{Float64}, X)

function _matrix64(X)
    Tables.istable(X) || throw(ArgumentError(
        "expected an AbstractMatrix of reals or a Tables.jl table, got $(typeof(X))"))
    return convert(Matrix{Float64}, Tables.matrix(X))
end

# Column names of a table, in order (mirrors MLJDecisionTreeInterface).
_columnnames(X) = collect(_columnnames(X, Val(Tables.columnaccess(X))))
_columnnames(X, ::Val{true})  = Tables.columnnames(Tables.columns(X))
_columnnames(X, ::Val{false}) = Tables.columnnames(first(Tables.rows(X)))

# ---- tree traversal -----------------------------------------------------------

# Walk a query `x` from a tree *node* to the Leaf it reaches.
# NB: `build_tree` returns a `Root`; always pass `tree.node` here, not `tree`.
_find_leaf(node::DecisionTree.Leaf, ::AbstractVector) = node

function _find_leaf(node::DecisionTree.Node, x::AbstractVector)
    @inbounds if x[node.featid] < node.featval
        return _find_leaf(node.left, x)
    else
        return _find_leaf(node.right, x)
    end
end

# Post-build DFS assigning monotonically increasing integer ids to each Leaf.
# `id_map` maps `objectid(leaf) => integer_leaf_id`; `counter` is a `Ref{Int}`.
function assign_leaf_ids!(node::DecisionTree.Leaf, id_map, counter)
    oid = objectid(node)
    if !haskey(id_map, oid)
        counter[] += 1
        id_map[oid] = counter[]
    end
    return id_map
end

function assign_leaf_ids!(node::DecisionTree.Node, id_map, counter)
    assign_leaf_ids!(node.left, id_map, counter)
    assign_leaf_ids!(node.right, id_map, counter)
    return id_map
end

"""
    build_tree_and_map(X, y, sample_idx, max_depth, min_samples_leaf,
                       min_samples_split, n_subfeatures, rng)
        -> (tree, id_map, leaf_map)

Build one regression tree on the in-bag draw `sample_idx`, then route those same
in-bag draws (with multiplicity) through the tree to record, per leaf, the list of
*original* training indices that land there.

- `tree`: the `Root` object from DecisionTree.jl.
- `id_map`: `objectid(leaf) => integer_leaf_id`.
- `leaf_map`: `Vector{Vector{Int}}`, `leaf_map[leaf_id]` = original in-bag indices.
"""
function build_tree_and_map(
    X::AbstractMatrix{<:Real},
    y::AbstractVector{<:AbstractFloat},
    sample_idx::AbstractVector{Int},
    max_depth::Int,
    min_samples_leaf::Int,
    min_samples_split::Int,
    n_subfeatures::Int,
    rng::AbstractRNG,
)
    tree = DecisionTree.build_tree(
        y[sample_idx], X[sample_idx, :],
        n_subfeatures, max_depth, min_samples_leaf, min_samples_split, 0.0;
        rng = rng,
    )

    id_map = Dict{UInt64,Int}()
    counter = Ref(0)
    assign_leaf_ids!(tree.node, id_map, counter)

    leaf_map = [Int[] for _ in 1:counter[]]
    for i in sample_idx                                    # in-bag, with multiplicity
        leaf = _find_leaf(tree.node, view(X, i, :))
        push!(leaf_map[id_map[objectid(leaf)]], i)
    end

    return tree, id_map, leaf_map
end
