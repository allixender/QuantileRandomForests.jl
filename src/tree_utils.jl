# ---- data helpers -------------------------------------------------------------
#
# Coerce user input to a `Float64` feature matrix (rows = samples). Accepts an
# `AbstractMatrix` of any real element type or any Tables.jl table. A matrix that is
# already `Matrix{Float64}` is returned unchanged — zero copy on the common path.

_matrix64(X::Matrix{Float64}) = X
_matrix64(X::AbstractMatrix{<:Real}) = convert(Matrix{Float64}, X)

function _coerce_real_matrix(M::AbstractMatrix)
    M isa Matrix{Float64} && return M
    eltype(M) <: Real && return convert(Matrix{Float64}, M)
    any(ismissing, M) && throw(ArgumentError(
        "missing values are not supported; impute or drop missing values first"))
    bad = findfirst(x -> !(x isa Real), M)
    bad === nothing || throw(ArgumentError(
        "all feature columns must be numeric (Real), got $(typeof(M[bad])). " *
        "Encode categorical or non-numeric columns first."))
    return Float64.(M)
end

_matrix64(X::AbstractMatrix) = _coerce_real_matrix(X)

function _matrix64(X)
    Tables.istable(X) || throw(ArgumentError(
        "expected an AbstractMatrix of reals or a Tables.jl table, got $(typeof(X))"))
    isempty(_columnnames(X)) && throw(ArgumentError(
        "input table must have at least 1 column (feature)"))
    return _coerce_real_matrix(Tables.matrix(X))
end

# Column names of a table, in order (mirrors MLJDecisionTreeInterface).
function _columnnames(X)
    sch = Tables.schema(X)
    sch !== nothing && return collect(Symbol, sch.names)
    return collect(Symbol, _columnnames(X, Val(Tables.columnaccess(X))))
end

_columnnames(X, ::Val{true}) = Tables.columnnames(Tables.columns(X))

function _columnnames(X, ::Val{false})
    rows = Tables.rows(X)
    isempty(rows) && return Symbol[]
    return Tables.columnnames(first(rows))
end

# Feature names of the input, or `Symbol[]` when there are none to check (plain
# matrices, non-tables, row tables without rows).
_feature_names(::AbstractMatrix) = Symbol[]
_feature_names(X) = Tables.istable(X) ? _columnnames(X) : Symbol[]

# Throw if a prediction table's columns differ from the training columns. Skipped when
# either side carries no names (fitted on / predicting with a plain matrix).
function _check_feature_names(expected::AbstractVector{Symbol}, got::AbstractVector{Symbol})
    (isempty(expected) || isempty(got) || got == expected) && return nothing
    if length(got) == length(expected) && Set(got) == Set(expected)
        throw(ArgumentError(
            "input table columns are in a different order than during training: " *
            "expected $(expected), got $(got)"))
    end
    throw(ArgumentError(
        "input table columns do not match training features: " *
        "expected $(expected), got $(got)"))
end

# Copy row `s` of `X` into `x_buf`; return `false` if any feature is non-finite.
@inline function _load_row!(x_buf::Vector{Float64}, X::AbstractMatrix, s::Int)
    ok = true
    @inbounds for j in eachindex(x_buf)
        v = Float64(X[s, j])
        x_buf[j] = v
        ok &= isfinite(v)
    end
    return ok
end

# ---- flat tree conversion & traversal -----------------------------------------

function _flatten_node!(
    ::DecisionTree.Leaf,
    featid::Vector{Int32},
    threshold::Vector{Float64},
    left::Vector{Int32},
    right::Vector{Int32},
    n_leaves::Base.RefValue{Int},
)
    n_leaves[] += 1
    push!(featid, Int32(0))
    push!(threshold, 0.0)
    push!(left, Int32(n_leaves[]))
    push!(right, Int32(0))
    return Int32(length(featid))
end

function _flatten_node!(
    node::DecisionTree.Node,
    featid::Vector{Int32},
    threshold::Vector{Float64},
    left::Vector{Int32},
    right::Vector{Int32},
    n_leaves::Base.RefValue{Int},
)
    push!(featid, Int32(node.featid))
    push!(threshold, Float64(node.featval))
    push!(left, Int32(0))
    push!(right, Int32(0))
    my_idx = Int32(length(featid))
    l_idx = _flatten_node!(node.left, featid, threshold, left, right, n_leaves)
    r_idx = _flatten_node!(node.right, featid, threshold, left, right, n_leaves)
    @inbounds begin
        left[my_idx] = l_idx
        right[my_idx] = r_idx
    end
    return my_idx
end

"""
    _flatten_tree(root_node) -> (FlatTree, Int)

Convert a `DecisionTree` node hierarchy into a contiguous [`FlatTree`](@ref) and
return `(flat_tree, n_leaves)`.
"""
function _flatten_tree(root_node)
    featid = Int32[]
    threshold = Float64[]
    left = Int32[]
    right = Int32[]
    n_leaves = Ref(0)
    _flatten_node!(root_node, featid, threshold, left, right, n_leaves)
    return FlatTree(featid, threshold, left, right), n_leaves[]
end

# Walk a query `x` from the root (index 1) of a `FlatTree` to its 1-based leaf ID.
@inline function _find_leaf_id(ft::FlatTree, x::AbstractVector)
    idx = 1
    @inbounds while true
        f = ft.featid[idx]
        f == 0 && return Int(ft.left[idx])
        idx = ifelse(x[f] < ft.threshold[idx], Int(ft.left[idx]), Int(ft.right[idx]))
    end
end

"""
    build_tree_and_map(X, y, sample_idx, max_depth, min_samples_leaf,
                       min_samples_split, n_subfeatures, rng)
        -> (tree, flat_tree, leaf_map, leaf_means)

Build one regression tree on the in-bag draw `sample_idx`, flatten it for fast
serialization-safe routing, and route those same in-bag draws (with multiplicity)
through the tree to record, per leaf, the list of *original* training indices
that land there along with each leaf's mean target value.

- `tree`: the `DecisionTree.Root` object.
- `flat_tree`: the [`FlatTree`](@ref) routing representation.
- `leaf_map`: `Vector{Vector{Int}}`, `leaf_map[leaf_id]` = original in-bag indices.
- `leaf_means`: `Vector{Float64}`, `leaf_means[leaf_id]` = mean of `y[leaf_map[leaf_id]]`.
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

    flat_tree, n_leaves = _flatten_tree(tree.node)
    leaf_map = [Int[] for _ in 1:n_leaves]
    for i in sample_idx                                    # in-bag, with multiplicity
        lid = _find_leaf_id(flat_tree, view(X, i, :))
        push!(leaf_map[lid], i)
    end

    leaf_means = Vector{Float64}(undef, n_leaves)
    @inbounds for lid in 1:n_leaves
        L = leaf_map[lid]
        if isempty(L)
            leaf_means[lid] = NaN
        else
            s = 0.0
            for i in L
                s += y[i]
            end
            leaf_means[lid] = s / length(L)
        end
    end

    return tree, flat_tree, leaf_map, leaf_means
end

# ---- feature importances ------------------------------------------------------

"""
    _impurity_importances(trees, n_features) -> Vector{Float64}

Forest-level impurity importances, replicating `DecisionTree._build_forest`: normalize
each tree's `featim` to sum 1, add them up, divide by the tree count. We hold a plain
`Vector` of `Root`s rather than a `DecisionTree.Ensemble`, so the aggregation is done
here rather than read off `Ensemble.featim`.

Differs from DecisionTree in one degenerate case: a tree with no splits has
`sum(featim) == 0`, and normalizing it yields `NaN`s that would poison the whole
vector. Such trees are skipped. The divisor stays the full tree count, matching
DecisionTree's convention.
"""
function _impurity_importances(trees, n_features::Int)
    fi = zeros(Float64, n_features)
    isempty(trees) && return fi
    for tree in trees
        ti = DecisionTree.impurity_importance(tree; normalize=true)
        (isempty(ti) || !all(isfinite, ti)) && continue
        fi .+= ti
    end
    return fi ./ length(trees)
end
