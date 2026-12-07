using Documenter
using Literate
using QuantileRandomForests

# `Machine` methods for predict_quantiles/predict_median live in a package
# extension; loading MLJ activates it so the examples and docstrings resolve.
using MLJ

const DOCS      = @__DIR__
const LITERATE  = joinpath(DOCS, "literate")
const GENERATED = joinpath(DOCS, "src", "examples")

# ---- Literate: .jl scripts -> executed markdown ---------------------------------

isdir(GENERATED) && rm(GENERATED; recursive = true)
mkpath(GENERATED)

const EXAMPLES = [
    "getting_started.jl",
    "prediction_intervals.jl",
    "quantile_options.jl",
    "mlj_workflows.jl",
    "shapley_values.jl",
]

for file in EXAMPLES
    Literate.markdown(joinpath(LITERATE, file), GENERATED;
                      documenter = true, credit = false)
end

# ---- DESIGN.md lives in `misc/`; mirror it into the docs ------------------------
#
# Its relative links point at repository files (`../src/fit.jl`, `../README.md`), which
# do not exist under `docs/src/`. Rewrite them to the repo on GitHub / to the docs home
# so Documenter resolves every link.

const REPO_BLOB = "https://github.com/allixender/QuantileRandomForests.jl/blob/main"

design = read(joinpath(DOCS, "..", "misc", "DESIGN.md"), String)
design = replace(design,
                 r"\]\(\.\./(src|ext)/" => SubstitutionString("]($(REPO_BLOB)/\\1/"),
                 "](../README.md)" => "](index.md)",
                 r"\]\((SPEC|PLAN|IMPLEMENTATION_LOG)\.md\)" => SubstitutionString("]($(REPO_BLOB)/misc/\\1.md)"))
write(joinpath(DOCS, "src", "design.md"), design)

# ---- Build ----------------------------------------------------------------------

DocMeta.setdocmeta!(QuantileRandomForests, :DocTestSetup,
                    :(using QuantileRandomForests); recursive = true)

makedocs(
    sitename = "QuantileRandomForests.jl",
    authors  = "Alexander Kmoch",
    modules  = [QuantileRandomForests],
    format   = Documenter.HTML(
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical  = "https://allixender.github.io/QuantileRandomForests.jl",
        edit_link  = "main",
        assets     = String[],
    ),
    # Stated explicitly: the package may sit inside a larger working repository, in
    # which case Documenter cannot infer the remote from `git remote`.
    repo = Remotes.GitHub("allixender", "QuantileRandomForests.jl"),
    pages = [
        "Home" => "index.md",
        "Manual" => [
            "Hyperparameters"      => "manual/hyperparameters.md",
            "Prediction API"       => "manual/prediction_api.md",
            "Quantile estimation"  => "manual/quantile_estimation.md",
            "How it works"         => "manual/how_it_works.md",
            "Performance"          => "manual/performance.md",
        ],
        "Examples" => [
            "Getting started"      => "examples/getting_started.md",
            "Prediction intervals" => "examples/prediction_intervals.md",
            "Quantile options"     => "examples/quantile_options.md",
            "MLJ workflows"        => "examples/mlj_workflows.md",
            "Shapley values (ShapML)" => "examples/shapley_values.md",
        ],
        "API reference" => "api.md",
        "Design notes"  => "design.md",
    ],
    checkdocs = :exports,
    warnonly  = [:missing_docs],
)

deploydocs(
    repo      = "github.com/allixender/QuantileRandomForests.jl.git",
    devbranch = "main",
    push_preview = true,
)
