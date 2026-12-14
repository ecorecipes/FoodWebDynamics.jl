using Documenter
using EcologicalInterfaces
using FoodWebDynamics

# Source and edit links need a git remote; outside a git checkout, build without them.
ingit = success(pipeline(`git -C $(@__DIR__) rev-parse`; stdout = devnull, stderr = devnull))
ei_dir = pkgdir(EcologicalInterfaces)
remote_kw = if ingit
    remotes = Dict{String, Any}()
    if ei_dir !== nothing
        remotes[ei_dir] = (Remotes.GitHub("ecorecipes", "EcologicalInterfaces.jl"), "main")
    end
    (; remotes = remotes)
else
    (; remotes = nothing)
end

makedocs(;
    remote_kw...,
    modules = [FoodWebDynamics],
    authors = "Simon Frost",
    sitename = "FoodWebDynamics.jl",
    checkdocs = :exports,
    warnonly = false,
    format = Documenter.HTML(;
        edit_link = ingit ? "main" : nothing,
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://ecorecipes.github.io/FoodWebDynamics.jl",
        size_threshold_warn = 250 * 1024,
        size_threshold = 500 * 1024
    ),
    pages = [
        "Home" => "index.md",
        "Tutorials" => [
            "Niche Webs, Assembly & Management" => "tutorials/00_niche_webs_assembly_and_management.md",
            "Pollution & Adaptive Foraging" => "tutorials/01_pollution.md",
        ],
        "API Reference" => "api.md",
    ]
)

if !("--no-deploy" in ARGS) && get(ENV, "CI", "false") == "true"
    deploydocs(; repo = "github.com/ecorecipes/FoodWebDynamics.jl.git", push_preview = true)
end
