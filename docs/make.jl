using Documenter
using QGML

DocMeta.setdocmeta!(QGML, :DocTestSetup, :(using QGML); recursive=true)

makedocs(;
    modules=[QGML],
    authors="Rishi Vora <vorarishi22@gmail.com> and contributors",
    sitename="QGML.jl",
    format=Documenter.HTML(;
        prettyurls=get(ENV, "CI", "false") == "true",
        repolink=nothing,
        inventory_version="0.1.0",
        edit_link="main",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
        "User Guide" => "guide.md",
        "API Reference" => "api.md",
    ],
    remotes=nothing,
    checkdocs=:exports,
)

if get(ENV, "CI", "false") == "true" && haskey(ENV, "GITHUB_REPOSITORY")
    deploydocs(;
        repo="github.com/$(ENV["GITHUB_REPOSITORY"]).git",
        devbranch="main",
    )
end
