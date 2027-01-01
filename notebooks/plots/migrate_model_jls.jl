import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using CUDA
using QGML
using PlutoSerialization

let old_id = Base.PkgId(Base.UUID("b07192c8-6623-4550-9f76-7af2dcc596be"), "GQML")
    Base.loaded_modules[old_id] = QGML
end

const DATA_ROOT = normpath(joinpath(@__DIR__, "..", "..", "data", "tfim-dist"))

for (root, _, files) in walkdir(DATA_ROOT)
    if "model.jls" in files
        path = joinpath(root, "model.jls")
        tmp = path * ".tmp"
        println("Re-serializing $path")
        model = open(deserialize, path)
        open(io -> serialize(io, model), tmp, "w")
        mv(tmp, path; force=true)
    end
end

println("Done.")
