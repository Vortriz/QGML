export save

"""
    @store path data

Serialize `data` to the file at `path` using `PlutoSerialization.serialize`.
"""
macro store(path, data)
    return :(open(f -> serialize(f, $(esc(data))), $(esc(path)), "w"))
end

"""
    save(save_path::String, ansatz::AbstractAnsatz, config::TrainConfig, params::Matrix{Float64})

Serialize the trained model (`ansatz` and `config`) to `model.jls` and the
parameter matrix `params` to `params.jls` inside `save_path`.
"""
function save(
    save_path::String,
    ansatz::AbstractAnsatz,
    config::TrainConfig,
    params::Matrix{Float64},
)
    @store joinpath(save_path, "model.jls") (ansatz=ansatz, config=config)
    @store joinpath(save_path, "params.jls") params
    return
end

"""
    save(save_path::String, plots::Dict{String, CairoMakie.Figure})

Save each `CairoMakie.Figure` in `plots` as an SVG file named `<key>.svg`
inside `save_path`.
"""
function save(
    save_path::String,
    plots::Dict{String, CairoMakie.Figure},
)
    for (fname, fig) in plots
        CairoMakie.save(joinpath(save_path, "$fname.svg"), fig)
    end
end

# Empty stubs for TensorBoardLogger extension

"""
    log_hyperparams(tbl, ansatz::AbstractAnsatz, config::TrainConfig, initial_params::AbstractParams)

Log model, training configuration, and initialization hyperparameters to a
`TensorBoardLogger.TBLogger`. Implemented by the `QGMLTensorBoardLoggerExt`
extension when `TensorBoardLogger` is loaded.
"""
function log_hyperparams end

"""
    log_optim(tbl, optimizer::Optimisers.AbstractRule)

Log the optimizer configuration to a `TensorBoardLogger.TBLogger`. Implemented by
the `QGMLTensorBoardLoggerExt` extension when `TensorBoardLogger` is loaded.
"""
function log_optim end

"""
    load_loss_history(reader) -> Vector{Vector{Float64}}

Deserialize the `loss` tag from a saved `TensorBoardLogger.TBReader`, grouped
into a vector of per-step loss vectors according to `epoch_schedule`.
Implemented by the `QGMLTensorBoardLoggerExt` extension when
`TensorBoardLogger` is loaded.
"""
function load_loss_history end
