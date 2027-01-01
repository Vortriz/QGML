module QGMLTensorBoardLoggerExt

using QGML: QGML, AbstractAnsatz, TrainConfig, AbstractParams
import Optimisers
using TensorBoardLogger: TensorBoardLogger, TBLogger, TBReader, log_text, map_summaries

function QGML.log_hyperparams(
    tbl::TBLogger,
    ansatz::AbstractAnsatz,
    config::TrainConfig,
    initial_params::AbstractParams,
)
    for field in [:n_data, :n_ancilla, :n_qubits, :n_layers]
        log_text(
            tbl,
            field |> string,
            getfield(ansatz, field);
            step=0,
        )
    end

    log_text(
        tbl,
        "measurement",
        ansatz.measurement |> typeof |> string;
        step=0,
    )

    for field in [:dataset_size, :batch_size, :T, :epoch_schedule]
        log_text(
            tbl,
            field |> string,
            getfield(config, field);
            step=0,
        )
    end

    log_text(
        tbl,
        "trajectory",
        config.trajectory |> typeof |> string;
        step=0,
    )
    log_text(
        tbl,
        "initial_dist",
        config.trajectory.steps[begin] |> typeof |> string;
        step=0,
    )
    log_text(
        tbl,
        "target_dist",
        config.trajectory.steps[end] |> typeof |> string;
        step=0,
    )

    log_text(
        tbl,
        "initialization",
        initial_params |> typeof |> string;
        step=0,
    )

    return
end

function QGML.log_optim(
    tbl::TBLogger,
    optimizer::Optimisers.AbstractRule,
)
    log_text(
        tbl,
        "optimizer",
        string(optimizer);
        step=0,
    )

    return
end

const TBValue = TensorBoardLogger.tensorboard.var"Summary.Value"

function Base.getproperty(v::TBValue, sym::Symbol)
    if sym === :tensor
        val = getfield(v, :value)
        return (!isnothing(val) && val.name === :tensor) ? val[] : nothing
    end
    return getfield(v, sym)
end

function QGML.load_loss_history(reader::TBReader)::Vector{Vector{Float64}}
    epoch_schedule = Int[]
    losses = Float64[]

    map_summaries(reader) do tag, iter, val
        if tag == "epoch_schedule"
            epoch_schedule = parse.(Int, val)
            losses = Vector{Float64}(undef, sum(epoch_schedule))
        elseif tag == "loss"
            losses[iter] = Float64(val)
        end
    end

    n_losses = length(losses)
    expected_len = sum(epoch_schedule)
    if n_losses != expected_len
        error(
            "Expected $expected_len loss values from epoch_schedule $epoch_schedule, got $n_losses.",
        )
    end

    loss_history = Vector{Vector{Float64}}(undef, length(epoch_schedule))
    offset = 1
    for (t, n) in enumerate(epoch_schedule)
        loss_history[t] = losses[offset:(offset+n-1)]
        offset += n
    end

    return loss_history
end

end
