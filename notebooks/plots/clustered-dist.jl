### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 92fa7300-0425-11f2-ac44-ede4a010e7e1
# ╠═╡ show_logs = false
begin
    import Pkg

    # activate the shared project environment
    Pkg.activate(joinpath(@__DIR__, ".."))

    # This file needs to be executed from notebooks/ dir
    cd(joinpath(@__DIR__, ".."))
    base_path = ".."
    Pkg.develop(Pkg.PackageSpec(; path=base_path))
    Pkg.precompile()

    using QGML
    using CairoMakie
    using TensorBoardLogger
    using PlutoSerialization
    using Statistics
    using LaTeXStrings
end

# ╔═╡ 937bda90-5c0b-4fa6-ad4f-59c732290a26
begin
    set_theme!(theme_latexfonts())
    update_theme!(; fontsize=22)
    palette = Makie.wong_colors()
    models = [
        (name="QuDT", dir="qudt", marker=:diamond, color=palette[4]),
        (name="QuDDPM", dir="quddpm", marker=:circle, color=palette[1]),
        (name="S-QuDT", dir="s-qudt", marker=:rect, color=palette[2]),
        (name="S-QuDT (EHA)", dir="s-qudt_eha", marker=:utriangle, color=palette[3]),
    ]
end;

# ╔═╡ a7c4e812-3f1b-4d9a-8c2e-5b6d7e8f9012
results = map(models) do m
    path = joinpath(base_path, "data", "clustered-dist", m.dir)

    loss_history = QGML.load_loss_history(TBReader(path))
    train_tail = [last(h, min(50, length(h))) for h in loss_history]
    train_mean = mean.(train_tail)
    train_std = std.(train_tail)

    model = open(deserialize, joinpath(path, "model.jls"))
    ansatz = model.ansatz
    config = model.config
    params = open(deserialize, joinpath(path, "params.jls"))

    w0 = wasserstein_distance(
        config.trajectory[begin].register.state,
        config.trajectory[end].register.state;
        β=0.01,
        max_iter=500,
        L=1,
    )
    pushfirst!(train_mean, w0)
    pushfirst!(train_std, 0.0)

    gen_traj = inference(
        ansatz,
        config,
        HaarDist(;
            n_qubits=ansatz.n_data,
            n_samples=config.batch_size,
        ),
        params,
    )

    eval_loss = [
        wasserstein_distance(
            gen_traj[t+1].register.state,
            (
                config isa TrainConfig{Diffusion} ?
                config.trajectory[t+1].register.state :
                config.trajectory[end].register.state
            );
            β=0.01,
            max_iter=500,
            L=1,
        ) for t in 0:config.T
    ]

    return (
        name=m.name,
        marker=m.marker,
        color=m.color,
        T=config.T,
        train_mean=train_mean,
        train_std=train_std,
        eval_loss=eval_loss,
    )
end;

# ╔═╡ b8d5f923-4e2c-4a0b-9d3f-6c7e8f9a0123
begin
    fig = Figure(; size=(700, 450))
    max_T = maximum(r.T for r in results)
    ax = Axis(
        fig[1, 1];
        xlabel=L"t",
        ylabel=L"W_2^2",
        xlabelfont=:bold,
        ylabelfont=:bold,
        xticks=0:max_T,
        yticks=LogTicks(-3:0),
        yminorticksvisible=true,
        yminorticks=IntervalsBetween(9),
        yscale=log10,
    )

    for r in results
        ts = 0:r.T
        errorbars!(
            ax,
            ts,
            r.train_mean,
            r.train_std;
            color=r.color,
            whiskerwidth=6,
        )
        scatterlines!(
            ax,
            ts,
            r.train_mean;
            color=(r.color, 0.6),
            marker=r.marker,
            markersize=14,
            label="$(r.name) (train)",
        )
        scatterlines!(
            ax,
            ts,
            r.eval_loss;
            color=r.color,
            linestyle=Linestyle([0.0, 3.0, 8.0]),
            marker=r.marker,
            markercolor=:transparent,
            strokecolor=r.color,
            strokewidth=1.5,
            markersize=14,
            label="$(r.name) (eval)",
        )
    end

    axislegend(ax; position=:lb, labelsize=18)
    fig
end

# ╔═╡ bdd30fde-71e6-4c05-a270-5b9f8a5335a3
CairoMakie.save(
    joinpath(base_path, "plots", "clustered-dist", "W_2^2 vs t.svg"),
    fig,
)

# ╔═╡ Cell order:
# ╟─92fa7300-0425-11f2-ac44-ede4a010e7e1
# ╠═937bda90-5c0b-4fa6-ad4f-59c732290a26
# ╠═a7c4e812-3f1b-4d9a-8c2e-5b6d7e8f9012
# ╠═b8d5f923-4e2c-4a0b-9d3f-6c7e8f9a0123
# ╠═bdd30fde-71e6-4c05-a270-5b9f8a5335a3
