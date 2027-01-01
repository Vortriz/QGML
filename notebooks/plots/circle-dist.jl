### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 1a2b3c4d-5e6f-4a7b-8c9d-0e1f2a3b4c5d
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

# ╔═╡ 2b3c4d5e-6f7a-4b8c-9d0e-1f2a3b4c5d6e
begin
    set_theme!(theme_latexfonts())
    update_theme!(; fontsize=22)
    palette = Makie.wong_colors()
    models = [
        (name="QuDDPM", dir="quddpm", marker=:circle, color=palette[1]),
        (name="S-QuDT", dir="s-qudt", marker=:rect, color=palette[2]),
        (name="S-QuDT (EHA)", dir="s-qudt_eha", marker=:utriangle, color=palette[3]),
    ]
end;

# ╔═╡ 3c4d5e6f-7a8b-4c9d-0e1f-2a3b4c5d6e7f
results = map(models) do m
    path = joinpath(base_path, "data", "circle-dist", m.dir)

    loss_history = QGML.load_loss_history(TBReader(path))
    train_tail = [last(h, min(100, length(h))) for h in loss_history]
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

    # Mean squared Pauli-Y expectation value ⟨Y⟩² per step (0 on the X-Z great circle)
    eval_y2 = map(0:config.T) do t
        state = gen_traj[t+1].register.state
        y_exp = 2 .* imag.(conj.(state[1, :]) .* state[2, :])
        return mean(abs2, y_exp)
    end

    return (
        name=m.name,
        marker=m.marker,
        color=m.color,
        T=config.T,
        train_mean=train_mean,
        train_std=train_std,
        eval_y2=eval_y2,
    )
end;

# ╔═╡ 4d5e6f7a-8b9c-4d0e-1f2a-3b4c5d6e7f8a
begin
    fig = Figure(; size=(650, 600))
    max_T = maximum(r.T for r in results)

    ax1 = Axis(
        fig[1, 1];
        title="(a) Training",
        titlealign=:left,
        ylabel=L"W_2^2",
        xticks=0:max_T,
        yticks=LogTicks(-6:0),
        yminorticksvisible=true,
        yminorticks=IntervalsBetween(9),
        yscale=log10,
    )
    ax2 = Axis(
        fig[2, 1];
        title="(b) Evaluation",
        titlealign=:left,
        xlabel=L"t",
        ylabel=L"\overline{\langle Y \rangle^2}",
        xticks=0:max_T,
        yticks=LogTicks(-6:0),
        yminorticksvisible=true,
        yminorticks=IntervalsBetween(9),
        yscale=log10,
    )

    ylims!(ax1, 10.0^-2.5, 10.0^-0.5)
    ylims!(ax2, 10.0^-2, 10.0^0)

    for r in results
        ts = 0:r.T
        errorbars!(
            ax1,
            ts,
            r.train_mean,
            r.train_std;
            color=(r.color, 1.0),
            whiskerwidth=6,
        )
        scatterlines!(
            ax1,
            ts,
            r.train_mean;
            color=(r.color, 0.75),
            marker=r.marker,
            markersize=14,
            label=r.name,
        )
        scatterlines!(
            ax2,
            ts,
            r.eval_y2;
            color=(r.color, 0.75),
            marker=r.marker,
            markersize=14,
            label=r.name,
        )
    end

    linkxaxes!(ax1, ax2)
    hidexdecorations!(ax1; grid=false)
    Legend(fig[1:2, 2], ax1; labelsize=18)

    fig
end

# ╔═╡ 0e773c69-fa9b-44f5-a00b-88f7bebd91be
CairoMakie.save(
    joinpath(base_path, "plots", "circle-dist", "losses vs t.svg"),
    fig,
)

# ╔═╡ Cell order:
# ╟─1a2b3c4d-5e6f-4a7b-8c9d-0e1f2a3b4c5d
# ╠═2b3c4d5e-6f7a-4b8c-9d0e-1f2a3b4c5d6e
# ╠═3c4d5e6f-7a8b-4c9d-0e1f-2a3b4c5d6e7f
# ╠═4d5e6f7a-8b9c-4d0e-1f2a-3b4c5d6e7f8a
# ╠═0e773c69-fa9b-44f5-a00b-88f7bebd91be
