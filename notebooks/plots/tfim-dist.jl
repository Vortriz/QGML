### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 18c6f4ff-6c52-4b2a-b414-3bc647083c11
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

    using CUDA
    using QGML
    using CairoMakie
    using TensorBoardLogger
    using PlutoSerialization
    using Statistics
    using LaTeXStrings
end

# ╔═╡ 92663433-36de-434a-9358-ce6991745b50
begin
    set_theme!(theme_latexfonts())
    update_theme!(; fontsize=22)
    palette = Makie.wong_colors()

    models_n6 = [
        (name="QuDDPM", dir="quddpm", marker=:circle, color=palette[1]),
        (name="S-QuDT", dir="s-qudt", marker=:rect, color=palette[2]),
    ]
    model_n9_spec = (name="S-QuDT", dir="s-qudt_n9", marker=:rect, color=palette[2])
end;

# ╔═╡ ba6d6a39-4705-4f06-958e-8ecbd4b0b6b5
function load_tfim_result(m)
    path = joinpath(base_path, "data", "tfim-dist", m.dir)

    loss_history = QGML.load_loss_history(TBReader(path))
    train_tail = [last(h, min(100, length(h))) for h in loss_history]
    train_mean = mean.(train_tail)
    train_std = std.(train_tail)

    model = open(deserialize, joinpath(path, "model.jls"))
    ansatz = model.ansatz
    config = model.config
    params = open(deserialize, joinpath(path, "params.jls"))

    init_dist = config.trajectory[begin]
    target_dist = config.trajectory[end]

    w0 = wasserstein_distance(
        init_dist.register.state,
        target_dist.register.state;
        β=0.01,
        max_iter=500,
        L=1,
    )
    pushfirst!(train_mean, w0)
    pushfirst!(train_std, 0.0)

    gen_traj = inference(ansatz, config, init_dist, params)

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
        init_mag=QGML.magnetization(init_dist.register),
        final_mag=QGML.magnetization(gen_traj[end].register),
        target_mag=QGML.magnetization(target_dist.register),
    )
end

# ╔═╡ 2ae9b48d-48f8-4885-9583-bc2b4cf5837f
begin
    results_n6 = map(load_tfim_result, models_n6)
    result_n9 = load_tfim_result(model_n9_spec)
end;

# ╔═╡ bcddfe42-6831-45e4-bf4b-cdfca285f3ee
begin
    function plot_losses!(ax, results)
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
    end

    function plot_pdfs!(ax, results)
        ref = results[end]
        density!(
            ax,
            ref.init_mag;
            color=(:gray, 0.3),
            strokecolor=:gray,
            strokewidth=1.5,
            label="Initial",
        )
        for r in results
            density!(
                ax,
                r.final_mag;
                color=(r.color, 0.4),
                strokecolor=r.color,
                strokewidth=2,
                label="$(r.name) (final)",
            )
        end
        density!(
            ax,
            ref.target_mag;
            color=:transparent,
            strokecolor=:black,
            strokewidth=2,
            linestyle=:dash,
            label="Target",
        )
    end
end

# ╔═╡ 5faddc98-0480-11f2-971a-bd8656f62862
begin
    fig = Figure(; size=(1100, 800))
    max_T_n6 = maximum(r.T for r in results_n6)

    ax11 = Axis(
        fig[1, 1];
        title=L"(a) $n=6$: Loss",
        titlealign=:left,
        xlabel=L"t",
        ylabel=L"W_2^2",
        xlabelfont=:bold,
        ylabelfont=:bold,
        xticks=0:max_T_n6,
        yticks=LogTicks(-3:0),
        yminorticksvisible=true,
        yminorticks=IntervalsBetween(9),
        yscale=log10,
    )
    ax12 = Axis(
        fig[1, 2];
        title=L"(b) $n=6$: Magnetization PDF",
        titlealign=:left,
        xlabel=L"M",
        ylabel=L"\mathrm{PDF}(M)",
        xgridvisible=false,
        ygridvisible=false,
    )
    xlims!(ax12, 0, 1)

    ax21 = Axis(
        fig[2, 1];
        title=L"(c) $n=9$: Loss",
        titlealign=:left,
        xlabel=L"t",
        ylabel=L"W_2^2",
        xlabelfont=:bold,
        ylabelfont=:bold,
        xticks=0:result_n9.T,
        yticks=LogTicks(-3:0),
        yminorticksvisible=true,
        yminorticks=IntervalsBetween(9),
        yscale=log10,
    )
    ax22 = Axis(
        fig[2, 2];
        title=L"(d) $n=9$: Magnetization PDF",
        titlealign=:left,
        xlabel=L"M",
        ylabel=L"\mathrm{PDF}(M)",
        xgridvisible=false,
        ygridvisible=false,
    )
    xlims!(ax22, 0, 1)

    plot_losses!(ax11, results_n6)
    plot_pdfs!(ax12, results_n6)
    plot_losses!(ax21, [result_n9])
    plot_pdfs!(ax22, [result_n9])

    linkyaxes!(ax11, ax21)

    axislegend(ax11; position=:lb, labelsize=16)
    axislegend(ax12; position=:lt, labelsize=16)
    axislegend(ax21; position=:lb, labelsize=16)
    axislegend(ax22; position=:lt, labelsize=16)

    fig
end

# ╔═╡ 9721d6f1-4dcd-4ffb-8cd4-82f18da86962
CairoMakie.save(joinpath(base_path, "plots", "tfim-dist", "losses_and_pdf.svg"), fig)

# ╔═╡ Cell order:
# ╟─18c6f4ff-6c52-4b2a-b414-3bc647083c11
# ╠═92663433-36de-434a-9358-ce6991745b50
# ╠═ba6d6a39-4705-4f06-958e-8ecbd4b0b6b5
# ╠═2ae9b48d-48f8-4885-9583-bc2b4cf5837f
# ╠═bcddfe42-6831-45e4-bf4b-cdfca285f3ee
# ╠═5faddc98-0480-11f2-971a-bd8656f62862
# ╠═9721d6f1-4dcd-4ffb-8cd4-82f18da86962
