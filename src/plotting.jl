export plot_loss_history

"""
    plot_loss_history(loss_history::Vector{Vector{Float64}}; yscale::Function=identity) -> CairoMakie.Figure

Plot the per-epoch training loss history concatenated across all sequential
training steps, with a horizontal dashed reference line at the mean of the last
10 epochs of the final step.

# Arguments

  - `loss_history::Vector{Vector{Float64}}`: Loss values per epoch for each step ``t \\in 1:T``.
  - `yscale::Function=identity`: Y-axis scale function (`identity` or `log10`).
"""
function plot_loss_history(
    loss_history::Vector{Vector{Float64}};
    yscale::Function=identity,
)
    fig = Figure()
    ax = Axis(
        fig[1, 1];
        yscale=yscale,
        xlabel="Iterations",
        ylabel="Loss",
    )

    if yscale == log10
        ylims!(ax, 1e-3, 1)
    else
        ylims!(ax, 0, 1)
    end

    # Concatenate step epoch counts into cumulative iteration ranges
    iter_schedule = length.(loss_history)
    x = cumsum(iter_schedule)
    pushfirst!(x, 0)

    for t in eachindex(loss_history)
        lines!(
            ax,
            (x[t]+1):x[t+1],
            loss_history[t],
        )
    end

    final_loss = last(loss_history[end], 10) |> mean
    hlines!(
        ax,
        final_loss;
        color=:red,
        alpha=0.4,
        linestyle=:dash,
        label="Final Loss = $(round(final_loss, digits=4))",
    )
    axislegend(ax; position=:rt)

    return fig

end


export plot_bloch

"""
    _bloch_helper!(pos::GridPosition, reg::Union{BatchedArrayReg{2, ComplexF64, Transpose{ComplexF64, Matrix{ComplexF64}}}, BatchedArrayReg{2, ComplexF64, Matrix{ComplexF64}}})

Render a batched 1-qubit `Register` onto a `QuantumToolbox.Bloch` sphere at
grid position `pos`.
"""
function _bloch_helper!(
    pos::GridPosition,
    reg::Union{
        BatchedArrayReg{2, ComplexF64, Transpose{ComplexF64, Matrix{ComplexF64}}},
        BatchedArrayReg{2, ComplexF64, Matrix{ComplexF64}},
    },
    point_size::Int64,
)
    b = QT.Bloch()
    points = zeros(Float64, (3, length(reg)))

    for (i, s) in reg.state |> eachcol |> enumerate
        ψ = s[1] * QT.basis(2, 0) + s[2] * QT.basis(2, 1)
        points[:, i] =
            [
                QT.expect(QT.sigmax(), ψ),
                QT.expect(QT.sigmay(), ψ),
                QT.expect(QT.sigmaz(), ψ),
            ] |> real
    end

    QT.add_points!(b, points)
    b.point_size = [point_size]

    QT.render(b; location=pos)
end

"""
    plot_bloch(dist::AbstractDist; square::Bool=false) -> CairoMakie.Figure

Plot a 1-qubit state distribution `dist` on the Bloch sphere. Throws a
`DomainError` if `dist.n_qubits != 1`.

# Arguments

  - `dist::AbstractDist`: 1-qubit distribution to visualize.
  - `square::Bool=false`: If `true`, enforce a 1:1 aspect ratio and hide axis decorations.
  - `background::Bool=true`: If `false`, make the figure background transparent.
  - `point_size::Int64=3`: Size of the points on the Bloch sphere.
"""
function plot_bloch(
    dist::AbstractDist;
    square::Bool=false,
    background::Bool=true,
    point_size::Int64=3,
)
    dist.n_qubits != 1 && throw(
        DomainError(
            dist.n_qubits,
            "Plotting on Bloch sphere is only available for 1 qubit system",
        ),
    )

    fig = if background
        Figure()
    else
        Figure(; backgroundcolor=:transparent)
    end

    _bloch_helper!(fig[1, 1], dist.register, point_size)

    # To make the plot square and remove axes
    if square
        ax = Axis(fig[1, 1]; aspect=1)
        hidedecorations!(ax)
        hidespines!(ax)
        colsize!(fig.layout, 1, Aspect(1, 1.0))
        resize_to_layout!(fig)

        if background == false
            ax.backgroundcolor = :transparent
        end
    end

    return fig
end

"""
    plot_bloch(; traj::AbstractTrajectory, title::String, ref_dist::Union{Nothing, AbstractDist}=nothing, ref_label::Union{Nothing, String}=nothing) -> CairoMakie.Figure

Plot each step of a 1-qubit `traj` as a grid of Bloch spheres (up to 5 columns
per row), optionally appending `ref_dist` with label `ref_label`.
"""
function plot_bloch(;
    traj::AbstractTrajectory,
    title::String,
    ref_dist::Union{Nothing, AbstractDist}=nothing,
    ref_label::Union{Nothing, String}=nothing,
    point_size::Int64=3,
)
    is_ref = !isnothing(ref_dist) && !isnothing(ref_label)

    n_steps = is_ref ? length(traj) + 1 : length(traj)
    n_cols = min(n_steps, 5)
    n_rows = ceil(Int, n_steps / n_cols)
    # Map linear step index t (1-based) to (row, col) in a 5-column grid
    coords(t) = (t - 1) ÷ n_cols + 1, (t - 1) % n_cols + 1

    fig = Figure(; size=(400 * n_cols, 400 * n_rows + 50))

    for (t, dist) in enumerate(traj)
        row, col = coords(t)
        _bloch_helper!(fig[row, col], dist.register, point_size)
        Label(
            fig[row, col, Top()];
            text=L"\textbf{Step $%$(t-1)$}",
            padding=(0, 0, 5, 0),
            fontsize=20,
        )
    end

    if is_ref
        row, col = coords(n_steps)
        _bloch_helper!(fig[row, col], ref_dist.register, point_size)
        Label(
            fig[row, col, Top()];
            text=L"\textbf{ %$ref_label }",
            padding=(0, 0, 5, 0),
            fontsize=20,
        )
    end

    Label(fig[0, :], title; fontsize=20, font=:bold, padding=(0, 0, 10, 0))

    return fig
end


"""
    plot(::Type{ClusteredDist}; traj::AbstractTrajectory, title::String, ref_dist::Union{Nothing, AbstractDist}=nothing, ref_label::Union{Nothing, String}=nothing) -> CairoMakie.Figure

Plot the Maximum Mean Discrepancy ([`mmd_distance`](@ref)) between each step of
`traj` and `ref_dist` over time ``t``, with a dashed reference line at the final
value.
"""
function plot(
    ::Type{ClusteredDist};
    traj::AbstractTrajectory,
    title::String,
    ref_dist::Union{Nothing, AbstractDist}=nothing,
    ref_label::Union{Nothing, String}=nothing,
)
    distances = Float64[]
    for step in traj
        push!(
            distances,
            mmd_distance(step.register.state, ref_dist.register.state),
        )
    end

    fig = Figure()
    ax = Axis(
        fig[1, 1];
        title=title,
        xlabel=L"t",
        ylabel=rich(
            rich("MMD"; font="mono"),
            "\n (wrt $ref_label)",
        ),
        xgridvisible=false,
        ygridvisible=false,
    )
    ylims!(ax, 0, 1)

    scatter!(ax, 0:(length(distances)-1), distances)
    hlines!(
        ax,
        distances[end];
        alpha=0.4, color=:red, linestyle=:dash,
        label="Final Value = $(round(distances[end], digits=4))",
    )
    axislegend(ax; position=:rt)

    return fig
end

@doc raw"""
    plot(::Type{CircleDist}; traj::AbstractTrajectory, title::String, ref_dist::Union{Nothing, AbstractDist}=nothing, ref_label::Union{Nothing, String}=nothing) -> CairoMakie.Figure

Plot the ensemble-averaged squared expectation value
``\overline{\langle Y \rangle^2}`` across `traj` to measure deviation from the
``X``-``Z`` plane, along with the value of `ref_dist` at the final step.
"""
function plot(
    ::Type{CircleDist};
    traj::AbstractTrajectory,
    title::String,
    ref_dist::Union{Nothing, AbstractDist}=nothing,
    ref_label::Union{Nothing, String}=nothing,
)
    distances = Float64[]
    for step in traj
        push!(
            distances,
            expect(Y, step.register) .|> abs2 |> mean,
        )
    end

    fig = Figure()
    ax = Axis(
        fig[1, 1];
        title=title,
        xlabel=L"t",
        ylabel=L"\overline{\left\langle Y \right\rangle^2}",
        xgridvisible=false,
        ygridvisible=false,
    )
    ylims!(ax, 0, 1)

    scatter!(ax, 0:(length(distances)-1), distances)
    hlines!(
        ax,
        distances[end];
        alpha=0.4, color=:red, linestyle=:dash,
        label="Final Value = $(round(distances[end], digits=4))",
    )

    scatter!(
        ax,
        length(distances) - 1, expect(Y, ref_dist.register) .|> abs2 |> mean;
        alpha=0.0, strokecolor=:black, strokewidth=2,
        label=ref_label,
    )

    axislegend(ax; position=:rt)

    return fig
end

@doc raw"""
    _qkr_helper!(pos::GridPosition, reg::Union{BatchedArrayReg{2, ComplexF64, Transpose{ComplexF64, Matrix{ComplexF64}}}, BatchedArrayReg{2, ComplexF64, Matrix{ComplexF64}}}, title::String)

Plot the ensemble-averaged, peak-centered probability distribution
``|\psi(p)|^2`` on a logarithmic scale against momentum index ``m`` at `pos`.
"""
function _qkr_helper!(
    pos::GridPosition,
    reg::Union{
        BatchedArrayReg{2, ComplexF64, Transpose{ComplexF64, Matrix{ComplexF64}}},
        BatchedArrayReg{2, ComplexF64, Matrix{ComplexF64}},
    },
    title::String,
)
    ax = Axis(
        pos;
        title=title,
        xlabel=L"m",
        ylabel=L"\left| \psi(p) \right|^2",
        yscale=log10,
        yticks=LogTicks(LinearTicks(5)),
        yminorticksvisible=true,
        yminorticks=IntervalsBetween(10),
    )

    # FFT-ordered momentum indices: [0, 1, ..., dims/2 - 1, -dims/2, ..., -1]
    dims, n = size(reg.state)
    m_vec = [0:(dims/2-1); (-dims/2):-1]
    avg_amplitudes = zeros(Float64, dims)

    for ψ in reg.state |> eachcol
        amplitudes = get_centered_amplitudes(ψ)
        avg_amplitudes += amplitudes
    end
    avg_amplitudes /= n

    scatter!(
        ax,
        m_vec, avg_amplitudes;
        markersize=5,
        label=:none,
    )
end

"""
    plot(dist::QKRLocalizedDist; title::String) -> CairoMakie.Figure

Plot the ensemble-averaged, peak-centered momentum-space probability distribution
of a [`QKRLocalizedDist`](@ref).
"""
function plot(
    dist::QKRLocalizedDist;
    title::String,
)
    fig = Figure()
    _qkr_helper!(fig[1, 1], dist.register, title)

    return fig
end

"""
    plot(::Type{QKRLocalizedDist}; traj::AbstractTrajectory, title::String, ref_dist::Union{Nothing, AbstractDist}=nothing, ref_label::Union{Nothing, String}=nothing) -> CairoMakie.Figure

Plot the momentum-space probability distribution for every step of `traj` in a
grid (up to 5 columns per row), optionally appending `ref_dist`.
"""
function plot(
    ::Type{QKRLocalizedDist};
    traj::AbstractTrajectory,
    title::String,
    ref_dist::Union{Nothing, AbstractDist}=nothing,
    ref_label::Union{Nothing, String}=nothing,
)
    is_ref = !isnothing(ref_dist) && !isnothing(ref_label)

    n_steps = is_ref ? length(traj) + 1 : length(traj)
    n_cols = min(n_steps, 5)
    n_rows = ceil(Int, n_steps / n_cols)
    coords(t) = (t - 1) ÷ n_cols + 1, (t - 1) % n_cols + 1

    fig = Figure(; size=(400 * n_cols, 400 * n_rows + 50))

    for (t, dist) in enumerate(traj)
        row, col = coords(t)
        _qkr_helper!(fig[row, col], dist.register, L"\textbf{Step $%$(t-1)$}")
    end

    if is_ref
        row, col = coords(n_steps)
        _qkr_helper!(fig[row, col], ref_dist.register, L"\textbf{ %$ref_label }")
    end

    Label(fig[0, :], title; fontsize=20, font=:bold, padding=(0, 0, 10, 0))

    return fig
end

"""
    plot(dist::TFIMDist; title::String) -> CairoMakie.Figure

Plot a kernel density estimate of the [`magnetization`](@ref) ``M`` for a
single [`TFIMDist`](@ref).
"""
function plot(
    dist::TFIMDist;
    title::String,
)
    fig = Figure()
    ax = Axis(
        fig[1, 1];
        title=title,
        xlabel=L"M",
        ylabel=L"PDF(M)",
        xgridvisible=false,
        ygridvisible=false,
    )
    xlims!(ax, 0, 1)

    density!(
        ax,
        magnetization(dist.register);
        alpha=0.5,
    )

    return fig
end

"""
    plot(::Type{TFIMDist}; traj::AbstractTrajectory, title::String, ref_dist::Union{Nothing, AbstractDist}=nothing, ref_label::Union{Nothing, String}=nothing) -> CairoMakie.Figure

Overlay kernel density estimates of the [`magnetization`](@ref) ``M`` for each
step ``t`` of `traj`, and optionally `ref_dist`.
"""
function plot(
    ::Type{TFIMDist};
    traj::AbstractTrajectory,
    title::String,
    ref_dist::Union{Nothing, AbstractDist}=nothing,
    ref_label::Union{Nothing, String}=nothing,
)
    fig = Figure()
    ax = Axis(
        fig[1, 1];
        title=title,
        xlabel=L"M",
        ylabel=L"PDF(M)",
        xgridvisible=false,
        ygridvisible=false,
    )
    xlims!(ax, 0, 1)

    for (t, step) in enumerate(traj)
        density!(
            ax,
            magnetization(step.register);
            alpha=0.5,
            label=L"t = %$(t-1)",
        )
    end

    if !isnothing(ref_dist) && !isnothing(ref_label)
        density!(
            ax,
            magnetization(ref_dist.register);
            alpha=0.3, strokecolor=:black, strokewidth=2,
            label=ref_label,
        )
    end

    axislegend(ax; position=:lt)

    return fig
end
