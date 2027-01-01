### A Pluto.jl notebook ###
# v1.1.2

using Markdown
using InteractiveUtils

# ╔═╡ 08042b2c-f9fa-11f1-9234-375eb150262b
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
    using Optimisers
end

# ╔═╡ 86dc29ea-98b0-4a76-a128-52b2b69898ab
begin
    ansatz = HEA(;
        n_data=1,
        n_ancilla=2,
        n_layers=6,
        measurement=Normal(),
    )

    initial_dist = HaarDist(;
        n_qubits=ansatz.n_data,
        n_samples=3000,
    )
    target_dist = CircleDist(;
        n_samples=3000,
    )
    traj = Direct(;
        initial_dist=initial_dist,
        target_dist=target_dist,
    )

    config = TrainConfig(
        traj;
        batch_size=300,
        epoch_schedule=repeat([600], 6),
    )

    initial_params = RandParams(ansatz, config.T)
    optimizer = Optimisers.AMSGrad(0.002)
    plots = Dict{String, CairoMakie.Figure}()
end;

# ╔═╡ 7c00b2b1-defd-4c1f-8af2-9bdb2714c3fe
plot_bloch(
    initial_dist;
    square=true,
    background=false,
    point_size=5,
)

# ╔═╡ 535aa711-c18d-4b83-adea-18dc57fba960
plots["target_dist"] = plot_bloch(
    target_dist;
    square=true,
    background=false,
    point_size=5,
)

# ╔═╡ a24bf838-24bc-4d42-8023-2f1c0f6a6fe2
loss_history, params = train(
    ansatz,
    config;
    params=initial_params.params,
    optimizer=optimizer,
    callback=(loss) -> nothing,
);

# ╔═╡ b731856d-e363-4ede-ba0a-aa9991209182
plot_loss_history(
    loss_history;
    yscale=log10,
)

# ╔═╡ 07512d14-7bc0-49b3-a5f5-55ffbd8ede82
generated_trajectory = inference(
    ansatz,
    config,
    HaarDist(;
        n_qubits=ansatz.n_data,
        n_samples=500,
    ),
    params,
);

# ╔═╡ b902a734-b04e-41ae-ace6-030cec6688c2
for i in [0, 1, 3, 5, 6]
    plots["evaluation_$i"] = plot_bloch(
        generated_trajectory[i+1];
        square=true,
        background=false,
        point_size=5,
    )
end

# ╔═╡ 3a824406-6594-433a-a286-2b182a953aa6
QGML.save("../plots/schematic", plots)

# ╔═╡ Cell order:
# ╟─08042b2c-f9fa-11f1-9234-375eb150262b
# ╠═86dc29ea-98b0-4a76-a128-52b2b69898ab
# ╠═7c00b2b1-defd-4c1f-8af2-9bdb2714c3fe
# ╠═535aa711-c18d-4b83-adea-18dc57fba960
# ╠═a24bf838-24bc-4d42-8023-2f1c0f6a6fe2
# ╠═b731856d-e363-4ede-ba0a-aa9991209182
# ╠═07512d14-7bc0-49b3-a5f5-55ffbd8ede82
# ╠═b902a734-b04e-41ae-ace6-030cec6688c2
# ╠═3a824406-6594-433a-a286-2b182a953aa6
