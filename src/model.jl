"""
    apply_pqc(ansatz::AbstractAnsatz, register::Register, params::Vector{Float64}) -> BatchState

Dispatch `params` onto `ansatz.circuit`, apply the parameterized quantum circuit
to `register`, and measure the ancilla qubits using `ansatz.measurement` to
obtain the collapsed post-measurement states on the data qubits.
"""
function apply_pqc(
    ansatz::AbstractAnsatz,
    register::Register,
    params::Vector{Float64},
)
    output_register = apply(
        register,
        dispatch(ansatz.circuit, params),
    )

    return QGML.measure(
        ansatz.measurement;
        n_data=ansatz.n_data,
        n_ancilla=ansatz.n_ancilla,
        register=output_register,
    )
end


export train

"""
    train(ansatz::AbstractAnsatz, config::TrainConfig; params::Matrix{Float64}, optimizer::Optimisers.AbstractRule, callback=(loss, step) -> nothing) -> Tuple{Vector{Vector{Float64}}, Matrix{Float64}}

Train a sequential quantum generative model over `config.T` steps by minimizing
the 1-Wasserstein distance between generated and target state ensembles.

For `TrainConfig{Direct}` (QuDT / S-QuDT), every step targets the final
distribution `config.trajectory[end]`. For `TrainConfig{Diffusion}` (QuDDPM),
step `t` targets the next denoised distribution `config.trajectory[t+1]`.

At each step `t`, `ansatz.n_ancilla` zero-initialized ancilla qubits are appended
to the current register, and `params[:, t]` is optimized via `Zygote` and
`optimizer` using the envelope theorem (treating the IPOT optimal transport plan
`Γ` as constant with respect to `params`). After `config.epoch_schedule[t]`
epochs, the full register is evolved through [`apply_pqc`](@ref) to form the
input for step `t + 1`.

# Arguments

  - `ansatz::AbstractAnsatz`: The parameterized quantum circuit and measurement scheme.
  - `config::TrainConfig`: Training schedule, batch size, and target trajectory.
  - `params::Matrix{Float64}`: Initial circuit parameters of size `(n_params, config.T)`.
  - `optimizer::Optimisers.AbstractRule`: Classical optimization rule (e.g., `Optimisers.Adam()`).
  - `callback`: Optional callback invoked each epoch with the scalar `loss`.

# Returns

A tuple `(loss_history, params)` containing the per-step epoch loss vectors
and a copy of the optimized parameter matrix.
"""
function train(
    ansatz::AbstractAnsatz,
    config::TrainConfig;
    params::Matrix{Float64},
    optimizer::Optimisers.AbstractRule,
    callback=(loss, step) -> nothing,
)
    params = deepcopy(params)
    loss_history = [zeros(Float64, n) for n in config.epoch_schedule]
    current_reg = deepcopy(config.trajectory[begin].register)

    @progress for t in 1:config.T
        current_params = params[:, t]
        opt_state = Optimisers.setup(optimizer, current_params)

        # Append fresh |0⟩ ancilla qubits before the step-t circuit
        append_qubits!(current_reg, ansatz.n_ancilla)

        if typeof(config) == TrainConfig{Direct}
            target_matrix = config.trajectory[end].register.state
        elseif typeof(config) == TrainConfig{Diffusion}
            target_matrix = config.trajectory[t+1].register.state
        end

        @progress for epoch in 1:config.epoch_schedule[t]
            # Sample a batch from current register and target matrix
            current_reg_batch::Register = reduce(
                hcat,
                sample(
                    eachcol(current_reg.state),
                    config.batch_size;
                    replace=false,
                ),
            )

            target_matrix_batch = reduce(
                hcat,
                sample(
                    eachcol(target_matrix),
                    config.batch_size;
                    replace=false,
                ),
            )

            loss, grads = Zygote.withgradient(current_params) do p
                output_matrix_batch = apply_pqc(
                    ansatz,
                    current_reg_batch,
                    p,
                )

                # Fidelity-based ground cost C_ij = 1 - |⟨ψ_i | φ_j⟩|^2
                C = 1.0 .- abs2.(target_matrix_batch' * output_matrix_batch)

                # Envelope theorem: differentiate only through C, not the transport plan Γ
                Γ = Zygote.ignore() do
                    return optimal_transport_plan(C; β=0.01, max_iter=500, L=1)
                end

                return dot(Γ, C)
            end

            Optimisers.update!(opt_state, current_params, grads[1])
            loss_history[t][epoch] = loss

            callback(loss)
        end

        # Propagate the entire ensemble through the trained step-t circuit
        current_reg::Register = apply_pqc(
            ansatz,
            current_reg,
            current_params,
        )

        params[:, t] = copy(current_params)
    end

    return loss_history, params
end


export inference

"""
    inference(ansatz::AbstractAnsatz, config::TrainConfig, distribution::AbstractDist, params::Matrix{Float64}) -> ArbitraryTrajectory

Generate an [`ArbitraryTrajectory`](@ref) of length `config.T + 1` starting from
`distribution` by sequentially applying `ansatz` with trained parameters
`params[:, t]` for `t in 1:config.T`.
"""
function inference(
    ansatz::AbstractAnsatz,
    config::TrainConfig,
    distribution::AbstractDist,
    params::Matrix{Float64},
)
    trajectory = Vector{AbstractDist}(undef, config.T + 1)
    trajectory[begin] = deepcopy(distribution)
    current_reg = deepcopy(distribution.register)

    for t in 1:config.T
        append_qubits!(current_reg, ansatz.n_ancilla)

        current_reg::Register = apply_pqc(
            ansatz,
            current_reg,
            params[:, t],
        )

        trajectory[t+1] = ArbitraryDist(deepcopy(current_reg))
    end

    return ArbitraryTrajectory(trajectory)
end
