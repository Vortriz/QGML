export ArbitraryTrajectory

"""
    ArbitraryTrajectory <: AbstractTrajectory

Generic trajectory tracking a sequence of quantum state distributions in `steps`.

# Fields

  - `steps::Vector{AbstractDist}`: Ordered sequence of distributions along the trajectory.
"""
struct ArbitraryTrajectory <: AbstractTrajectory
    steps::Vector{AbstractDist}
end


export Direct

"""
    Direct <: AbstractTrajectory
    Direct(; initial_dist::AbstractDist, target_dist::AbstractDist)

Two-step trajectory `[initial_dist, target_dist]` for direct transport models (QuDT and
S-QuDT), where circuits are trained directly against the final `target_dist` without
intermediate scrambling targets.

# Arguments

  - `initial_dist::AbstractDist`: Starting distribution (typically `HaarDist`).
  - `target_dist::AbstractDist`: Target distribution to generate.
"""
struct Direct <: AbstractTrajectory
    steps::Vector{AbstractDist}

    function Direct(;
        initial_dist::AbstractDist,
        target_dist::AbstractDist,
    )
        return new(AbstractDist[initial_dist, target_dist])
    end
end


export Diffusion, scramble_circuit

@doc raw"""
    RZZ(n::Int64, i::Int64, j::Int64)::ChainBlock{2}

Construct a parameterized two-qubit ``R_{ZZ}(\theta)`` gate between qubits `i` and `j`
on an `n`-qubit register via ``\text{CNOT}_{i,j} (I \otimes R_z(\theta)_j) \text{CNOT}_{i,j}``.
"""
RZZ(n::Int64, i::Int64, j::Int64)::ChainBlock{2} =
    chain(n, control(i, j => X), put(j => Rz(0)), control(i, j => X))

@doc raw"""
    scramble_circuit(n_qubits::Int64)::ChainBlock{2}

Build one fast-scrambling circuit block for `n_qubits` qubits, consisting of
single-qubit Euler rotations ``R_z R_y R_z`` on every qubit followed by all-to-all
two-qubit ``R_{ZZ}`` entangling gates.

The returned circuit has ``3n + \binom{n}{2}`` trainable/sampleable parameters
(where ``n = \text{n\_qubits}``) and is canonicalized with `Yao.Optimise.canonicalize`.

# Arguments
- `n_qubits::Int64`: Number of qubits in the register.

# Returns
- `ChainBlock{2}`: Canonicalized parameterized scrambling circuit.
"""
function scramble_circuit(n_qubits::Int64)::ChainBlock{2}
    register = 1:n_qubits
    circuit = chain(n_qubits)

    for i in register
        push!(circuit, put(i => Rz(0)))
        push!(circuit, put(i => Ry(0)))
        push!(circuit, put(i => Rz(0)))
    end

    RZZ_combinations = combinations(register, 2)
    for (i, j) in RZZ_combinations
        push!(circuit, RZZ(n_qubits, i, j))
    end

    return Optimise.canonicalize(circuit)
end

@doc raw"""
    Diffusion <: AbstractTrajectory
    Diffusion(; target_dist::AbstractDist, weight_schedule::Vector{Float64})

Forward-scrambling diffusion trajectory of length `length(weight_schedule) + 1` for
QuDDPM training.

Starting from `target_dist`, each forward step applies an independently sampled
`scramble_circuit` to every state in the ensemble with rotation angles scaled by
`weight_schedule`. The sequence is then reversed via `reverse!` so that `steps[1]`
holds the maximally scrambled prior (`HaarDist`) and `steps[end]` holds `target_dist`,
matching the reverse denoising order used during training.

# Arguments
- `target_dist::AbstractDist`: Clean target distribution at the end of the reverse process.
- `weight_schedule::Vector{Float64}`: Per-step scrambling strength multipliers of length `T`.
"""
struct Diffusion <: AbstractTrajectory
    steps::Vector{AbstractDist}

    function Diffusion(;
        target_dist::AbstractDist,
        weight_schedule::Vector{Float64},
    )
        T = length(weight_schedule)
        n_qubits = target_dist.n_qubits
        circuit = scramble_circuit(n_qubits)

        steps = Vector{AbstractDist}(undef, T + 1)
        steps[begin] = deepcopy(target_dist)

        for t in 1:T
            reg = deepcopy(target_dist.register)

            for r in 1:reg.nbatch
                reg_view = viewbatch(reg, r)
                # Run through all steps up to the current timestep t
                for prev_t in 1:t
                    # Sample 1-qubit angles in [-π/8, π/8] and 2-qubit RZZ angles in
                    # [0.4, 0.6] / (2√n), both scaled by weight_schedule[prev_t]
                    params = vcat(
                        weight_schedule[prev_t] .*
                        (rand(RNG, Float64, n_qubits * 3) .* (π / 4) .- (π / 8)),
                        weight_schedule[prev_t] .*
                        (rand(RNG, Float64, binomial(n_qubits, 2)) .* 0.2 .+ 0.4) ./
                        (2.0 * sqrt(n_qubits)),
                    )

                    dispatch!(circuit, params)
                    apply!(reg_view, circuit)
                end
            end

            steps[t+1] = ArbitraryDist(reg)
        end

        # Mark the final scrambled ensemble as HaarDist and reverse to denoising order
        steps[end] = HaarDist(steps[end].register)
        reverse!(steps)

        return new(steps)
    end
end
