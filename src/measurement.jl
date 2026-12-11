export AbstractMeasurement, Normal, Alternate, measure

"""
    AbstractMeasurement

Abstract supertype for ancilla measurement strategies applied after a parameterized
quantum circuit.
"""
abstract type AbstractMeasurement end

"""
    Normal <: AbstractMeasurement

Measurement strategy where ancilla qubits occupy the higher-order qubit indices
`(n_data + 1):(n_data + n_ancilla)` and data qubits occupy `1:n_data`.
"""
struct Normal <: AbstractMeasurement end

@doc raw"""
    measure(::Normal; n_data::Int64, n_ancilla::Int64, register::Register) -> BatchState

Projectively measure the ancilla qubits `(n_data + 1):(n_data + n_ancilla)` of
`register` in the computational ``Z``-basis, discard the measurement outcomes, and
return the renormalized post-measurement data-qubit states as a `BatchState` matrix of
size ``(2^{n_{\text{data}}}, \text{nbatch})``.

Sampling of measurement outcomes is wrapped in `Zygote.ignore()` so automatic
differentiation propagates only through the post-measurement state amplitudes.
"""
function QGML.measure(
    ::Normal;
    n_data::Int64,
    n_ancilla::Int64,
    register::Register,
)::BatchState
    batch_size = register.nbatch
    n_a_dim = 1 << n_ancilla
    n_d_dim = 1 << n_data

    # Measurement sampling is discrete and non-differentiable; ignore it in Zygote
    # while keeping gradients through the projected state amplitudes below.
    indices::Vector{Int64} = Zygote.ignore() do
        col_offsets = (0:(batch_size-1)) .* n_a_dim
        # Measure HIGHER bits (the ancilla qubits in Yao's little-endian ordering)
        res = measure(register, (n_data+1):(n_data+n_ancilla); rng=RNG)
        return vec(Int.(res)) .+ 1 .+ col_offsets
    end

    # Reshape into (data_dim, ancilla_dim * batch_size) and select sampled ancilla blocks
    state_2d = reshape(register.state, n_d_dim, :)
    collapsed_state = state_2d[:, indices]

    probs = sum(abs2, collapsed_state; dims=1)
    return collapsed_state ./ sqrt.(probs .+ 1e-12)
end


"""
    Alternate <: AbstractMeasurement

Measurement strategy where ancilla qubits occupy the lower-order qubit indices
`1:n_ancilla` and data qubits occupy `(n_ancilla + 1):(n_ancilla + n_data)`.
"""
struct Alternate <: AbstractMeasurement end

@doc raw"""
    measure(::Alternate; n_data::Int64, n_ancilla::Int64, register::Register) -> BatchState

Projectively measure the ancilla qubits `1:n_ancilla` of `register` in the
computational ``Z``-basis, discard the measurement outcomes, and return the
renormalized post-measurement data-qubit states as a `BatchState` matrix of size
``(2^{n_{\text{data}}}, \text{nbatch})``.

Sampling of measurement outcomes is wrapped in `Zygote.ignore()` so automatic
differentiation propagates only through the post-measurement state amplitudes.
"""
function QGML.measure(
    ::Alternate;
    n_data::Int64,
    n_ancilla::Int64,
    register::Register,
)::BatchState
    batch_size = register.nbatch
    n_a_dim = 1 << n_ancilla
    n_d_dim = 1 << n_data

    indices::Vector{Int64} = Zygote.ignore() do
        col_offsets = (0:(batch_size-1)) .* n_a_dim
        # Measure LOWER bits (the ancilla qubits)
        res = measure(register, 1:n_ancilla; rng=RNG)
        return vec(Int.(res)) .+ 1 .+ col_offsets
    end

    # Permute (ancilla, data, batch) -> (data, ancilla, batch) before indexing
    state_3d = reshape(register.state, n_a_dim, n_d_dim, batch_size)
    state_permuted = permutedims(state_3d, (2, 1, 3))
    state_2d = reshape(state_permuted, n_d_dim, :)

    collapsed_state = state_2d[:, indices]
    probs = sum(abs2, collapsed_state; dims=1)

    return collapsed_state ./ sqrt.(probs .+ 1e-12)
end
