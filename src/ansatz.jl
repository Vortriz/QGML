export ansatz

"""
    create_layer(::Type{HEA{M}}, n_qubits::Int64) where {M <: AbstractMeasurement}

Construct a single layer of the Hardware-Efficient Ansatz (`HEA`) on `n_qubits` qubits,
consisting of `Rx` and `Ry` single-qubit rotations followed by nearest-neighbor `CZ` gates
(with periodic wrap-around for `n_qubits > 2`).
"""
function create_layer(::Type{HEA{M}}, n_qubits::Int64) where {M <: AbstractMeasurement}
    register = 1:n_qubits
    # Avoid duplicating the (1, 2) / (2, 1) CZ gate when there are only 2 qubits
    entangle_pairs = if n_qubits == 2
        [(1, 2)]
    else
        [(i, mod1(i + 1, n_qubits)) for i in register]
    end

    layer = chain(n_qubits)
    for i in register
        push!(layer, put(i => Rx(0)))
        push!(layer, put(i => Ry(0)))
    end

    for (i, j) in entangle_pairs
        push!(layer, cz(i, j))
    end

    return layer
end

# Entanglement-variational Hardware-efficient Ansatz
@const_gate Rxp::ComplexF64 = Rx(π / 2) |> mat
@const_gate Rxn::ComplexF64 = Rx(-π / 2) |> mat

XX(i::Int64) = chain(cnot(i, i + 1), put(i => Rx(0)), cnot(i, i + 1))
ZZ(i::Int64) = chain(cnot(i, i + 1), put(i + 1 => Rz(0)), cnot(i, i + 1))
YY(i::Int64) = chain(
    repeat(Rxp, (i, i + 1)),
    cnot(i, i + 1), put(i + 1 => Rz(0)), cnot(i, i + 1),
    repeat(Rxn, (i, i + 1)),
)

# Learnable two-qubit entangling block combining XX, YY, and ZZ interactions
Uₑₙₜ(i::Int64) = chain(XX(i), YY(i), ZZ(i))

"""
    create_layer(::Type{EHA{M}}, n_qubits::Int64) where {M <: AbstractMeasurement}

Construct a single layer of the Entanglement-variational Hardware-efficient Ansatz (`EHA`)
on `n_qubits` qubits, consisting of `Rz-Ry-Rz` single-qubit rotations followed by learnable
`Uₑₙₜ` entangling blocks on adjacent qubit pairs `1:(n_qubits - 1)`.
"""
function create_layer(::Type{EHA{M}}, n_qubits::Int64) where {M <: AbstractMeasurement}
    register = 1:n_qubits

    layer = chain(n_qubits)
    for i in register
        push!(layer, put(i => Rz(0)))
        push!(layer, put(i => Ry(0)))
        push!(layer, put(i => Rz(0)))
    end
    for i in 1:(n_qubits-1)
        push!(layer, Uₑₙₜ(i))
    end

    return layer
end

"""
    ansatz(A::Type{<:AbstractAnsatz}, n_qubits::Int64, n_layers::Int64) -> ChainBlock{2}

Build a canonicalized Yao circuit for ansatz type `A` on `n_qubits` qubits with
`n_layers` repeated layers.
"""
function ansatz(
    A::Type{<:AbstractAnsatz},
    n_qubits::Int64,
    n_layers::Int64,
)::ChainBlock{2}
    circuit = create_layer(A, n_qubits)^n_layers
    return Optimise.canonicalize(circuit)
end

@doc raw"""
    ansatz(A::Type{<:AbstractAnsatz}, n_qubits::Int64, n_layers::Vector{Int64}) -> ChainBlock{2}

Build a canonicalized Yao circuit for ansatz type `A` on `n_qubits` qubits structured as
subblock pairs for identity-block initialization.

For each `subblock_size` in `n_layers`, appends `layer^subblock_size` followed by its
adjoint `(layer')^subblock_size`, so that pairing with [`IdentityParams`](@ref) initializes
each subblock to the identity unitary ``U U^\dagger = I``.
"""
function ansatz(
    A::Type{<:AbstractAnsatz},
    n_qubits::Int64,
    n_layers::Vector{Int64},
)::ChainBlock{2}
    subblocks = chain(n_qubits)
    for subblock_size in n_layers
        layer = create_layer(A, n_qubits)
        push!(subblocks, layer^subblock_size)
        push!(subblocks, layer'^subblock_size)
    end

    return Optimise.canonicalize(subblocks)
end


export IdentityParams, RandParams

"""
    IdentityParams <: AbstractParams
    IdentityParams(ansatz::AbstractAnsatz, T::Int64)

Initialize circuit parameters of size `(ansatz.n_params, T)` using identity-block
initialization to mitigate barren plateaus at the start of training.

Intended for `ansatz` instances constructed with `n_layers::Vector{Int64}`: each subblock's
forward half is initialized randomly in ``[0, 1)``, and its adjoint half is initialized to the
negated reverse so the subblock pair initially evaluates to the identity unitary.

# Fields

  - `params::Matrix{Float64}`: Initialized parameter matrix of shape `(ansatz.n_params, T)`.
"""
struct IdentityParams <: AbstractParams
    params::Matrix{Float64}

    function IdentityParams(ansatz::AbstractAnsatz, T::Int64)
        T <= 0 && throw(DomainError(T, "T should be a positive integer"))

        params = Vector{Matrix{Float64}}()
        # Each subblock in ansatz contains both layer^k and (layer')^k, so
        # n_params_per_layer equals 2 * (parameters per single layer).
        n_params_per_layer = ansatz.n_params ÷ sum(ansatz.n_layers)
        for subblock_size in ansatz.n_layers
            half_subblock_params =
                rand(RNG, Float64, (n_params_per_layer * subblock_size ÷ 2, T))
            push!(params, half_subblock_params)
            push!(params, reverse(-half_subblock_params))
        end

        return new(reduce(vcat, params))
    end
end

"""
    RandParams <: AbstractParams
    RandParams(ansatz::AbstractAnsatz, T::Int64)

Initialize circuit parameters of size `(ansatz.n_params, T)` uniformly at random in `[0, 1)`
for `T` sequential circuit steps.

# Fields

  - `params::Matrix{Float64}`: Initialized parameter matrix of shape `(ansatz.n_params, T)`.
"""
struct RandParams <: AbstractParams
    params::Matrix{Float64}

    function RandParams(ansatz::AbstractAnsatz, T::Int64)
        T <= 0 && throw(DomainError(T, "T should be a positive integer"))

        return new(rand(RNG, Float64, (ansatz.n_params, T)))
    end
end
