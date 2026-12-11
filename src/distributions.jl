"""
    @dist_struct(name)

Define a concrete subtype `name <: AbstractDist` with fields `n_qubits::Int64`,
`n_samples::Int64`, and `register::Register`, along with inner constructors accepting a
`Register` or a `BatchState` matrix.
"""
macro dist_struct(name)
    return quote
        struct $name <: AbstractDist
            n_qubits::Int64
            n_samples::Int64
            register::Register

            function $name(register::Register)
                n_qubits = size(register.state, 1) |> log2 |> Int
                n_samples = register.nbatch
                return new(n_qubits, n_samples, register)
            end

            $name(ensemble::BatchState) = $name(convert(Register, ensemble))
        end
    end |> esc
end

export ArbitraryDist

"""
    ArbitraryDist <: AbstractDist

Represents an arbitrary distribution of quantum states.
"""
@dist_struct ArbitraryDist


export ClusteredDist

"""
    ClusteredDist <: AbstractDist

Represents a distribution of quantum states clustered around a random state.
"""
@dist_struct ClusteredDist

"""
    ClusteredDist(; n_qubits::Int64, n_samples::Int64, spread::Float64=0.05)

Construct a `ClusteredDist` with `n_qubits` states, having `n_samples`, and perturbed around a random center with `spread`.
"""
function ClusteredDist(;
    n_qubits::Int64,
    n_samples::Int64,
    spread::Float64=0.05,
)
    ensemble = (
        randn(RNG, ComplexF64, (2^n_qubits, 1)) .+
        spread * randn(RNG, ComplexF64, (2^n_qubits, n_samples))
    )

    return ClusteredDist(ensemble)
end


export CircleDist

"""
    CircleDist <: AbstractDist

Represents a distribution of 1-qubit quantum states forming a ring in X-Z plane.
"""
@dist_struct CircleDist

"""
    CircleDist(; n_samples::Int64)

Construct a `CircleDist` having `n_samples`.
"""
function CircleDist(;
    n_samples::Int64,
)
    phis = rand(Float64, n_samples) * 2π
    # States cos(ϕ)|0⟩ + sin(ϕ)|1⟩ lie on the X-Z great circle of the Bloch sphere (⟨Y⟩ = 0)
    ensemble_gen = ([cos(phis[i]), sin(phis[i])] .|> ComplexF64 for i in 1:n_samples)
    ensemble = reduce(hcat, ensemble_gen)

    return CircleDist(ensemble)
end


export QKRLocalizedDist, gen_qkr_operator

"""
    QKRLocalizedDist <: AbstractDist

Represents a distribution of Quantum Kicked Rotor (QKR) states that are dynamically localized in momentum space.
"""
@dist_struct QKRLocalizedDist

@doc raw"""
    gen_qkr_operator(; n_qubits::Int64, K::Float64, ħₛ::Float64, β::Float64)::AbstractQuantumObject{Operator}

Construct the Floquet evolution operator ``U`` of the Quantum Kicked Rotor (QKR) in the
momentum basis of dimension ``N = 2^{\text{n\_qubits}}``:

```math
U_{m_1, m_2} = \exp\left(-\frac{i}{2}\hbar_s (m_2 + \beta)^2\right) i^{m_2 - m_1} J_{m_2 - m_1}\left(\frac{K}{\hbar_s}\right)
```

where ``J_d`` is the Bessel function of the first kind of order ``d = m_2 - m_1``.

# Arguments
- `n_qubits::Int64`: Number of qubits defining the Hilbert space dimension ``2^{\text{n\_qubits}}``.
- `K::Float64`: Coupling (kicking) strength of the QKR.
- `ħₛ::Float64`: Scaled Planck constant ``\hbar_s``.
- `β::Float64`: Quasimomentum boundary phase in ``[0, 1)``.

# Returns
- `AbstractQuantumObject{Operator}`: The ``2^{\text{n\_qubits}} \times 2^{\text{n\_qubits}}`` Floquet unitary operator.
"""
function gen_qkr_operator(;
    n_qubits::Int64,
    K::Float64,
    ħₛ::Float64,
    β::Float64,
)::AbstractQuantumObject{Operator}
    dims = 2^n_qubits
    # Standard FFT-ordered momentum eigenvalues: [0, ..., N/2 - 1, -N/2, ..., -1]
    m_vec = [0:(dims/2-1); (-dims/2):-1]
    U = zeros(ComplexF64, (dims, dims))

    Threads.@threads for idx in CartesianIndices(U)
        i, j = idx.I
        m₁, m₂ = m_vec[i], m_vec[j]
        d = m₂ - m₁
        U[idx] = ℯ^(-im / 2 * ħₛ * (m₂ + β)^2) * im^d * besselj(d, K / ħₛ)
    end

    return QT.Qobj(U)
end

@doc raw"""
    QKRLocalizedDist(; n_qubits::Int64, K::Union{Float64, Vector{Float64}}, ħₛ::Union{Float64, Vector{Float64}}, β::Float64=0.0)

Construct a `QKRLocalizedDist` from the eigenstates of the QKR Floquet operator.

# Arguments
- `n_qubits::Int64`: The number of qubits in the QKR system. This will result in basis size of ``2^{\text{n\_qubits}}``.
- `K::Union{Float64, Vector{Float64}}`: The coupling strength of QKR. If of type `Vector{Float64}`, then states are
                                        generated for all values of `K`.
- `ħₛ::Union{Float64, Vector{Float64}}`: Scaled ``\hbar``. If of type `Vector{Float64}`, then states are
                                         generated for all values of `ħₛ`.
- `β::Float64=0.0`: Quasimomentum boundary phase in ``[0, 1)``.
"""
function QKRLocalizedDist(;
    n_qubits::Int64,
    K::Union{Float64, Vector{Float64}},
    ħₛ::Union{Float64, Vector{Float64}},
    β::Float64=0.0,
)
    # Broadcast scalar parameter to match the paired vector length
    if typeof(K) == Float64
        K = fill(K, length(ħₛ))
    end

    if typeof(ħₛ) == Float64
        ħₛ = fill(ħₛ, length(K))
    end

    !(0 <= β < 1) && throw(DomainError(β, "β should belong to [0, 1)"))

    ensemble_gen = (
        gen_qkr_operator(;
            n_qubits=n_qubits,
            K=K[i],
            ħₛ=ħₛ[i],
            β=β,
        ) |> QT.eigenstates |> evd -> evd.vectors
        for i in eachindex(K)
    )
    ensemble = reduce(hcat, ensemble_gen)

    return QKRLocalizedDist(ensemble)
end


export TFIMDist, gen_tfim_hamiltonian

"""
    TFIMDist <: AbstractDist

Represents a distribution of Transverse Field Ising Model (TFIM) states.
"""
@dist_struct TFIMDist

@doc raw"""
    gen_tfim_hamiltonian(; n_qubits::Int64, g::Float64)::AbstractQuantumObject{Operator}

Construct the 1D Transverse Field Ising Model (TFIM) Hamiltonian with open boundary
conditions:

```math
H_{\text{TFIM}} = -\sum_{i=1}^{n-1} Z_i Z_{i+1} - g \sum_{i=1}^{n} X_i
```

# Arguments
- `n_qubits::Int64`: Number of spins (qubits) in the chain.
- `g::Float64`: Transverse magnetic field coupling strength.

# Returns
- `AbstractQuantumObject{Operator}`: The ``2^{\text{n\_qubits}} \times 2^{\text{n\_qubits}}`` TFIM Hamiltonian operator.
"""
function gen_tfim_hamiltonian(;
    n_qubits::Int64,
    g::Float64,
)::AbstractQuantumObject{Operator}
    H = QT.Qobj(
        zeros(ComplexF64, (2^n_qubits, 2^n_qubits));
        dims=Tuple(fill(2, n_qubits)),
    )

    partial_term_1 = vcat(
        [QT.sigmaz(), QT.sigmaz()],
        fill(QT.eye(2), n_qubits - 2),
    )
    partial_term_2 = vcat(
        [QT.sigmax()],
        fill(QT.eye(2), n_qubits - 1),
    )

    # Shift two-site ZZ and single-site X operators across the chain (open boundaries)
    for i in 0:(n_qubits-2)
        H -= reduce(QT.kron, circshift(partial_term_1, i))
    end
    for i in 0:(n_qubits-1)
        H -= g * reduce(QT.kron, circshift(partial_term_2, i))
    end

    return H
end

"""
    TFIMDist(; n_qubits::Int64, g::Vector{Float64})

Construct a `TFIMDist` using each value of coupling constant `g`.
"""
function TFIMDist(;
    n_qubits::Int64,
    g::Vector{Float64},
)
    n_qubits < 2 &&
        throw(DomainError("TFIM distribution is defined only for more than 2 qubits."))

    ensemble = zeros(ComplexF64, (2^n_qubits, length(g)))

    for (i, gᵢ) in enumerate(g)
        H = gen_tfim_hamiltonian(; n_qubits=n_qubits, g=gᵢ)
        # Extract the lowest-energy eigenstate (ground state)
        ensemble[:, i] = QT.eigenstates(H).vectors[:, 1]
    end

    return TFIMDist(ensemble)
end


export HaarDist

"""
    HaarDist <: AbstractDist

Represents a Haar random distribution of states.
"""
@dist_struct HaarDist

"""
    HaarDist(; n_qubits::Int64, n_samples::Int64)

Construct a `HaarDist` with `n_qubits` having `n_samples`.
"""
function HaarDist(;
    n_qubits::Int64,
    n_samples::Int64,
)
    # Complex Gaussian entries normalized to unit norm yield Haar-random pure states
    ensemble = randn(RNG, ComplexF64, (2^n_qubits, n_samples))

    return HaarDist(ensemble)
end
