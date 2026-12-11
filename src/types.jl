export Register, BatchState, State

"""
    Register{MT <: AbstractMatrix{ComplexF64}}

Type alias for Yao's `BatchedArrayReg` for qubits.
"""
const Register{MT <: AbstractMatrix{ComplexF64}} = BatchedArrayReg{2, ComplexF64, MT}

"""
    BatchState

Type alias for Matrix representation of a batch of quantum states.
"""
const BatchState = AbstractMatrix{ComplexF64}

"""
    State

Type alias for Vector representation of quantum state.
"""
const State = AbstractVector{ComplexF64}

# Yao's BatchedArrayReg stores the batch dimension contiguously via transposed storage;
# Matrix{ComplexF64} needs transpose_storage, whereas Transpose is already transposed.
Base.convert(::Type{Register}, x::Matrix{ComplexF64}) =
    x |> BatchedArrayReg |> transpose_storage |> normalize!
Base.convert(::Type{Register}, x::LinearAlgebra.Transpose{ComplexF64, Matrix{ComplexF64}}) =
    x |> BatchedArrayReg |> normalize!


export AbstractParams

"""
    AbstractParams <: AbstractVector{<:AbstractFloat}

Abstract type for initialization parameters of the model.
"""
abstract type AbstractParams <: AbstractVector{Float64} end

# Forward AbstractVector indexing and size to the underlying parameter array
Base.getindex(p::AbstractParams, xs...) = Base.getindex(p.params, xs...)
Base.size(p::AbstractParams) = Base.size(p.params)


export AbstractTrajectory, AbstractDist

"""
    AbstractDist

Abstract type for distribution of an ensemble of quantum states.
"""
abstract type AbstractDist end

"""
    AbstractTrajectory <: AbstractVector{AbstractDist}

Abstract type tracking the stepwise evolution of a distribution of quantum states.
"""
abstract type AbstractTrajectory <: AbstractVector{AbstractDist} end

# Forward AbstractVector indexing and size to the underlying trajectory steps
Base.getindex(traj::AbstractTrajectory, xs...) = Base.getindex(traj.steps, xs...)
Base.size(traj::AbstractTrajectory) = Base.size(traj.steps)
