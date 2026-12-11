export AbstractAnsatz, HEA, EHA

"""
    AbstractAnsatz

Abstract supertype for parameterized quantum circuit (PQC) ansatz architectures.
"""
abstract type AbstractAnsatz end

# Generates an AbstractAnsatz subtype with validated qubit/layer counts and an
# automatically constructed Yao circuit block.
macro ansatz(name)
    return quote
        struct $name{M <: AbstractMeasurement} <: AbstractAnsatz
            n_data::Int64
            n_ancilla::Int64
            n_qubits::Int64
            n_layers::Union{Int64, Vector{Int64}}
            n_params::Int64
            circuit::ChainBlock{2}
            measurement::M

            function $name(;
                n_data::Int64,
                n_ancilla::Int64,
                n_layers::Union{Int64, Vector{Int64}},
                measurement::M,
            ) where {M <: AbstractMeasurement}
                n_data <= 0 && throw(
                    DomainError(
                        n_data,
                        "Number of data qubits should be a positive integer",
                    ),
                )
                n_ancilla <= 0 && throw(
                    DomainError(
                        n_ancilla,
                        "Number of ancilla qubits should be a positive integer",
                    ),
                )
                n_qubits = n_data + n_ancilla

                if n_layers isa Int64
                    n_layers <= 0 && throw(
                        DomainError(
                            n_layers,
                            "Number of layers should be a positive integer",
                        ),
                    )
                elseif n_layers isa Vector{Int64}
                    any(i -> i <= 1, n_layers) && throw(
                        DomainError(
                            n_layers,
                            "Number of layers for each subblock should be a positive even integer >= 4",
                        ),
                    )
                end

                circuit = ansatz($name{typeof(measurement)}, n_qubits, n_layers)
                n_params = nparameters(circuit)

                return new{M}(
                    n_data,
                    n_ancilla,
                    n_qubits,
                    n_layers,
                    n_params,
                    circuit,
                    measurement,
                )
            end
        end
    end |> esc
end

@doc raw"""
    HEA{M <: AbstractMeasurement} <: AbstractAnsatz
    HEA(; n_data::Int64, n_ancilla::Int64, n_layers::Union{Int64, Vector{Int64}}, measurement::M)

Hardware-Efficient Ansatz (HEA) parameterized quantum circuit.

Each layer applies trainable single-qubit ``R_X`` and ``R_Y`` rotations on every qubit
followed by nearest-neighbor controlled-``Z`` (`CZ`) entangling gates.

# Fields
- `n_data::Int64`: Number of data qubits.
- `n_ancilla::Int64`: Number of ancilla qubits measured out at the end of the circuit.
- `n_qubits::Int64`: Total number of qubits (`n_data + n_ancilla`).
- `n_layers::Union{Int64, Vector{Int64}}`: Layer count, or subblock layer counts for
  identity-block initialization.
- `n_params::Int64`: Total number of trainable circuit parameters.
- `circuit::ChainBlock{2}`: Compiled Yao circuit block.
- `measurement::M`: Ancilla measurement strategy (`Normal` or `Alternate`).
"""
@ansatz HEA

@doc raw"""
    EHA{M <: AbstractMeasurement} <: AbstractAnsatz
    EHA(; n_data::Int64, n_ancilla::Int64, n_layers::Union{Int64, Vector{Int64}}, measurement::M)

Entanglement-variational Hardware-efficient Ansatz (EHA) parameterized quantum circuit.

Each layer applies trainable single-qubit Euler rotations (``R_Z - R_Y - R_Z``) on every
qubit followed by learnable two-qubit entangling blocks ``U_{\text{ent}}`` (parameterized
``XX``, ``YY``, and ``ZZ`` interactions) on adjacent qubit pairs.

# Fields
- `n_data::Int64`: Number of data qubits.
- `n_ancilla::Int64`: Number of ancilla qubits measured out at the end of the circuit.
- `n_qubits::Int64`: Total number of qubits (`n_data + n_ancilla`).
- `n_layers::Union{Int64, Vector{Int64}}`: Layer count, or subblock layer counts for
  identity-block initialization.
- `n_params::Int64`: Total number of trainable circuit parameters.
- `circuit::ChainBlock{2}`: Compiled Yao circuit block.
- `measurement::M`: Ancilla measurement strategy (`Normal` or `Alternate`).
"""
@ansatz EHA


export TrainConfig

"""
    TrainConfig{TT <: AbstractTrajectory}

Configuration for sequential training of a quantum generative model along a trajectory
of type `TT`.

# Fields

  - `dataset_size::Int64`: Number of state samples in the target distribution.
  - `batch_size::Int64`: Minibatch size sampled per training epoch.
  - `T::Int64`: Number of sequential circuit steps (`length(epoch_schedule)`).
  - `trajectory::TT`: Training trajectory (`Direct` for QuDT/S-QuDT or `Diffusion` for QuDDPM).
  - `epoch_schedule::Vector{Int64}`: Number of training epochs at each step `1:T`.
"""
struct TrainConfig{TT <: AbstractTrajectory}
    dataset_size::Int64
    batch_size::Int64
    T::Int64
    trajectory::TT
    epoch_schedule::Vector{Int64}
end

"""
    TrainConfig(trajectory::Direct; batch_size::Int64, epoch_schedule::Vector{Int64}) -> TrainConfig{Direct}

Construct a `TrainConfig` for direct-transport architectures (QuDT when
`length(epoch_schedule) == 1`, or Sequential QuDT when `length(epoch_schedule) > 1`),
where every step optimizes directly against the final target distribution.
"""
function TrainConfig(
    trajectory::Direct;
    batch_size::Int64,
    epoch_schedule::Vector{Int64},
)
    T = length(epoch_schedule)
    dataset_size = trajectory[end].register.nbatch

    return TrainConfig{Direct}(
        dataset_size,
        batch_size,
        T,
        trajectory,
        epoch_schedule,
    )
end

"""
    TrainConfig(trajectory::Diffusion; batch_size::Int64, epoch_schedule::Vector{Int64}) -> TrainConfig{Diffusion}

Construct a `TrainConfig` for Quantum Denoising Diffusion Probabilistic Models (QuDDPM),
where `trajectory` must contain `length(epoch_schedule) + 1` steps and step `t` is
trained to denoise `trajectory[t]` toward `trajectory[t + 1]`.
"""
function TrainConfig(
    trajectory::Diffusion;
    batch_size::Int64,
    epoch_schedule::Vector{Int64},
)
    T = length(epoch_schedule)
    length(trajectory.steps) != T + 1 && throw(
        DomainError(
            length(trajectory.steps),
            "Diffusion trajectory must have length(epoch_schedule)+1 steps",
        ),
    )

    dataset_size = trajectory[end].register.nbatch

    return TrainConfig{Diffusion}(
        dataset_size,
        batch_size,
        T,
        trajectory,
        epoch_schedule,
    )
end
