```@meta
CurrentModule = QGML
```

# QGML.jl

**QGML.jl** is a Julia package for **Quantum Generative Machine Learning** focused on learning and sampling from ensembles of pure quantum states using parameterized quantum circuits (PQCs).

It implements state-vector simulation (via [Yao.jl](https://github.com/QuantumBFS/Yao.jl)), automatic differentiation (via [Zygote.jl](https://github.com/FluxML/Zygote.jl) and [Optimisers.jl](https://github.com/FluxML/Optimisers.jl)), and optional GPU (`CUDA.jl`) and logging (`TensorBoardLogger.jl`) extensions.

## Features

- **Generative Architectures**:
  - **Quantum Direct Transport (QuDT)**: Single-step direct transport (`Direct` trajectory with `T = 1`).
  - **Sequential Quantum Direct Transport (S-QuDT)**: Multi-step sequential transport optimized directly against the target distribution (`Direct` trajectory with `T > 1`).
  - **Quantum Denoising Diffusion Probabilistic Model (QuDDPM)**: Multi-step forward scrambling (`Diffusion` trajectory) paired with step-by-step reverse denoising circuits.
- **Circuit Ansatzes & Measurements**:
  - Hardware-Efficient Ansatz (`HEA`) and Entanglement-Variational Hardware-Efficient Ansatz (`EHA`).
  - Projective ancilla measurement schemes (`Normal` and `Alternate`) for contractive quantum maps.
- **Ensemble Distance Metrics**:
  - Squared 1-Wasserstein distance (`wasserstein_distance`) computed via the Inexact Proximal point method for Optimal Transport (IPOT, `optimal_transport_plan`), differentiated via the envelope theorem.
  - Fidelity-kernel Maximum Mean Discrepancy (`mmd_distance`).
- **Quantum State Distributions**:
  - Built-in support for `HaarDist`, `ClusteredDist`, `CircleDist`, `QKRLocalizedDist`, `TFIMDist`, and `ArbitraryDist`.
- **Visualization & Serialization**:
  - Bloch sphere, QKR amplitude, TFIM magnetization, and training loss plots using `CairoMakie.jl` and `QuantumToolbox.jl`.
  - Model, parameter, and figure serialization (`save`).

## Quick Start

Below is a minimal example training an S-QuDT model to generate a 1-qubit clustered state ensemble starting from a Haar-random ensemble:

```julia
using QGML
import Optimisers

# 1. Define initial and target ensembles
n_qubits = 1
n_samples = 500
initial_dist = HaarDist(; n_qubits=n_qubits, n_samples=n_samples)
target_dist = ClusteredDist(; n_qubits=n_qubits, n_samples=n_samples, spread=0.05)

# 2. Construct a direct trajectory and training configuration (T = 4 steps)
traj = Direct(; initial_dist=initial_dist, target_dist=target_dist)
config = TrainConfig(traj; batch_size=100, epoch_schedule=[100, 100, 100, 100])

# 3. Build the parameterized quantum circuit ansatz
ansatz = HEA(;
    n_data=n_qubits,
    n_ancilla=1,
    n_layers=4,
    measurement=Normal(),
)

# 4. Initialize parameters and train with Adam
init_params = RandParams(ansatz, config.T)
loss_history, trained_params = train(
    ansatz,
    config;
    params=init_params.params,
    optimizer=Optimisers.Adam(0.05),
)

# 5. Generate new samples from a fresh Haar-random ensemble
test_dist = HaarDist(; n_qubits=n_qubits, n_samples=500)
gen_traj = inference(ansatz, config, test_dist, trained_params)
```

## Building the Documentation

To build these docs locally with `Documenter.jl` available in your Julia environment:

```bash
julia --project=docs docs/make.jl
```
