```@meta
CurrentModule = QGML
```

# User Guide

This guide introduces the core concepts, architectures, and workflows implemented in `QGML.jl`.

## Problem Formulation

Given finite samples ``\mathcal{S}_0 = \{ |\psi_i^{(0)}\rangle \}_{i=1}^m`` from a target distribution ``\mathcal{E}_0`` of pure quantum states, the goal is to train a parameterized quantum circuit (PQC) that maps an easily prepared initial distribution (such as an approximate $k$-design ensemble) to ``\mathcal{E}_0``. Training minimizes an ensemble distance ``\mathcal{L}`` between the generated distribution ``\mathcal{E}_{\mathrm{gen}}(\boldsymbol{\theta})`` and the target distribution:

```math
\boldsymbol{\theta}^* = \arg\min_{\boldsymbol{\theta}} \mathcal{L}\bigl(\mathcal{E}_{\mathrm{gen}}(\boldsymbol{\theta}), \mathcal{E}_0\bigr).
```

## Ensemble Distance Metrics

### 1-Wasserstein Distance

The squared 1-Wasserstein distance between two empirical ensembles ``\mathcal{S}_1`` and ``\mathcal{S}_2`` of sizes ``n_1`` and ``n_2`` is defined via an optimal transport plan ``\Gamma``:

```math
W_1(\mathcal{S}_1, \mathcal{S}_2) = \min_{\Gamma} \langle \Gamma, C \rangle,
```

subject to uniform marginal constraints ``\Gamma \mathbf{1}_{n_2} = \frac{1}{n_1}\mathbf{1}_{n_1}``, ``\Gamma^T \mathbf{1}_{n_1} = \frac{1}{n_2}\mathbf{1}_{n_2}``, and ``\Gamma_{ij} \ge 0``. The transport cost matrix uses the squared trace distance between pure states:

```math
C_{ij} = 1 - |\langle \phi_i | \psi_j \rangle|^2.
```

In `QGML.jl`, [`optimal_transport_plan`](@ref) solves this problem using the Inexact Proximal point method for Optimal Transport (IPOT), and [`wasserstein_distance`](@ref) returns the resulting transport cost. During gradient-based training in [`train`](@ref), the optimal plan ``\Gamma^*`` is treated as constant with respect to the circuit parameters via `Zygote.ignore()`, applying the envelope theorem so automatic differentiation only differentiates through the cost matrix ``C(\boldsymbol{\theta})``.

### Fidelity-Kernel MMD

[`mmd_distance`](@ref) computes the squared empirical Maximum Mean Discrepancy using the pure-state fidelity kernel ``k(|\phi\rangle, |\psi\rangle) = |\langle \phi | \psi \rangle|^2``:

```math
\mathcal{D}_{\mathrm{MMD,F}}^2(\mathcal{S}_1, \mathcal{S}_2) = \bar{F}(\mathcal{S}_1, \mathcal{S}_1) + \bar{F}(\mathcal{S}_2, \mathcal{S}_2) - 2\bar{F}(\mathcal{S}_1, \mathcal{S}_2).
```

## Generative Architectures

`QGML.jl` supports three generative architectures through the choice of trajectory and `T = length(epoch_schedule)` in [`TrainConfig`](@ref):

- **QuDT (`Direct` with `T = 1`)**: Learns a single-step map from `initial_dist` to `target_dist`.
- **S-QuDT (`Direct` with `T > 1`)**: Sequential Quantum Direct Transport chains `T` parameterized circuits sequentially, optimizing every step directly against `target_dist` without requiring a forward scrambling process.
- **QuDDPM (`Diffusion`)**: Constructs a `T`-step forward scrambling trajectory using [`scramble_circuit`](@ref) (single-qubit Euler rotations followed by all-to-all ``R_{ZZ}`` gates) toward an approximate [`HaarDist`](@ref) distribution, and trains `T` reverse circuits to invert each scrambling step locally.

## Circuit Ansatzes & Measurements

At each step, `n_ancilla` qubits initialized in ``|0\rangle^{\otimes n_{\mathrm{ancilla}}}`` are appended to the `n_data` data qubits, evolved under a PQC, and measured out to realize a contractive map on the data register:

- [`HEA`](@ref): Hardware-Efficient Ansatz with single-qubit ``R_X``, ``R_Y`` rotations and nearest-neighbor ``CZ`` entanglers.
- [`EHA`](@ref): Entanglement-Variational Hardware-Efficient Ansatz with single-qubit ``R_Z R_Y R_Z`` rotations and trainable two-qubit ``XX``, ``YY``, ``ZZ`` entangling blocks.
- [`Normal`](@ref) and [`Alternate`](@ref): Ancilla measurement strategies specifying which qubit indices carry the ancilla register.
- [`IdentityParams`](@ref) and [`RandParams`](@ref): Parameter initialization strategies. `IdentityParams` pairs mirrored subblocks (`n_layers::Vector{Int64}`) so the circuit initializes near the identity.

## Quantum State Distributions

- [`ClusteredDist`](@ref): Pure states perturbed around a random state vector.
- [`CircleDist`](@ref): 1-qubit states lying on a great circle in the X-Z plane of the Bloch sphere.
- [`QKRLocalizedDist`](@ref): Dynamically localized eigenstates of the Quantum Kicked Rotor Floquet operator ([`gen_qkr_operator`](@ref)).
- [`TFIMDist`](@ref): Ground states of the 1D Transverse-Field Ising Model Hamiltonian ([`gen_tfim_hamiltonian`](@ref)) across coupling strengths `g`.
- [`HaarDist`](@ref): Haar-random pure states.
- [`ArbitraryDist`](@ref): Wrapper for custom state ensembles or registers.

## Visualization, Serialization, and Extensions

- **Plotting**: [`plot_loss_history`](@ref), [`plot_bloch`](@ref), and `QGML.plot` visualize training convergence, Bloch-sphere trajectories, QKR localization profiles, and TFIM magnetization distributions.
- **Saving**: [`save`](@ref) serializes trained models, parameters, and `CairoMakie.Figure` plots.
- **CUDA Extension**: Loading `CUDA` enables `CUDA.cu(dist)` for `AbstractDist` and GPU-accelerated `optimal_transport_plan`.
- **TensorBoardLogger Extension**: Loading `TensorBoardLogger` enables `QGML.log_hyperparams` and `QGML.log_optim` for logging experiment configurations.
