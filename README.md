# QGML.jl

**QGML.jl** is a Julia module for Quantum Generative Machine Learning focused on learning and sampling from ensembles of pure quantum states using parameterized quantum circuits (PQCs).

**Documentation**: https://vortriz.github.io/QGML/

## Features

- **Generative Architectures**:
  - **QuDT** (`Direct` with `T = 1`): Single-step quantum direct transport.
  - **S-QuDT** (`Direct` with `T > 1`): Sequential quantum direct transport optimized directly against the target distribution.
  - **QuDDPM** (`Diffusion`): Quantum denoising diffusion probabilistic model with forward scrambling and step-by-step reverse denoising.
- **Ansatzes & Measurements**: Hardware-Efficient Ansatz (`HEA`), Entanglement-Variational Hardware-Efficient Ansatz (`EHA`), and projective ancilla measurements (`Normal`, `Alternate`).
- **Ensemble Distance Metrics**: Squared 1-Wasserstein distance (`wasserstein_distance` via IPOT `optimal_transport_plan` and envelope-theorem gradients) and fidelity-kernel MMD (`mmd_distance`).
- **Distributions & Visualization**: Built-in ensembles (`HaarDist`, `ClusteredDist`, `CircleDist`, `QKRLocalizedDist`, `TFIMDist`, `ArbitraryDist`), `CairoMakie` plotting, and optional `CUDA` and `TensorBoardLogger` extensions.

## Usage

Activate the project environment:

```bash
julia --project=.
```

```julia
using QGML
import Optimisers

initial_dist = HaarDist(; n_qubits=1, n_samples=500)
target_dist  = ClusteredDist(; n_qubits=1, n_samples=500, spread=0.05)

traj   = Direct(; initial_dist=initial_dist, target_dist=target_dist)
config = TrainConfig(traj; batch_size=100, epoch_schedule=[100, 100, 100, 100])

ansatz      = HEA(; n_data=1, n_ancilla=1, n_layers=4, measurement=Normal())
init_params = RandParams(ansatz, config.T)

loss_history, trained_params = train(
    ansatz,
    config;
    params=init_params.params,
    optimizer=Optimisers.Adam(0.05),
)
```

## Documentation

Build the documentation locally:

```bash
julia --project=docs docs/make.jl
```

---

Copyright 2026 Rishi Vora

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
