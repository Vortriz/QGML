"""
    QGML

Quantum Generative Machine Learning (QGML) module for learning and sampling from
distributions of pure quantum states using parameterized quantum circuits.

Implements Quantum Direct Transport (QuDT), Quantum Denoising Diffusion Probabilistic
Models (QuDDPM), and Sequential Quantum Direct Transport (S-QuDT) with fidelity-kernel
Maximum Mean Discrepancy (MMD) and 1-Wasserstein distance objectives.
"""
module QGML

using Random
using LinearAlgebra
using Statistics

using Yao
import Zygote
import Optimisers

using Combinatorics: combinations
using Bessels: besselj
using StatsBase

using LaTeXStrings
using CairoMakie
using QuantumToolbox:
    QuantumToolbox as QT,
    AbstractQuantumObject, Operator

using ProgressLogging: @progress
using PlutoSerialization


"""
    RNG

Module-wide deterministic `Xoshiro` random number generator.
"""
const RNG = Xoshiro(6868)

# Order is important
include("types.jl")
include("distributions.jl")
include("trajectory.jl")
include("measurement.jl")
include("arch.jl")
include("ansatz.jl")
include("losses.jl")
include("utils.jl")
include("plotting.jl")
include("model.jl")
include("save.jl")

end
