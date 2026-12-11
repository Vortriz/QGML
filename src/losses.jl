export mmd_distance

# Maximum Mean Discrepancy (MMD)
@doc raw"""
    mmd_distance(ensemble1::BatchState, ensemble2::BatchState) -> Float64

Compute the squared empirical Maximum Mean Discrepancy (MMD) between two ensembles of pure
quantum states using the fidelity kernel ``k(|\phi\rangle, |\psi\rangle) = |\langle\phi|\psi\rangle|^2``:

```math
\mathcal{D}_{\text{MMD}, F}^2(\mathcal{S}_1, \mathcal{S}_2)
= \bar{F}(\mathcal{S}_1, \mathcal{S}_1) + \bar{F}(\mathcal{S}_2, \mathcal{S}_2) - 2\bar{F}(\mathcal{S}_1, \mathcal{S}_2),
```

where ``\bar{F}(\mathcal{S}_a, \mathcal{S}_b)`` is the mean pairwise fidelity between the
two ensembles. Internally evaluated via the complementary squared trace-distance terms
``1 - |\langle\phi|\psi\rangle|^2`` (the constant offset cancels).
"""
function mmd_distance(
    ensemble1::BatchState,
    ensemble2::BatchState,
)::Float64

    ensemble1_c = ensemble1'
    ensemble2_c = ensemble2'

    r11 = 1.0 - mean(abs2.(ensemble1_c * ensemble1))
    r22 = 1.0 - mean(abs2.(ensemble2_c * ensemble2))
    r12 = 1.0 - mean(abs2.(ensemble1_c * ensemble2))

    return 2.0 * r12 - r11 - r22
end


export optimal_transport_plan

# Based on https://github.com/xieyujia/IPOT/blob/master/ipot.py
@doc raw"""
    optimal_transport_plan(C::Matrix{Float64}; β::Float64=0.05, max_iter::Int=500, L::Int=3) -> Matrix{Float64}

Compute an approximate optimal transport plan ``\Gamma^\ast`` with uniform marginals for
the pairwise cost matrix `C` using the Inexact Proximal Point method for Optimal Transport
(IPOT).

# Arguments
- `C::Matrix{Float64}`: Pairwise transport cost matrix of size ``(N_1, N_2)``.
- `β::Float64=0.05`: Proximal regularization step size controlling smoothness of the
  Gibbs kernel ``K = \exp(-C / \beta)``.
- `max_iter::Int=500`: Number of outer proximal point iterations.
- `L::Int=3`: Number of inner Sinkhorn-Knopp scaling iterations per outer step.
"""
function optimal_transport_plan(
    C::Matrix{Float64};
    β::Float64=0.05,
    max_iter::Int=500,
    L::Int=3,
)::Matrix{Float64}
    N1, N2 = size(C)

    # Uniform source and target marginal weights
    a1 = fill(1.0 / N1, N1)
    a2 = fill(1.0 / N2, N2)

    P = fill(1.0 / (N1 * N2), N1, N2)
    K = @. exp(-C / β)
    Q = similar(P)

    u = ones(Float64, N1)
    v = ones(Float64, N2)

    Qv_buffer = similar(u)
    QTu_buffer = similar(v)

    for _ in 1:max_iter
        # Proximal point step: weight Gibbs kernel by previous transport plan
        @. Q = K * P
        # Inner Sinkhorn-Knopp scaling to project onto the marginal constraints
        for _ in 1:L
            mul!(Qv_buffer, Q, v)
            @. u = a1 / (Qv_buffer + 1e-300)

            mul!(QTu_buffer, Q', u)
            @. v = a2 / (QTu_buffer + 1e-300)
        end
        @. P = u * Q * v'
    end

    return P
end


export wasserstein_distance

# Wasserstein (IPOT)
@doc raw"""
    wasserstein_distance(ensemble1::BatchState, ensemble2::BatchState; β::Float64=0.05, max_iter::Int=500, L::Int=3) -> Float64

Compute the discrete 1-Wasserstein distance between two ensembles of pure quantum states:

```math
W_1(\mathcal{S}_1, \mathcal{S}_2) = \min_{\Gamma} \langle \Gamma, C \rangle,
```

where the ground transport cost is the squared trace distance
``C_{ij} = 1 - |\langle\phi_i|\psi_j\rangle|^2`` and the transport plan ``\Gamma`` is
approximated via [`optimal_transport_plan`](@ref).

# Arguments
- `ensemble1::BatchState`: First state ensemble of shape ``(2^n, N_1)``.
- `ensemble2::BatchState`: Second state ensemble of shape ``(2^n, N_2)``.
- `β::Float64=0.05`: IPOT proximal regularization step size.
- `max_iter::Int=500`: Number of outer IPOT iterations.
- `L::Int=3`: Number of inner Sinkhorn-Knopp iterations per outer step.
"""
function wasserstein_distance(
    ensemble1::BatchState,
    ensemble2::BatchState;
    β::Float64=0.05,
    max_iter::Int=500,
    L::Int=3,
)::Float64

    C = 1.0 .- abs2.(ensemble1' * ensemble2)
    P = optimal_transport_plan(C; β, max_iter, L)

    return sum(P .* C)
end
