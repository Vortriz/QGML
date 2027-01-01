export get_centered_amplitudes

"""
    get_centered_amplitudes(ψ::State) -> Vector{Float64}

Compute the probability amplitudes ``|\\psi_i|^2`` of a quantum state `ψ` and
circularly shift them so that the maximum-amplitude component is placed at the
first index (corresponding to ``m = 0`` in FFT-ordered momentum space).
"""
function get_centered_amplitudes(ψ::State)
    dims = length(ψ)
    amplitudes = abs2.(ψ)
    _, idx = findmax(amplitudes)
    # Shift so the peak at `idx` wraps to index 1 (m = 0 in FFT momentum ordering)
    circshift!(amplitudes, dims - idx + 1)

    return amplitudes
end


export magnetization

"""
    magnetization(ψ::State) -> Float64

Compute the expectation value of the absolute magnetization density
``\\sum_s |\\psi_s|^2 \\left|\\frac{1}{n} \\sum_{k=1}^n \\sigma_k^z(s)\\right|``
for an ``n``-qubit state vector `ψ` in the computational basis, returning a value in ``[0, 1]``.
"""
function magnetization(ψ::State)
    n = ψ |> length |> log2 |> Int64
    M = 0
    for (i, ψᵢ) in enumerate(ψ)
        ψᵢ_M = 0
        # Decode basis index (i - 1) into n spin bits (0 -> -1, 1 -> +1)
        for spin in digits(i - 1; base=2, pad=n) |> reverse |> BitVector
            ψᵢ_M += abs2(ψᵢ) * (spin ? 1 : -1)
        end
        ψᵢ_M /= n
        @assert abs(ψᵢ_M) <= 1
        M += abs(ψᵢ_M)
    end

    return M
end

"""
    magnetization(register::Register) -> Vector{Float64}

Compute [`magnetization`](@ref) for each state in a batched `register` (moving
data to CPU if necessary), returning a vector of length `register.nbatch`.
"""
function magnetization(register::Register)
    state = parent(register.state) isa Array ? register.state : (register |> cpu).state
    magnetization_vals = zeros(Float64, register.nbatch)
    for (i, ψ) in state |> eachcol |> enumerate
        magnetization_vals[i] = magnetization(ψ)
    end

    return magnetization_vals
end
