module NumenomicsMCMCChainsExt

using MCMCChains
using Numenomics

"""
    Numenomics.to_chains(fit::Numenomics.NumFit) -> MCMCChains.Chains

Convert a [`Numenomics.NumFit`](@ref) into an `MCMCChains.Chains` object with axis
layout `(draws_per_chain, n_params, chains)` and preserved parameter names and metadata.
"""
function Numenomics.to_chains(fit::Numenomics.NumFit)::MCMCChains.Chains
    n_draws = fit.draws_per_chain
    n_chains = fit.chains
    n_params = length(fit.param_names)

    # MCMCChains expects `[n_draws, n_params, n_chains]`.
    arr = Array{Float64, 3}(undef, n_draws, n_params, n_chains)
    src = fit.draws_array # `[n_draws, n_chains, n_params]`
    @inbounds for c in 1:n_chains, p in 1:n_params, d in 1:n_draws
        arr[d, p, c] = src[d, c, p]
    end

    names = Symbol[Symbol(n) for n in fit.param_names]
    info = (
        model_name = fit.model_name,
        model_hash = fit.model_hash,
        orig_dim = fit.orig_dim,
        reduced_dim = fit.reduced_dim,
        divergences = fit.divergences,
        certificates_verified = fit.certificates_verified,
        warmup = fit.warmup,
    )
    return MCMCChains.Chains(arr, names; info = info)
end

"""
    MCMCChains.Chains(fit::Numenomics.NumFit) -> MCMCChains.Chains

Construct an `MCMCChains.Chains` directly from a [`Numenomics.NumFit`](@ref).
"""
MCMCChains.Chains(fit::Numenomics.NumFit) = Numenomics.to_chains(fit)

end # module NumenomicsMCMCChainsExt
