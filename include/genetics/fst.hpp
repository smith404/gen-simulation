// =============================================================================
// fst.hpp — Population differentiation (Fst) and related statistics.
//
// Implements several Fst estimators for measuring genetic differentiation
// between subpopulations (demes):
//
//   - Nei's Gst            (Nei 1973, extended to multiple alleles)
//   - Hudson's Fst         (Hudson, Slatkin, Maddison 1992)
//
// All estimators work with DemeAssignment (from migration.hpp) to partition
// individuals within a single Population into subpopulations.
//
// Also provides:
//   - Per-site Fst
//   - Genome-wide Fst (ratio of averages, so sites without variation do not
//     dilute it)
//   - Pairwise Fst matrix between all deme pairs
// =============================================================================
#pragma once

#include "concepts.hpp"
#include "migration.hpp"
#include "statistics.hpp"
#include "types.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

namespace gensim {

// ── Per-site allele frequencies per deme ─────────────────────────────────────

namespace detail {

using AlleleFreqs = std::vector<std::pair<AlleleID, double>>;

/// Entry for `allele`, added with value 0 if missing.  Linear search: sites
/// rarely carry more than a few alleles.
inline double& freq_entry(AlleleFreqs& freqs, AlleleID allele) {
    for (auto& [a, p] : freqs)
        if (a == allele) return p;
    return freqs.emplace_back(allele, 0.0).second;
}

/// Allele frequencies at a single site for a subset of individuals.
template <typename Storage>
requires ElementAccessStorage<Storage>
[[nodiscard]] AlleleFreqs
deme_allele_freqs(const Storage& storage, SiteIndex site,
                   const std::vector<std::size_t>& members)
{
    AlleleFreqs freqs;
    for (auto ind : members) {
        freq_entry(freqs, storage.get(2 * ind,     site)) += 1.0;
        freq_entry(freqs, storage.get(2 * ind + 1, site)) += 1.0;
    }
    for (auto& [a, p] : freqs) p /= 2.0 * static_cast<double>(members.size());
    return freqs;
}

/// Probability that two draws with replacement carry different alleles.
[[nodiscard]] inline double heterozygosity(const AlleleFreqs& freqs) {
    double h = 1.0;
    for (auto& [a, p] : freqs) h -= p * p;
    return h;
}

struct NeiComponents    { double Hs = 0.0, Ht = 0.0; };
struct HudsonComponents { double within = 0.0, between = 0.0; };

template <typename Storage>
[[nodiscard]] NeiComponents nei_components(const Storage& storage, SiteIndex site,
                                           const DemeAssignment& demes)
{
    NeiComponents c;
    std::size_t total_n = 0;
    AlleleFreqs pooled;
    for (std::size_t d = 0; d < demes.num_demes(); ++d) {
        const auto& members = demes.individuals_in(static_cast<DemeID>(d));
        if (members.empty()) continue;

        const auto   freqs  = deme_allele_freqs(storage, site, members);
        const double weight = static_cast<double>(members.size());
        c.Hs    += heterozygosity(freqs) * weight;
        total_n += members.size();
        for (auto& [a, p] : freqs) freq_entry(pooled, a) += p * weight;
    }
    if (total_n == 0) return {};
    for (auto& [a, p] : pooled) p /= static_cast<double>(total_n);
    c.Hs /= static_cast<double>(total_n);
    c.Ht  = heterozygosity(pooled);
    return c;
}

/// Chance that two haplotypes differ, for pairs within a deme (mean of the two
/// demes) and pairs with one haplotype from each deme.
template <typename Storage>
[[nodiscard]] HudsonComponents
hudson_components(const Storage& storage, SiteIndex site,
                  const std::vector<std::size_t>& deme_a,
                  const std::vector<std::size_t>& deme_b)
{
    if (deme_a.empty() || deme_b.empty()) return {};
    const auto fa = deme_allele_freqs(storage, site, deme_a);
    const auto fb = deme_allele_freqs(storage, site, deme_b);

    auto unbiased = [](const AlleleFreqs& f, std::size_t individuals) {
        const double n = 2.0 * static_cast<double>(individuals);
        return heterozygosity(f) * n / (n - 1.0);
    };
    HudsonComponents c;
    c.within  = (unbiased(fa, deme_a.size()) + unbiased(fb, deme_b.size())) / 2.0;
    c.between = 1.0;
    for (auto& [a, pa] : fa)
        for (auto& [b, pb] : fb)
            if (a == b) c.between -= pa * pb;
    return c;
}

}  // namespace detail

// ── Nei's Gst (per-site) ────────────────────────────────────────────────────
/// Gst = 1 - Hs/Ht
/// Hs = mean within-subpopulation heterozygosity
/// Ht = total (pooled) heterozygosity
/// Returns 0 at a site without variation, where Gst is undefined.

template <typename Storage>
requires ElementAccessStorage<Storage>
[[nodiscard]] double nei_gst_site(const Storage& storage,
                                    SiteIndex site,
                                    const DemeAssignment& demes)
{
    const auto c = detail::nei_components(storage, site, demes);
    return (c.Ht > 1e-12) ? 1.0 - c.Hs / c.Ht : 0.0;
}

// ── Genome-wide Nei's Gst ───────────────────────────────────────────────────
/// 1 - sum(Hs) / sum(Ht) over sites (Nei 1973), not the mean of per-site values:
/// sites without variation carry no information and must not count as 0.

template <typename Storage>
requires ElementAccessStorage<Storage>
[[nodiscard]] double nei_gst(const Storage& storage,
                               const DemeAssignment& demes)
{
    double Hs = 0.0, Ht = 0.0;
    for (SiteIndex s = 0; s < storage.num_sites(); ++s) {
        const auto c = detail::nei_components(storage, s, demes);
        Hs += c.Hs;
        Ht += c.Ht;
    }
    return (Ht > 1e-12) ? 1.0 - Hs / Ht : 0.0;
}

// ── Hudson's Fst (pairwise, two demes) ──────────────────────────────────────
/// Fst = 1 - (pi_within / pi_between)
/// Different derived alleles count as different, so two demes fixed for
/// different mutations have Fst = 1.  Returns 0 where pi_between is 0.

template <typename Storage>
requires ElementAccessStorage<Storage>
[[nodiscard]] double hudson_fst_site(const Storage& storage,
                                       SiteIndex site,
                                       const std::vector<std::size_t>& deme_a,
                                       const std::vector<std::size_t>& deme_b)
{
    const auto c = detail::hudson_components(storage, site, deme_a, deme_b);
    return (c.between > 1e-12) ? 1.0 - c.within / c.between : 0.0;
}

/// Genome-wide Hudson's Fst between two demes (ratio of averages).
template <typename Storage>
requires ElementAccessStorage<Storage>
[[nodiscard]] double hudson_fst(const Storage& storage,
                                  const std::vector<std::size_t>& deme_a,
                                  const std::vector<std::size_t>& deme_b)
{
    double within = 0.0, between = 0.0;
    for (SiteIndex s = 0; s < storage.num_sites(); ++s) {
        const auto c = detail::hudson_components(storage, s, deme_a, deme_b);
        within  += c.within;
        between += c.between;
    }
    return (between > 1e-12) ? 1.0 - within / between : 0.0;
}

// ── Pairwise Fst matrix ─────────────────────────────────────────────────────
/// Compute Hudson's genome-wide Fst for all pairs of demes.
/// Returns a D×D symmetric matrix (diagonal = 0).

template <typename Storage>
requires ElementAccessStorage<Storage>
[[nodiscard]] std::vector<std::vector<double>>
pairwise_fst_matrix(const Storage& storage, const DemeAssignment& demes)
{
    const std::size_t D = demes.num_demes();
    std::vector<std::vector<double>> mat(D, std::vector<double>(D, 0.0));

    for (std::size_t i = 0; i < D; ++i) {
        const auto& mem_i = demes.individuals_in(static_cast<DemeID>(i));
        for (std::size_t j = i + 1; j < D; ++j) {
            const auto& mem_j = demes.individuals_in(static_cast<DemeID>(j));
            double fst = hudson_fst(storage, mem_i, mem_j);
            mat[i][j] = fst;
            mat[j][i] = fst;
        }
    }
    return mat;
}

// ── Inbreeding coefficient (Fis) ────────────────────────────────────────────
/// F = 1 - Ho/He, with both summed over sites.
///   Ho = observed heterozygous sites
///   He = heterozygosity expected under random mating, from the allele
///        frequencies of the whole population (with the 2N/(2N-1) correction)
///
/// About 0 under random mating, 1 if fully inbred, negative with an excess of
/// heterozygotes.  Returns 0 if the population has no variation.  If the
/// population is divided into demes, differences between them also raise F.

namespace detail {

/// Expected number of heterozygous sites per individual.
template <typename Storage>
[[nodiscard]] double expected_het_sites(const Storage& storage) {
    return compute_pi(storage);   // same quantity: two random haplotypes
}

template <typename Storage>
[[nodiscard]] double observed_het_sites(const Storage& storage, std::size_t ind) {
    std::size_t het = 0;
    for (SiteIndex s = 0; s < storage.num_sites(); ++s)
        het += storage.get(2 * ind, s) != storage.get(2 * ind + 1, s);
    return static_cast<double>(het);
}

}  // namespace detail

/// Inbreeding coefficient of one individual.
template <typename Storage>
requires ElementAccessStorage<Storage>
[[nodiscard]] double individual_fis(const Storage& storage,
                                      std::size_t individual)
{
    const double He = detail::expected_het_sites(storage);
    return (He > 1e-12) ? 1.0 - detail::observed_het_sites(storage, individual) / He
                        : 0.0;
}

/// Mean inbreeding coefficient across all individuals.
template <typename Storage>
requires ElementAccessStorage<Storage>
[[nodiscard]] double mean_fis(const Storage& storage)
{
    const std::size_t N = storage.num_individuals();
    const double He = detail::expected_het_sites(storage);
    if (N == 0 || He <= 1e-12) return 0.0;
    double Ho = 0.0;
    for (std::size_t i = 0; i < N; ++i) Ho += detail::observed_het_sites(storage, i);
    return 1.0 - Ho / static_cast<double>(N) / He;
}

}  // namespace gensim
