// =============================================================================
// ld.hpp — Linkage Disequilibrium (LD) statistics.
//
// Measures non-random association of alleles at different sites.
//
// Implemented:
//   - r² (squared correlation of allele indicators)
//   - D  (coefficient of linkage disequilibrium)
//   - D' (normalised D)
//   - LD decay curve (mean r² as a function of distance between sites)
//   - Pairwise LD matrix for a window of sites
//
// All functions work with any storage backend via the ElementAccessStorage
// concept, with specialised fast paths for PointerAccessStorage (Dense).
// =============================================================================
#pragma once

#include "concepts.hpp"
#include "types.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace gensim {

// ── Pairwise LD result ──────────────────────────────────────────────────────
struct PairwiseLD {
    SiteIndex site_i = 0;
    SiteIndex site_j = 0;
    double    D      = 0.0;    // raw D
    double    D_prime = 0.0;   // normalised D
    double    r_sq   = 0.0;    // r²
};

// ── Core LD computation (two sites) ─────────────────────────────────────────

namespace detail {

/// The allele that a site's other alleles are contrasted with: the reference
/// if any haplotype still has it, otherwise the most common allele.
template <typename Storage>
requires ElementAccessStorage<Storage>
[[nodiscard]] AlleleID ld_baseline(const Storage& storage, SiteIndex site)
{
    std::vector<std::pair<AlleleID, std::size_t>> counts;
    for (std::size_t h = 0; h < storage.num_haplotypes(); ++h) {
        const AlleleID a = storage.get(h, site);
        if (a == kRefAllele) return kRefAllele;
        auto it = std::find_if(counts.begin(), counts.end(),
                               [a](auto& c) { return c.first == a; });
        if (it != counts.end()) ++it->second;
        else counts.emplace_back(a, 1);
    }
    auto top = std::max_element(counts.begin(), counts.end(),
        [](auto& x, auto& y) { return x.second < y.second; });
    return top != counts.end() ? top->first : kRefAllele;
}

/// LD between two sites, given each site's baseline allele.
template <typename Storage>
requires ElementAccessStorage<Storage>
[[nodiscard]] PairwiseLD ld_between(const Storage& storage,
                                    SiteIndex site_i, SiteIndex site_j,
                                    AlleleID base_i, AlleleID base_j)
{
    const std::size_t H = storage.num_haplotypes();
    std::size_t count_A  = 0;   // non-baseline at site i
    std::size_t count_B  = 0;   // non-baseline at site j
    std::size_t count_AB = 0;   // non-baseline at both

    for (std::size_t h = 0; h < H; ++h) {
        bool a, b;
        if constexpr (PointerAccessStorage<Storage>) {
            const AlleleID* row = storage.hap_ptr(h);
            a = row[site_i] != base_i;
            b = row[site_j] != base_j;
        } else {
            a = storage.get(h, site_i) != base_i;
            b = storage.get(h, site_j) != base_j;
        }
        count_A  += a;
        count_B  += b;
        count_AB += (a && b);
    }

    const double n   = static_cast<double>(H);
    const double pA  = static_cast<double>(count_A)  / n;
    const double pB  = static_cast<double>(count_B)  / n;
    const double pAB = static_cast<double>(count_AB) / n;

    PairwiseLD result;
    result.site_i = site_i;
    result.site_j = site_j;

    // D = p(AB) - p(A)*p(B)
    result.D = pAB - pA * pB;

    // D' = D / D_max
    if (std::abs(result.D) < 1e-15) {
        result.D_prime = 0.0;
        result.r_sq    = 0.0;
    } else {
        double D_max;
        if (result.D > 0.0)
            D_max = std::min(pA * (1.0 - pB), (1.0 - pA) * pB);
        else
            D_max = std::min(pA * pB, (1.0 - pA) * (1.0 - pB));

        result.D_prime = (D_max > 1e-15) ? result.D / D_max : 0.0;

        // r² = D² / (pA * (1-pA) * pB * (1-pB))
        double denom = pA * (1.0 - pA) * pB * (1.0 - pB);
        result.r_sq = (denom > 1e-15)
            ? (result.D * result.D) / denom
            : 0.0;
    }

    return result;
}

}  // namespace detail

// ── Compute LD between two sites ────────────────────────────────────────────

/// Compute pairwise LD statistics (D, D', r²) between two sites.
/// Each site is treated as biallelic: the reference vs any other allele, or,
/// where the reference has been lost, the most common allele vs any other.
/// All three values are 0 if either site has no variation.
template <typename Storage>
requires ElementAccessStorage<Storage>
[[nodiscard]] PairwiseLD compute_ld(const Storage& storage,
                                     SiteIndex site_i, SiteIndex site_j)
{
    return detail::ld_between(storage, site_i, site_j,
                              detail::ld_baseline(storage, site_i),
                              detail::ld_baseline(storage, site_j));
}

// ── LD decay curve ──────────────────────────────────────────────────────────
/// Compute mean r² as a function of inter-site distance.
/// Returns a vector of (distance, mean_r²) pairs, binned by `bin_size`.
/// Only sites in [start, end) are considered.  If end == 0, uses num_sites.
///
/// r² is undefined at sites without variation, so they are left out.  Bins
/// without any pair of variable sites are omitted from the result.
///
/// `max_pairs_per_bin`: cap on pairs used per distance bin (for speed).  If a
/// bin has more, the ones used are spread evenly along the genome.

struct LDDecayPoint {
    std::size_t distance  = 0;   // largest distance in the bin
    double      mean_r_sq = 0.0;
    std::size_t n_pairs   = 0;
};

template <typename Storage>
requires ElementAccessStorage<Storage>
[[nodiscard]] std::vector<LDDecayPoint>
compute_ld_decay(const Storage& storage,
                  std::size_t bin_size = 10,
                  SiteIndex start = 0,
                  SiteIndex end = 0,
                  std::size_t max_pairs_per_bin = 5000)
{
    const SiteIndex L = static_cast<SiteIndex>(storage.num_sites());
    if (end == 0 || end > L) end = L;
    assert(start < end);

    const std::size_t range = end - start;
    const std::size_t n_bins = (range + bin_size - 1) / bin_size;

    // Variable sites and their baseline alleles.
    std::vector<std::pair<SiteIndex, AlleleID>> sites;
    for (SiteIndex s = start; s < end; ++s) {
        const AlleleID first = storage.get(0, s);
        for (std::size_t h = 1; h < storage.num_haplotypes(); ++h) {
            if (storage.get(h, s) != first) {
                sites.emplace_back(s, detail::ld_baseline(storage, s));
                break;
            }
        }
    }

    // Visit every pair of variable sites together with its distance bin.
    auto for_each_pair = [&](auto&& visit) {
        for (std::size_t a = 0; a < sites.size(); ++a)
            for (std::size_t b = a + 1; b < sites.size(); ++b)
                visit(sites[a], sites[b],
                      (sites[b].first - sites[a].first - 1) / bin_size);
    };

    std::vector<std::size_t> total(n_bins, 0);
    for_each_pair([&](auto&, auto&, std::size_t bin) { ++total[bin]; });

    // Accumulate r² per distance bin, using at most max_pairs_per_bin pairs.
    std::vector<double> sum_r2(n_bins, 0.0);
    std::vector<std::size_t> seen(n_bins, 0), counts(n_bins, 0);
    for_each_pair([&](auto& si, auto& sj, std::size_t bin) {
        const std::size_t k = seen[bin]++;
        if (total[bin] > max_pairs_per_bin &&
            (k + 1) * max_pairs_per_bin / total[bin] ==
                 k  * max_pairs_per_bin / total[bin]) return;
        sum_r2[bin] += detail::ld_between(storage, si.first, sj.first,
                                          si.second, sj.second).r_sq;
        ++counts[bin];
    });

    std::vector<LDDecayPoint> result;
    result.reserve(n_bins);
    for (std::size_t b = 0; b < n_bins; ++b) {
        if (counts[b] == 0) continue;
        result.push_back(LDDecayPoint{
            (b + 1) * bin_size,
            sum_r2[b] / static_cast<double>(counts[b]),
            counts[b]
        });
    }
    return result;
}

// ── Pairwise LD matrix ──────────────────────────────────────────────────────
/// Compute all pairwise r² values for sites in [start, end).
/// Returns a flat upper-triangle matrix (row-major).

template <typename Storage>
requires ElementAccessStorage<Storage>
[[nodiscard]] std::vector<PairwiseLD>
compute_ld_matrix(const Storage& storage,
                   SiteIndex start, SiteIndex end)
{
    assert(end <= static_cast<SiteIndex>(storage.num_sites()));
    assert(start < end);

    std::vector<PairwiseLD> result;
    const std::size_t range = end - start;
    result.reserve(range * (range - 1) / 2);

    for (SiteIndex i = start; i < end; ++i) {
        for (SiteIndex j = i + 1; j < end; ++j) {
            result.push_back(compute_ld(storage, i, j));
        }
    }
    return result;
}

}  // namespace gensim
