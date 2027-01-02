// =============================================================================
// recombination_model.hpp — Pluggable recombination policies.
//
// Models provided:
//
//   1. SingleCrossover  – one uniformly random crossover point.
//   2. MultiBreakpoint  – Poisson-distributed number of crossovers, uniform.
//   3. MappedCrossover  – variable recombination rate along the genome
//                         via a RecombinationMap (piecewise-constant rates).
//
// All are backend-aware: memcpy block copies for Dense, per-variant for Sparse.
// For several chromosomes, see ChromosomeRecombination in chromosome.hpp.
//
// Extension point: any callable with signature
//   void operator()(const Storage& parents, Storage& offspring,
//                   size_t parent_hap0, size_t parent_hap1,
//                   size_t offspring_hap, RNG& rng) const;
//
// A policy may also offer
//   std::vector<SiteIndex> breakpoints(size_t num_sites, RNG& rng) const;
// with the sorted sites in [1, num_sites) where copying switches to the other
// haplotype.  Population needs it to report inherited segments.
//
// Policies copy from parent_hap0 up to the first crossover.  The caller decides
// which parental haplotype is passed first: Population::recombine() and
// ChromosomeRecombination take either with probability ½, which makes
// transmission Mendelian.  A policy changes that chance by offering
//   Transmission transmission(const Storage& parents, size_t parent,
//                             size_t chromosome) const;
// as meiotic drive and gene drives need.  See Transmission below.
//
// A policy may offer
//   void suppress(const Storage& parents, size_t parent, size_t chromosome,
//                 std::vector<SiteIndex>& breakpoints) const;
// to take away crossovers, depending on the genotype of the parent, as an
// inversion does in those who carry one copy of it.  See Inversions below.  It
// needs the policy's breakpoints().
//
// A policy may offer
//   void convert(Storage& storage, size_t parent, size_t offspring_hap,
//                RNG& rng) const;
// to change alleles of a gamete once it is made, before mutation, as a gene
// drive does (selfish.hpp).  It may read the parent in `storage` and write the
// offspring haplotype with offspring_set(), at sites where the parent carries a
// non-reference allele only: then it also works on several threads.  Tree
// sequences record such a change as a mutation.
//
// A policy may also offer
//   void inherit(Individual& child, const Individual& mother,
//                const Individual& father, RNG& rng) const;
// to pass on what is not in the genome, and
//   void learn(Individual& child, const Individual& mother, const Individual& father,
//              const std::vector<Individual>& elders, const Storage& genotypes,
//              RNG& rng) const;
// for what a newborn takes from anybody in the generation before, which may
// depend on its own genotype (culture.hpp).  See Population::inherit().
// =============================================================================
#pragma once

#include "concepts.hpp"
#include "dense_haplotypes.hpp"
#include "sparse_variants.hpp"
#include "types.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gensim {

// =============================================================================
// Transmission — how a parent's two copies of a chromosome compete for a gamete.
//
// Returned by the optional policy member transmission(parents, parent,
// chromosome), which is asked once for every chromosome of every gamete and may
// look at the parent's genotype.  Without the member, or with the values below,
// both haplotypes are passed on equally often everywhere.
//
// The chance applies at `site`.  Other sites follow as far as they are linked
// to it: crossovers are placed as always.  With a chance of ½ the site does not
// matter and need not be given.
// =============================================================================
struct Transmission {
    double    first = 0.5;   // chance that the gamete carries haplotype 2 * parent at `site`
    SiteIndex site  = 0;     // site in the genome, on the chromosome asked about
};

// =============================================================================
// RecombinationMap — piecewise-constant recombination rate along the genome.
//
// Defined by a vector of segment endpoints and per-segment rates.
// Segment i covers sites [endpoints[i], endpoints[i+1]) with rate rates[i].
// The rate is the per-site probability of a crossover occurring between two
// adjacent sites within that segment.
//
// The total expected number of crossovers = sum(rate_i * length_i).
// =============================================================================

struct RecombinationMap {
    /// Segment boundary positions.  Must be sorted.  First should be 0,
    /// last should be L (total number of sites).
    std::vector<SiteIndex> endpoints;

    /// Per-segment recombination rate.  Length = endpoints.size() - 1.
    std::vector<double>    rates;

    /// Build a uniform map (constant rate across L sites).
    static RecombinationMap uniform(std::size_t L, double rate) {
        RecombinationMap m;
        m.endpoints = {0, L};
        m.rates     = {rate};
        return m;
    }

    /// Total expected crossovers for the entire map.
    [[nodiscard]] double total_map_length() const noexcept {
        double total = 0.0;
        for (std::size_t i = 0; i < rates.size(); ++i) {
            double seg_len = static_cast<double>(endpoints[i+1] - endpoints[i]);
            total += rates[i] * seg_len;
        }
        return total;
    }

    /// Build a cumulative weight vector for weighted breakpoint placement.
    /// Each element is the cumulative rate*length up to that inter-site gap.
    [[nodiscard]] std::vector<double> cumulative_weights() const {
        // We need one weight per inter-site gap: gap j is between site j and j+1.
        // Total number of gaps = endpoints.back() - 1.
        std::size_t L = endpoints.back();
        std::vector<double> cw;
        cw.reserve(L - 1);
        double cum = 0.0;
        std::size_t seg = 0;
        for (std::size_t gap = 0; gap < L - 1; ++gap) {
            // Advance segment index if needed.
            while (seg + 1 < rates.size() && gap + 1 >= endpoints[seg + 1]) ++seg;
            cum += rates[seg];
            cw.push_back(cum);
        }
        return cw;
    }
};

// =============================================================================
// Helper: draw breakpoints from a RecombinationMap
// =============================================================================

/// Draw crossover breakpoints using a recombination map with variable rates.
/// Returns sorted, unique breakpoints in [1, L-1].
inline std::vector<SiteIndex>
draw_mapped_breakpoints(const RecombinationMap& rmap,
                         std::mt19937_64& rng)
{
    double total = rmap.total_map_length();
    if (total <= 0.0 || rmap.endpoints.back() < 2) return {};

    // Number of crossovers is Poisson with mean = total map length.
    std::poisson_distribution<std::size_t> ndist(total);
    std::size_t n = ndist(rng);
    if (n == 0) return {};

    // Pre-compute cumulative weights for weighted sampling.
    auto cw = rmap.cumulative_weights();
    std::uniform_real_distribution<double> u(0.0, cw.back());

    std::vector<SiteIndex> bps;
    bps.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        double r = u(rng);
        // Binary search: find the gap index whose cumulative weight >= r.
        auto it = std::lower_bound(cw.begin(), cw.end(), r);
        SiteIndex gap = static_cast<SiteIndex>(std::distance(cw.begin(), it));
        // Breakpoint position = gap + 1 (site index after the gap).
        SiteIndex bp = gap + 1;
        if (bp >= rmap.endpoints.back()) bp = rmap.endpoints.back() - 1;
        if (bp >= 1) bps.push_back(bp);
    }

    std::sort(bps.begin(), bps.end());
    bps.erase(std::unique(bps.begin(), bps.end()), bps.end());
    return bps;
}

/// A stretch of an offspring haplotype, [begin, end), and the parental haplotype
/// it is a copy of.
struct InheritedSegment {
    SiteIndex   begin, end;
    std::size_t parent_hap;
};

namespace detail {

/// Call copy(begin, end, parental haplotype) for each segment between sorted
/// breakpoints, starting with phap0.
template <typename Copy>
void for_each_segment(const std::vector<SiteIndex>& breakpoints, SiteIndex begin, SiteIndex end,
                      std::size_t phap0, std::size_t phap1, Copy copy)
{
    for (const SiteIndex bp : breakpoints) {
        copy(begin, bp, phap0);
        begin = bp;
        std::swap(phap0, phap1);
    }
    copy(begin, end, phap0);
}

/// Write an offspring haplotype.  `parents` and `offspring` are normally the
/// same double-buffered object: reads are from the front, writes to the back.
template <typename Storage>
void copy_alternating(const Storage& parents, Storage& offspring,
                      std::size_t phap0, std::size_t phap1, std::size_t ohap,
                      const std::vector<SiteIndex>& breakpoints)
{
    for_each_segment(breakpoints, 0, parents.num_sites(), phap0, phap1,
                     [&](SiteIndex begin, SiteIndex end, std::size_t phap) {
        if constexpr (PointerAccessStorage<Storage>)
            std::memcpy(offspring.offspring_hap_ptr(ohap) + begin,
                        parents.hap_ptr(phap) + begin, (end - begin) * sizeof(AlleleID));
        else
            offspring.copy_segment(phap, ohap, begin, end);
    });
}

/// Decide whether a gamete gets the parent's second haplotype at t.site, on the
/// chromosome with sites [begin, end).  One random number, as for a fair coin.
inline bool second_at_site(Transmission& t, SiteIndex begin, SiteIndex end,
                           std::mt19937_64& rng)
{
    if (!(t.first >= 0.0 && t.first <= 1.0))
        throw std::invalid_argument("Transmission: the chance must be from 0 to 1");
    if (t.site < begin || t.site >= end) {
        if (t.first != 0.5)
            throw std::invalid_argument("Transmission: the site is not on the chromosome");
        t.site = begin;                    // fair at every site
    }
    return std::bernoulli_distribution(1.0 - t.first)(rng);
}

/// Must copying start with the second haplotype, for it to be the one at `site`
/// (or not to be, if !second) after switching at the sorted `breakpoints`?
inline bool starts_with_second(bool second, SiteIndex site,
                               const std::vector<SiteIndex>& breakpoints)
{
    const auto switches = std::upper_bound(breakpoints.begin(), breakpoints.end(), site) -
                          breakpoints.begin();
    return second != (switches % 2 == 1);
}

/// Sorted and without duplicates.
inline std::vector<SiteIndex> sorted_unique(std::vector<SiteIndex> sites) {
    std::sort(sites.begin(), sites.end());
    sites.erase(std::unique(sites.begin(), sites.end()), sites.end());
    return sites;
}

}  // namespace detail

// =============================================================================
// Inversions — stretches of a chromosome that do not recombine in individuals
// who carry one copy.
//
// An inversion is an interval of sites with a marker: an allele at one of its
// sites, which the haplotypes with the inverted arrangement carry.  In a parent
// with one such haplotype, no crossover falls within the interval; with two or
// none, recombination is as usual.  The alleles within an inversion are then
// passed on together and the two arrangements drift apart, which is what makes
// a supergene.
//
// The order of the sites is not changed, and double crossovers within an
// inversion, which are rare, are left out.  A haplotype loses its inversion if
// the marker is replaced, so keep mutation away from that site if it must not.
//
// This is a rule with suppress(): use it as
//   WithRules<MultiBreakpoint, Inversions>{{1.0}, inversions}   a single chromosome
//   BasicChromosomeRecombination<Inversions>{genome, inversions}
// =============================================================================
struct Inversions {
    struct Inversion {
        SiteIndex   begin = 0, end = 0;   // the sites [begin, end), in the genome
        SiteIndex   marker = 0;           // a site within
        AlleleID    allele = 0;           // there, on the inverted haplotypes
        std::size_t chromosome = 0;       // that the sites are on
    };
    std::vector<Inversion> inversions;

    /// Throws std::invalid_argument unless begin <= marker < end, and the
    /// allele is not the reference.
    Inversions& add(SiteIndex begin, SiteIndex end, SiteIndex marker, AlleleID allele,
                    std::size_t chromosome = 0)
    {
        if (!(begin <= marker && marker < end))
            throw std::invalid_argument("Inversions: the marker must be within the inversion");
        if (allele == kRefAllele)
            throw std::invalid_argument("Inversions: the marker needs an allele of its own");
        inversions.push_back({begin, end, marker, allele, chromosome});
        return *this;
    }

    /// Does the parent carry exactly one copy of the inversion?
    template <typename Storage>
    [[nodiscard]] static bool one_copy(const Storage& parents, std::size_t parent, const Inversion& v) {
        return (parents.get(2 * parent, v.marker) == v.allele) !=
               (parents.get(2 * parent + 1, v.marker) == v.allele);
    }

    template <typename Storage>
    void suppress(const Storage& parents, std::size_t parent, std::size_t chromosome,
                  std::vector<SiteIndex>& breakpoints) const
    {
        for (const Inversion& v : inversions) {
            if (v.chromosome != chromosome || breakpoints.empty() || !one_copy(parents, parent, v)) continue;
            // A breakpoint b separates the sites b - 1 and b.
            std::erase_if(breakpoints, [&](SiteIndex b) { return b > v.begin && b < v.end; });
        }
    }
};

/// A recombination policy for a single chromosome with rules added, such as
/// Inversions, or MeioticDrive and GeneDrive of selfish.hpp.
template <typename Recombination, typename Rules>
struct WithRules : Recombination, Rules {};

// ─────────────────────────────────────────────────────────────────────────────
// SingleCrossover
// ─────────────────────────────────────────────────────────────────────────────
struct SingleCrossover {
    /// Crossover point in [1, L-1], so that both segments are non-empty.
    [[nodiscard]] std::vector<SiteIndex> breakpoints(std::size_t L, std::mt19937_64& rng) const {
        if (L < 2) return {};              // nowhere to cross over
        return {std::uniform_int_distribution<SiteIndex>(1, L - 1)(rng)};
    }

    template <typename Storage>
    void operator()(const Storage& parents, Storage& offspring,
                    std::size_t phap0, std::size_t phap1, std::size_t ohap,
                    std::mt19937_64& rng) const
    {
        detail::copy_alternating(parents, offspring, phap0, phap1, ohap,
                                 breakpoints(parents.num_sites(), rng));
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// MultiBreakpoint
// ─────────────────────────────────────────────────────────────────────────────
struct MultiBreakpoint {
    double expected_breakpoints = 1.0;   // mean number of crossovers

    /// Sorted breakpoints in [1, L-1].
    [[nodiscard]] std::vector<SiteIndex> breakpoints(std::size_t L, std::mt19937_64& rng) const {
        if (expected_breakpoints <= 0.0 || L < 2) return {};
        std::poisson_distribution<std::size_t> ndist(expected_breakpoints);
        std::uniform_int_distribution<SiteIndex> pos_dist(1, L - 1);

        std::vector<SiteIndex> bps(ndist(rng));
        for (SiteIndex& bp : bps) bp = pos_dist(rng);
        return detail::sorted_unique(std::move(bps));
    }

    template <typename Storage>
    void operator()(const Storage& parents, Storage& offspring,
                    std::size_t phap0, std::size_t phap1, std::size_t ohap,
                    std::mt19937_64& rng) const
    {
        detail::copy_alternating(parents, offspring, phap0, phap1, ohap,
                                 breakpoints(parents.num_sites(), rng));
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// MappedCrossover — variable recombination rate along the genome.
// ─────────────────────────────────────────────────────────────────────────────
// Uses a RecombinationMap to place crossover breakpoints with position-
// dependent probabilities.  Models recombination hotspots / coldspots.
// ─────────────────────────────────────────────────────────────────────────────
struct MappedCrossover {
    RecombinationMap rmap;

    [[nodiscard]] std::vector<SiteIndex> breakpoints(std::size_t /*L*/, std::mt19937_64& rng) const {
        return draw_mapped_breakpoints(rmap, rng);
    }

    template <typename Storage>
    void operator()(const Storage& parents, Storage& offspring,
                    std::size_t phap0, std::size_t phap1, std::size_t ohap,
                    std::mt19937_64& rng) const
    {
        detail::copy_alternating(parents, offspring, phap0, phap1, ohap,
                                 breakpoints(parents.num_sites(), rng));
    }
};

}  // namespace gensim
