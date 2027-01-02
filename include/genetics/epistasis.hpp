// =============================================================================
// epistasis.hpp — Fitness that depends on combinations of alleles.
//
// The fitness policies of fitness_model.hpp multiply or add the effects of
// single sites.  EpistaticFitness<Base> adds interactions between two sites:
// an individual that carries both alleles of a pair has the fitness of `base`
// times 1 + effect.  That is enough for the classical cases:
//
//   two alleles that harm alone and help together   a fitness valley
//   two alleles that help alone and harm together   an incompatibility
//   an allele that only counts next to another      a modifier
//
//   EpistaticFitness<>   fitness{};                 // on MultiplicativeFitness
//   fitness.add(10, a, 60, b, 0.5);                 // sites, alleles, effect
//
// two_locus_after() gives the frequencies of the four haplotypes a generation
// later in a large population, for checking a simulation against.
// =============================================================================
#pragma once

#include "allele_table.hpp"
#include "fitness_model.hpp"
#include "types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace gensim {

template <typename Base = MultiplicativeFitness>
struct EpistaticFitness {
    /// Carriers of `allele_a` at `site_a` and of `allele_b` at `site_b`, on
    /// either copy and not necessarily the same, have `effect` on top.
    struct Pair {
        SiteIndex site_a   = 0;
        AlleleID  allele_a = kRefAllele;
        SiteIndex site_b   = 0;
        AlleleID  allele_b = kRefAllele;
        double    effect   = 0.0;
    };

    Base              base{};
    std::vector<Pair> pairs{};

    /// Throws std::invalid_argument for a reference allele or an effect that
    /// is not a number.
    EpistaticFitness& add(SiteIndex site_a, AlleleID allele_a, SiteIndex site_b, AlleleID allele_b, double effect) {
        if (allele_a == kRefAllele || allele_b == kRefAllele)
            throw std::invalid_argument("An interaction is between two alleles that are not the reference");
        if (!std::isfinite(effect)) throw std::invalid_argument("The effect of an interaction must be a number");
        pairs.push_back({site_a, allele_a, site_b, allele_b, effect});
        return *this;
    }

    /// The factor that the interactions give individual `ind`; never below 0.
    template <typename Storage>
    [[nodiscard]] double interactions(const Storage& storage, std::size_t ind) const {
        double factor = 1.0;
        for (const Pair& p : pairs) {
            const bool a = storage.get(2 * ind, p.site_a) == p.allele_a || storage.get(2 * ind + 1, p.site_a) == p.allele_a;
            if (!a) continue;
            const bool b = storage.get(2 * ind, p.site_b) == p.allele_b || storage.get(2 * ind + 1, p.site_b) == p.allele_b;
            if (b) factor *= std::max(1.0 + p.effect, 0.0);
        }
        return factor;
    }

    template <typename Storage>
    [[nodiscard]] Fitness operator()(const Storage& storage, std::size_t ind, const AlleleTable& table) const {
        return base(storage, ind, table) * interactions(storage, ind);
    }
    /// For a base that looks at the individual's record.
    template <typename Storage>
        requires requires(const Base& b, const Storage& s, const AlleleTable& t, const Individual& i) { b(s, std::size_t{}, t, i); }
    [[nodiscard]] Fitness operator()(const Storage& storage, std::size_t ind, const AlleleTable& table,
                                     const Individual& who) const {
        return base(storage, ind, table, who) * interactions(storage, ind);
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// What to expect with two sites, A and B, each with two alleles.
// ─────────────────────────────────────────────────────────────────────────────

/// Frequencies of the four haplotypes: neither allele, A only, B only, both.
struct TwoLocus {
    double none = 1.0, a = 0.0, b = 0.0, both = 0.0;

    [[nodiscard]] double frequency_a() const noexcept { return a + both; }
    [[nodiscard]] double frequency_b() const noexcept { return b + both; }
    /// Linkage disequilibrium: how much more often the two are together than by chance.
    [[nodiscard]] double disequilibrium() const noexcept { return none * both - a * b; }

    /// Alleles at the frequencies given, combined at random.
    [[nodiscard]] static TwoLocus independent(double a, double b) noexcept {
        return {(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b};
    }
};

/// Fitness of the individuals with 0, 1 or 2 copies of A (first index) and of
/// B (second).
using TwoLocusFitness = std::array<std::array<double, 3>, 3>;

/// As MultiplicativeFitness and EpistaticFitness give it: A has the selection
/// coefficient `s_a` and the dominance `h_a`, B likewise, and carriers of both
/// have `effect` on top.
[[nodiscard]] inline TwoLocusFitness two_locus_fitness(double s_a, double h_a, double s_b, double h_b, double effect) {
    const double wa[3] = {1.0, std::max(1 + h_a * s_a, 0.0), std::max(1 + s_a, 0.0)};
    const double wb[3] = {1.0, std::max(1 + h_b * s_b, 0.0), std::max(1 + s_b, 0.0)};
    TwoLocusFitness w{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) w[i][j] = wa[i] * wb[j] * (i && j ? std::max(1 + effect, 0.0) : 1.0);
    return w;
}

/// The haplotype frequencies a generation later in a large population with
/// random mating, where A and B recombine with probability `r` (0.5 for
/// sites on different chromosomes or far apart).
[[nodiscard]] inline TwoLocus two_locus_after(TwoLocus now, const TwoLocusFitness& w, double r) {
    const double x[4] = {now.none, now.a, now.b, now.both};
    const int copies_a[4] = {0, 1, 0, 1}, copies_b[4] = {0, 0, 1, 1};
    double marginal[4] = {0, 0, 0, 0}, mean = 0.0;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) marginal[i] += x[j] * w[copies_a[i] + copies_a[j]][copies_b[i] + copies_b[j]];
        mean += x[i] * marginal[i];
    }
    if (!(mean > 0.0)) return now;
    const double exchange = r * w[1][1] * now.disequilibrium();      // among carriers of one copy of each
    return {(x[0] * marginal[0] - exchange) / mean, (x[1] * marginal[1] + exchange) / mean,
            (x[2] * marginal[2] + exchange) / mean, (x[3] * marginal[3] - exchange) / mean};
}

/// The haplotype frequencies in a storage, for the alleles of two sites.
template <typename Storage>
[[nodiscard]] TwoLocus two_locus_frequencies(const Storage& storage, SiteIndex site_a, AlleleID allele_a,
                                             SiteIndex site_b, AlleleID allele_b) {
    double count[4] = {0, 0, 0, 0};
    const std::size_t H = storage.num_haplotypes();
    for (std::size_t h = 0; h < H; ++h)
        count[(storage.get(h, site_a) == allele_a ? 1 : 0) + (storage.get(h, site_b) == allele_b ? 2 : 0)] += 1.0;
    if (H == 0) return {};
    return {count[0] / double(H), count[1] / double(H), count[2] / double(H), count[3] / double(H)};
}

}  // namespace gensim
