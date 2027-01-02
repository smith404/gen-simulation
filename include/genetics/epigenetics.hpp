// =============================================================================
// epigenetics.hpp — Epigenetic marks: inherited changes that arise far more
// often than mutations, and do not last.
//
//   Epimutation<Base>   a mutation policy: that of `Base`, and at chosen sites
//                       marks that appear at a high rate and revert, by chance
//                       or when they reach a given age
//   mark_share_expected()
//                       the share of marked copies where nothing selects
//
// A mark is an allele like any other: it is inherited, recombines, and has a
// selection coefficient and a dominance, which the fitness and trait models
// use as for a mutation.  Its age is known from AlleleInfo::origin_gen, so
// nothing is stored beside the genotypes.  Marks made in different
// generations are therefore different alleles; count them with is_mark() or
// share_marked().
//
// Because marks come and go quickly, a population can follow an environment
// that changes faster than mutations arise (quantitative_trait.hpp has
// optima that move).  When the environment stays, mutations with the same
// effect take the place of the marks: genetic assimilation.
//
// For marks with different effects, put one Epimutation around another, with
// different sites and labels:
//   Epimutation<Epimutation<DFEMutation>>
// =============================================================================
#pragma once

#include "allele_table.hpp"
#include "types.hpp"

#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gensim {

template <typename Base>
struct Epimutation {
    Base base{};                        // mutations of the DNA, everywhere

    std::vector<SiteIndex> sites{};     // the sites that can be marked
    double     rate      = 0.01;        // chance per generation that an unmarked copy is marked
    double     loss      = 0.0;         // chance per generation that a mark is lost
    Generation lifetime  = 0;           // generations after which a mark is removed; 0: never
    double     effect    = 0.0;         // selection coefficient of a mark, or its effect on a trait
    double     dominance = 0.5;
    std::string label    = "epimark";   // in the allele table; one for each kind of mark

    /// Mutate the offspring: first the DNA, then the marks.  A copy that
    /// carries a mutation at one of the sites is left alone.
    template <typename Storage>
    void operator()(Storage& storage, AlleleTable& table, Generation gen, std::mt19937_64& rng) const {
        base(storage, table, gen, rng);
        if (sites.empty()) return;
        if (!(rate >= 0.0 && rate <= 1.0) || !(loss >= 0.0 && loss <= 1.0))
            throw std::invalid_argument("The rates of marking and of loss must be in [0, 1]");
        const AlleleID fresh = allele_for(table, gen);
        const std::size_t H = storage.num_offspring_haplotypes();
        std::uniform_real_distribution<double> chance(0.0, 1.0);
        for (const SiteIndex site : sites) {
            if (site >= storage.num_sites()) throw std::out_of_range("A site for marks is outside the genome");
            for (std::size_t h = 0; h < H; ++h) {
                const AlleleID a = storage.offspring_get(h, site);
                if (a == kRefAllele) {
                    if (rate > 0.0 && chance(rng) < rate) storage.offspring_set(h, site, fresh);
                } else if (is_mark(a)) {
                    if ((lifetime > 0 && gen - table[a].origin_gen >= lifetime) || (loss > 0.0 && chance(rng) < loss))
                        storage.offspring_set(h, site, kRefAllele);
                }
            }
        }
    }

    /// The allele of marks made in generation `gen`: write it into the
    /// genotypes to begin with marks.
    [[nodiscard]] AlleleID allele_for(AlleleTable& table, Generation gen) const {
        find(table);
        if (lifetime == 0) return first_;
        // A mark made in generation g is gone after g + lifetime, so its allele
        // can be used again in g + lifetime + 1.
        const AlleleID id = first_ + static_cast<AlleleID>(gen % (lifetime + 1));
        table[id].origin_gen = gen;
        return id;
    }

    /// Is this allele one of this policy's marks?  False before the first generation.
    [[nodiscard]] bool is_mark(AlleleID a) const noexcept {
        return first_ != kRefAllele && a >= first_ && a - first_ < count();
    }

    /// Share of the copies at `sites` that carry a mark.
    template <typename Storage>
    [[nodiscard]] double share_marked(const Storage& storage) const {
        if (sites.empty() || storage.num_haplotypes() == 0) return 0.0;
        std::size_t marked = 0;
        for (const SiteIndex site : sites)
            for (std::size_t h = 0; h < storage.num_haplotypes(); ++h) marked += is_mark(storage.get(h, site));
        return double(marked) / double(sites.size() * storage.num_haplotypes());
    }

private:
    [[nodiscard]] AlleleID count() const noexcept { return static_cast<AlleleID>(lifetime ? lifetime + 1 : 1); }

    // The alleles of the marks are made once, and found again in a table that has them, as after a checkpoint.
    void find(AlleleTable& table) const {
        const auto ours = [&](AlleleID id) {
            return std::size_t(id) + count() <= table.size() && table[id].label == label &&
                   table[static_cast<AlleleID>(id + count() - 1)].label == label;
        };
        if (first_ != kRefAllele && ours(first_)) return;
        for (AlleleID id = 1; id < table.size(); ++id)
            if (table[id].label == label) {
                if (!ours(id)) throw std::logic_error("The allele table has marks \"" + label + "\" of another lifetime");
                first_ = id;
                return;
            }
        first_ = table.new_allele({0, effect, dominance, label});
        for (AlleleID k = 1; k < count(); ++k) (void)table.new_allele({0, effect, dominance, label});
    }

    mutable AlleleID first_ = kRefAllele;
};

/// Share of the copies at a markable site that carry a mark, where nothing
/// selects.  A copy is marked with chance `rate` per generation; a mark is
/// lost with chance `loss` per generation and removed after `lifetime`
/// generations (0: never).  One generation passes before a copy that lost its
/// mark can be marked again.
[[nodiscard]] inline double mark_share_expected(double rate, double loss, Generation lifetime) {
    if (!(rate >= 0.0 && rate <= 1.0) || !(loss >= 0.0 && loss <= 1.0))
        throw std::invalid_argument("The rates of marking and of loss must be in [0, 1]");
    if (rate == 0.0) return 0.0;
    if (loss == 0.0 && lifetime == 0) return 1.0;
    const double lasts = loss == 0.0 ? double(lifetime)
                       : lifetime == 0 ? 1.0 / loss
                       : (1.0 - std::pow(1.0 - loss, double(lifetime))) / loss;
    return lasts / (lasts + 1.0 / rate);
}

}  // namespace gensim
