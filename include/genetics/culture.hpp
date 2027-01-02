// =============================================================================
// culture.hpp — Cultural transmission: a second way to inherit.
//
// A learned trait is a number in Individual::info_fields.  A newborn takes it
// from somebody of the generation before: a parent (vertical transmission) or
// another adult (oblique), anywhere or nearby.  It is not in the genome, so it
// does not recombine or mutate, but it can be copied wrongly or not at all.
//
//   Learning                rules for a recombination policy, as in
//                           WithRules<MultiBreakpoint, Learning>{{1.0}, learning}
//                           or BasicChromosomeRecombination<Learning>
//   CulturalFitness<Base>   fitness that depends on the learned trait, alone
//                           or together with an allele
//
// Genes and culture can then evolve together in two ways: an allele that helps
// to learn (Learning::Predisposition) and an allele that pays only for those
// who have learned (CulturalFitness::Gene).
//
// Learning happens at birth, on one thread, in the order of the offspring.
// The cost of learning from a nearby adult is one pass over the generation
// before for every birth.
// =============================================================================
#pragma once

#include "allele_table.hpp"
#include "fitness_model.hpp"
#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

namespace gensim {

// ─────────────────────────────────────────────────────────────────────────────
// Learning — who a newborn learns from, and how well.
// ─────────────────────────────────────────────────────────────────────────────
struct Learning {
    std::size_t field = 0;       // the info field that holds the learned trait

    double from_parent = 1.0;    // chance to learn from a parent; otherwise from another adult
    double from_mother = 0.5;    // if from a parent: chance that it is the mother

    // The other adults a newborn may learn from: all, or those within `radius`
    // of its mother, or those of her deme, or both.  If there are none, it
    // learns from its mother.
    double radius    = 0.0;      // 0: at any distance
    bool   same_deme = false;

    double error_sd = 0.0;       // standard deviation of what is added in copying
    double success  = 1.0;       // chance to learn at all
    double naive    = 0.0;       // the trait of those who did not learn

    /// An allele that changes the chance to learn, for carriers of one copy or two.
    struct Predisposition {
        SiteIndex site    = 0;
        AlleleID  allele  = kRefAllele;
        double    success = 1.0;
    };
    std::optional<Predisposition> predisposition{};

    /// The learned trait of `ind`: `naive` if it has none.
    [[nodiscard]] double value_of(const Individual& ind) const noexcept {
        return field < ind.info_fields.size() ? ind.info_fields[field] : naive;
    }

    template <typename Storage>
    void learn(Individual& child, const Individual& mother, const Individual& father,
               const std::vector<Individual>& elders, const Storage& genotypes,
               std::mt19937_64& rng) const
    {
        std::uniform_real_distribution<double> chance(0.0, 1.0);
        const Individual* model = nullptr;
        if (from_parent >= 1.0 || chance(rng) < from_parent)
            model = from_mother >= 1.0 || (from_mother > 0.0 && chance(rng) < from_mother) ? &mother : &father;
        else
            model = &other_adult(mother, elders, rng);

        double p = success;
        if (predisposition) {
            const std::size_t h = 2 * child.index;
            if (genotypes.offspring_get(h, predisposition->site) == predisposition->allele ||
                genotypes.offspring_get(h + 1, predisposition->site) == predisposition->allele)
                p = predisposition->success;
        }
        double value = value_of(*model);
        if (p < 1.0 && !(chance(rng) < p))  value = naive;
        else if (error_sd > 0.0)            value += std::normal_distribution<double>(0.0, error_sd)(rng);

        if (child.info_fields.size() <= field) child.info_fields.resize(field + 1, naive);
        child.info_fields[field] = value;
    }

private:
    [[nodiscard]] bool near(const Individual& mother, const Individual& adult) const noexcept {
        if (same_deme && adult.deme != mother.deme) return false;
        if (radius <= 0.0) return true;
        const double dx = adult.position.x - mother.position.x, dy = adult.position.y - mother.position.y;
        return dx * dx + dy * dy <= radius * radius;
    }

    [[nodiscard]] const Individual& other_adult(const Individual& mother, const std::vector<Individual>& elders,
                                                std::mt19937_64& rng) const
    {
        if (elders.empty()) return mother;
        if (radius <= 0.0 && !same_deme)
            return elders[std::uniform_int_distribution<std::size_t>(0, elders.size() - 1)(rng)];
        std::size_t count = 0;
        for (const Individual& adult : elders) count += near(mother, adult);
        if (count == 0) return mother;
        std::size_t k = std::uniform_int_distribution<std::size_t>(0, count - 1)(rng);
        for (const Individual& adult : elders)
            if (near(mother, adult) && k-- == 0) return adult;
        return mother;
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// CulturalFitness — fitness from genotype and learned trait together.
//
// The fitness of `base` is multiplied by 1 + benefit × trait, and for carriers
// of the allele of `gene` also by 1 + gene->benefit × trait: an allele that
// pays, or costs, only for those who have learned.  Negative factors count as 0.
// ─────────────────────────────────────────────────────────────────────────────
template <typename Base = NeutralFitness>
struct CulturalFitness {
    Base        base{};
    std::size_t field   = 0;
    double      benefit = 0.0;

    struct Gene {
        SiteIndex site    = 0;
        AlleleID  allele  = kRefAllele;
        double    benefit = 0.0;
    };
    std::optional<Gene> gene{};

    template <typename Storage>
    [[nodiscard]] Fitness operator()(const Storage& storage, std::size_t ind, const AlleleTable& table) const {
        return base(storage, ind, table);              // for those without a record
    }

    template <typename Storage>
    [[nodiscard]] Fitness operator()(const Storage& storage, std::size_t ind, const AlleleTable& table,
                                     const Individual& who) const
    {
        const double trait = field < who.info_fields.size() ? who.info_fields[field] : 0.0;
        double w = base(storage, ind, table) * std::max(0.0, 1.0 + benefit * trait);
        if (gene && (storage.get(2 * ind, gene->site) == gene->allele ||
                     storage.get(2 * ind + 1, gene->site) == gene->allele))
            w *= std::max(0.0, 1.0 + gene->benefit * trait);
        return w;
    }
};

// ── Helpers ─────────────────────────────────────────────────────────────────

/// Give every individual a learned trait: value(i) for individual i.
template <typename Value>
void teach(std::vector<Individual>& individuals, std::size_t field, Value value) {
    for (std::size_t i = 0; i < individuals.size(); ++i) {
        if (individuals[i].info_fields.size() <= field) individuals[i].info_fields.resize(field + 1, 0.0);
        individuals[i].info_fields[field] = value(i);
    }
}

/// Mean of a learned trait: the share who have it, if it is 0 or 1.
[[nodiscard]] inline double mean_learned(const std::vector<Individual>& individuals, std::size_t field) {
    if (individuals.empty()) return 0.0;
    double sum = 0.0;
    for (const Individual& ind : individuals)
        if (field < ind.info_fields.size()) sum += ind.info_fields[field];
    return sum / double(individuals.size());
}

/// Expected share with a trait that is 0 or 1 a generation later, in a large
/// population where all learn from a parent: bearers have fitness 1 + benefit,
/// and a share `success` of those whose parent has the trait learn it.
[[nodiscard]] inline double learned_share_after(double share, double benefit, double success = 1.0) {
    if (!(share >= 0.0 && share <= 1.0) || !(benefit >= -1.0) || !(success >= 0.0 && success <= 1.0))
        throw std::invalid_argument("Share and success must be in [0, 1], and the benefit at least -1");
    const double mean = 1.0 + benefit * share;
    return mean > 0.0 ? success * share * (1.0 + benefit) / mean : 0.0;
}

}  // namespace gensim
