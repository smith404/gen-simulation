// =============================================================================
// mating_system.hpp — Pluggable mating-system policies.
//
// Controls how pairs of parents are chosen to produce offspring.  The mating
// system operates *on top of* the selection policy: the selection policy
// picks fit individuals from the pool, and the mating system applies
// biological constraints such as sex requirements, selfing, monogamy,
// and assortative mating.
//
// Provided policies:
//
//   RandomMating         – any two individuals may mate (default, WF-like)
//   SexualMating         – requires one Male + one Female parent
//   SelfingMating        – fraction σ of offspring are selfed (one parent)
//   MonogamousMating     – fixed pairs, renewed every generation
//   AssortativeMating    – tendency to mate with phenotypically similar mates
//   ClonalMating         – asexual: offspring = mutated copy of one parent
//   HeterogeneousMating  – per-deme mating strategies
//
// All policies provide:
//   ParentPair operator()(individuals, fitnesses, selection, rng) const;
//   ParentPair operator()(individuals, fitnesses, rng) const;
//   auto prepare(individuals, fitnesses, selection, rng) const;
//
// prepare() does the work that is the same for a whole generation and returns
// a callable (rng) → ParentPair to draw each offspring's parents from.  The
// arguments must outlive it.  AdvancedSimulation uses it where available.
//
// `selection` is a selection policy (see selection.hpp); it is applied to the
// fitnesses of the individuals eligible for each parental role.  The second
// form uses FitnessProportionate.
//
// ParentPair = { parent0, parent1, clonal }.  If parent0 == parent1 the
// offspring is selfed: two independent gametes from one parent.  If `clonal`
// is set, it is instead an exact copy of parent0.
// =============================================================================
#pragma once

#include "concepts.hpp"
#include "selection.hpp"
#include "types.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gensim {

// ── Mating result ───────────────────────────────────────────────────────────
struct ParentPair {
    std::size_t parent0;   // contributes haplotype 0 to offspring
    std::size_t parent1;   // contributes haplotype 1 to offspring
    bool        clonal = false;  // copy parent0's genome without meiosis
};

namespace detail {

/// Selection applied to a subset of the population; returns original indices.
template <typename Selection>
class SubsetSelector {
public:
    SubsetSelector(const Selection& selection, std::vector<std::size_t> members,
                   const std::vector<Fitness>& fitnesses)
        : members_{std::move(members)}
        , fitness_{std::make_shared<std::vector<Fitness>>()}   // address must not change
        , pick_{make_selector(selection, fill(*fitness_, members_, fitnesses))}
    {}

    std::size_t operator()(std::mt19937_64& rng) { return members_[pick_(rng)]; }

private:
    static const std::vector<Fitness>& fill(std::vector<Fitness>& out,
                                            const std::vector<std::size_t>& members,
                                            const std::vector<Fitness>& fitnesses) {
        for (std::size_t i : members) out.push_back(fitnesses[i]);
        return out;
    }

    std::vector<std::size_t>              members_;
    std::shared_ptr<std::vector<Fitness>> fitness_;
    decltype(make_selector(std::declval<const Selection&>(),
                           std::declval<const std::vector<Fitness>&>())) pick_;
};

[[nodiscard]] inline std::vector<std::size_t>
individuals_of_sex(const std::vector<Individual>& inds, Sex sex) {
    std::vector<std::size_t> out;
    for (std::size_t i = 0; i < inds.size(); ++i)
        if (inds[i].sex == sex) out.push_back(i);
    return out;
}

}  // namespace detail

// ─────────────────────────────────────────────────────────────────────────────
// RandomMating — unconstrained random mating (Wright-Fisher default).
// ─────────────────────────────────────────────────────────────────────────────
// Both parents are drawn from the whole population by the selection policy,
// independently.  Self-fertilisation (p0 == p1) can occur by chance when the
// population is small, but is not forced.
struct RandomMating {
    [[nodiscard]] ParentPair
    operator()(const std::vector<Individual>& inds,
               const std::vector<Fitness>& fitnesses,
               std::mt19937_64& rng) const
    {
        return (*this)(inds, fitnesses, FitnessProportionate{}, rng);
    }

    template <SelectionPolicyConcept Selection>
    [[nodiscard]] ParentPair
    operator()(const std::vector<Individual>& inds,
               const std::vector<Fitness>& fitnesses,
               const Selection& selection,
               std::mt19937_64& rng) const
    {
        return prepare(inds, fitnesses, selection, rng)(rng);
    }

    template <SelectionPolicyConcept Selection>
    [[nodiscard]] auto
    prepare(const std::vector<Individual>& /*inds*/,
            const std::vector<Fitness>& fitnesses,
            const Selection& selection,
            std::mt19937_64& /*rng*/) const
    {
        return [pick = make_selector(selection, fitnesses)]
               (std::mt19937_64& rng) mutable -> ParentPair {
            return { pick(rng), pick(rng) };
        };
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// SexualMating — requires one Male + one Female parent.
// ─────────────────────────────────────────────────────────────────────────────
// Applies the selection policy within each sex.  Parent0 is always
// Female (maternal), Parent1 is Male (paternal).  Throws ExtinctionError
// unless both sexes are present.
struct SexualMating {
    [[nodiscard]] ParentPair
    operator()(const std::vector<Individual>& inds,
               const std::vector<Fitness>& fitnesses,
               std::mt19937_64& rng) const
    {
        return (*this)(inds, fitnesses, FitnessProportionate{}, rng);
    }

    template <SelectionPolicyConcept Selection>
    [[nodiscard]] ParentPair
    operator()(const std::vector<Individual>& inds,
               const std::vector<Fitness>& fitnesses,
               const Selection& selection,
               std::mt19937_64& rng) const
    {
        return prepare(inds, fitnesses, selection, rng)(rng);
    }

    template <SelectionPolicyConcept Selection>
    [[nodiscard]] auto
    prepare(const std::vector<Individual>& inds,
            const std::vector<Fitness>& fitnesses,
            const Selection& selection,
            std::mt19937_64& /*rng*/) const
    {
        auto females = detail::individuals_of_sex(inds, Sex::Female);
        auto males   = detail::individuals_of_sex(inds, Sex::Male);
        if (females.empty() || males.empty())
            throw ExtinctionError("SexualMating requires at least one female and one male");

        return [mother = detail::SubsetSelector(selection, std::move(females), fitnesses),
                father = detail::SubsetSelector(selection, std::move(males), fitnesses)]
               (std::mt19937_64& rng) mutable -> ParentPair {
            return { mother(rng), father(rng) };
        };
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// SelfingMating — mixed selfing / outcrossing.
// ─────────────────────────────────────────────────────────────────────────────
// With probability `selfing_rate`, the offspring is produced by a single
// parent (p0 == p1), meaning recombination happens between its own two
// haplotypes.  Otherwise, two parents are drawn independently.
//
// This is critical for plant genetics where selfing dramatically affects
// homozygosity (fixation index F ≈ σ/(2-σ) at equilibrium).
struct SelfingMating {
    double selfing_rate = 0.0;   // σ ∈ [0, 1]

    [[nodiscard]] ParentPair
    operator()(const std::vector<Individual>& inds,
               const std::vector<Fitness>& fitnesses,
               std::mt19937_64& rng) const
    {
        return (*this)(inds, fitnesses, FitnessProportionate{}, rng);
    }

    template <SelectionPolicyConcept Selection>
    [[nodiscard]] ParentPair
    operator()(const std::vector<Individual>& inds,
               const std::vector<Fitness>& fitnesses,
               const Selection& selection,
               std::mt19937_64& rng) const
    {
        return prepare(inds, fitnesses, selection, rng)(rng);
    }

    template <SelectionPolicyConcept Selection>
    [[nodiscard]] auto
    prepare(const std::vector<Individual>& /*inds*/,
            const std::vector<Fitness>& fitnesses,
            const Selection& selection,
            std::mt19937_64& /*rng*/) const
    {
        return [pick = make_selector(selection, fitnesses), rate = selfing_rate]
               (std::mt19937_64& rng) mutable -> ParentPair {
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            std::size_t p0 = pick(rng);
            if (u01(rng) < rate) return { p0, p0 };  // selfed
            return { p0, pick(rng) };
        };
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// MonogamousMating — every individual has at most one partner per generation.
// ─────────────────────────────────────────────────────────────────────────────
// prepare() pairs the population at random: females with males if both sexes
// are present, otherwise anyone with anyone.  Individuals left over do not
// reproduce.  For each offspring, the selection policy picks a parent among
// those paired, and the other parent is that individual's partner.
//
// Partners last for one prepare() call; calling operator() directly forms new
// pairs each time.  A lone hermaphrodite selfs.
struct MonogamousMating {
    [[nodiscard]] ParentPair
    operator()(const std::vector<Individual>& inds,
               const std::vector<Fitness>& fitnesses,
               std::mt19937_64& rng) const
    {
        return (*this)(inds, fitnesses, FitnessProportionate{}, rng);
    }

    template <SelectionPolicyConcept Selection>
    [[nodiscard]] ParentPair
    operator()(const std::vector<Individual>& inds,
               const std::vector<Fitness>& fitnesses,
               const Selection& selection,
               std::mt19937_64& rng) const
    {
        return prepare(inds, fitnesses, selection, rng)(rng);
    }

    template <SelectionPolicyConcept Selection>
    [[nodiscard]] auto
    prepare(const std::vector<Individual>& inds,
            const std::vector<Fitness>& fitnesses,
            const Selection& selection,
            std::mt19937_64& rng) const
    {
        constexpr std::size_t kUnpaired = static_cast<std::size_t>(-1);
        std::vector<std::size_t> partner(inds.size(), kUnpaired), paired;
        auto pair_up = [&](std::size_t a, std::size_t b) {
            partner[a] = b;
            partner[b] = a;
            paired.push_back(a);
            if (b != a) paired.push_back(b);
        };

        auto females = detail::individuals_of_sex(inds, Sex::Female);
        auto males   = detail::individuals_of_sex(inds, Sex::Male);
        if (!females.empty() && !males.empty()) {
            std::shuffle(females.begin(), females.end(), rng);
            std::shuffle(males.begin(), males.end(), rng);
            for (std::size_t k = 0; k < std::min(females.size(), males.size()); ++k)
                pair_up(females[k], males[k]);
        } else if (females.empty() && males.empty()) {
            std::vector<std::size_t> all(inds.size());
            std::iota(all.begin(), all.end(), std::size_t{0});
            std::shuffle(all.begin(), all.end(), rng);
            for (std::size_t k = 0; k + 1 < all.size(); k += 2)
                pair_up(all[k], all[k + 1]);
            if (all.size() == 1) pair_up(0, 0);
        }
        if (paired.empty())
            throw ExtinctionError("MonogamousMating: no pair can be formed");

        return [pick = detail::SubsetSelector(selection, std::move(paired), fitnesses),
                partner = std::move(partner), &inds]
               (std::mt19937_64& rng) mutable -> ParentPair {
            const std::size_t a = pick(rng), b = partner[a];
            if (inds[a].sex == Sex::Male) return { b, a };   // parent0 is the mother
            return { a, b };
        };
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// AssortativeMating — mate choice based on trait similarity.
// ─────────────────────────────────────────────────────────────────────────────
// After selecting a first parent by fitness, the second parent is chosen with
// fitnesses weighted by:
//   w_i * exp(-strength * |z_i - z_first|)
//
// i.e. the selection policy sees these products as the fitnesses.
//
// where z is the value of trait `trait_index`.  `strength` > 0 gives positive
// assortative mating (like mates with like), < 0 gives disassortative.
struct AssortativeMating {
    std::size_t trait_index = 0;  // which trait dimension to compare
    double strength = 1.0;        // positive = assortative, negative = disassortative

    [[nodiscard]] ParentPair
    operator()(const std::vector<Individual>& inds,
               const std::vector<Fitness>& fitnesses,
               std::mt19937_64& rng) const
    {
        return (*this)(inds, fitnesses, FitnessProportionate{}, rng);
    }

    template <SelectionPolicyConcept Selection>
    [[nodiscard]] ParentPair
    operator()(const std::vector<Individual>& inds,
               const std::vector<Fitness>& fitnesses,
               const Selection& selection,
               std::mt19937_64& rng) const
    {
        return prepare(inds, fitnesses, selection, rng)(rng);
    }

    template <SelectionPolicyConcept Selection>
    [[nodiscard]] auto
    prepare(const std::vector<Individual>& inds,
            const std::vector<Fitness>& fitnesses,
            const Selection& selection,
            std::mt19937_64& /*rng*/) const
    {
        return [this, &inds, &fitnesses, &selection,
                first = make_selector(selection, fitnesses)]
               (std::mt19937_64& rng) mutable -> ParentPair {
            const std::size_t p0 = first(rng);
            const double z0 = trait(inds[p0]);

            // The weights depend on the first parent, so this part is O(N)
            // for every offspring.
            std::vector<double> weights(inds.size());
            for (std::size_t i = 0; i < inds.size(); ++i)
                weights[i] = fitnesses[i] *
                             std::exp(-strength * std::abs(trait(inds[i]) - z0));
            return { p0, make_selector(selection, weights)(rng) };
        };
    }

private:
    [[nodiscard]] double trait(const Individual& ind) const noexcept {
        return trait_index < ind.traits.size() ? ind.traits[trait_index] : 0.0;
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// ClonalMating — purely asexual reproduction (no recombination partner).
// ─────────────────────────────────────────────────────────────────────────────
// Both haplotypes of the parent are copied intact, without meiosis, so
// heterozygosity is preserved (mutations are applied afterwards).  This is not
// the same as selfing, which halves heterozygosity each generation.
struct ClonalMating {
    [[nodiscard]] ParentPair
    operator()(const std::vector<Individual>& inds,
               const std::vector<Fitness>& fitnesses,
               std::mt19937_64& rng) const
    {
        return (*this)(inds, fitnesses, FitnessProportionate{}, rng);
    }

    template <SelectionPolicyConcept Selection>
    [[nodiscard]] ParentPair
    operator()(const std::vector<Individual>& inds,
               const std::vector<Fitness>& fitnesses,
               const Selection& selection,
               std::mt19937_64& rng) const
    {
        return prepare(inds, fitnesses, selection, rng)(rng);
    }

    template <SelectionPolicyConcept Selection>
    [[nodiscard]] auto
    prepare(const std::vector<Individual>& /*inds*/,
            const std::vector<Fitness>& fitnesses,
            const Selection& selection,
            std::mt19937_64& /*rng*/) const
    {
        return [pick = make_selector(selection, fitnesses)]
               (std::mt19937_64& rng) mutable -> ParentPair {
            const std::size_t p = pick(rng);
            return { p, p, /*clonal=*/true };
        };
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// SexualSelfingMating — sex-based outcrossing with optional selfing rate.
// ─────────────────────────────────────────────────────────────────────────────
// Combines SexualMating and SelfingMating for hermaphroditic organisms that
// can both self and outcross.  In hermaphroditic mode, any individual can be
// either parent; selfing happens at rate σ.
struct SexualSelfingMating {
    double selfing_rate = 0.0;
    bool   hermaphroditic = true;  // if false, uses strict male/female

    [[nodiscard]] ParentPair
    operator()(const std::vector<Individual>& inds,
               const std::vector<Fitness>& fitnesses,
               std::mt19937_64& rng) const
    {
        return (*this)(inds, fitnesses, FitnessProportionate{}, rng);
    }

    template <SelectionPolicyConcept Selection>
    [[nodiscard]] ParentPair
    operator()(const std::vector<Individual>& inds,
               const std::vector<Fitness>& fitnesses,
               const Selection& selection,
               std::mt19937_64& rng) const
    {
        return prepare(inds, fitnesses, selection, rng)(rng);
    }

    template <SelectionPolicyConcept Selection>
    [[nodiscard]] auto
    prepare(const std::vector<Individual>& inds,
            const std::vector<Fitness>& fitnesses,
            const Selection& selection,
            std::mt19937_64& rng) const
    {
        using Outcross = std::function<ParentPair(std::mt19937_64&)>;
        Outcross outcross;
        if (hermaphroditic)
            outcross = RandomMating{}.prepare(inds, fitnesses, selection, rng);
        else
            outcross = SexualMating{}.prepare(inds, fitnesses, selection, rng);

        return [pick = make_selector(selection, fitnesses), rate = selfing_rate,
                outcross = std::move(outcross)]
               (std::mt19937_64& rng) mutable -> ParentPair {
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            if (u01(rng) < rate) {
                const std::size_t p = pick(rng);
                return { p, p };
            }
            return outcross(rng);
        };
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Utility: assign sex to newborn individuals.
// ─────────────────────────────────────────────────────────────────────────────

/// Randomly assign Male/Female with a given sex ratio (proportion male).
inline void assign_sex(std::vector<Individual>& inds,
                       std::mt19937_64& rng,
                       double proportion_male = 0.5)
{
    std::bernoulli_distribution bd(proportion_male);
    for (auto& ind : inds) {
        ind.sex = bd(rng) ? Sex::Male : Sex::Female;
    }
}

/// Set all individuals to Hermaphrodite.
inline void assign_hermaphrodite(std::vector<Individual>& inds) {
    for (auto& ind : inds) {
        ind.sex = Sex::Hermaphrodite;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// MatingSystemConcept — formalises the mating system interface.
// ─────────────────────────────────────────────────────────────────────────────
template <typename MS>
concept MatingSystemConcept = requires(const MS ms,
                                        const std::vector<Individual>& inds,
                                        const std::vector<Fitness>& fit,
                                        std::mt19937_64& rng) {
    { ms(inds, fit, rng) } -> std::convertible_to<ParentPair>;
};

}  // namespace gensim
