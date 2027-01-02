// =============================================================================
// life_history.hpp — Generations that overlap.
//
// In the Wright–Fisher model every individual is replaced in each generation.
// With AdvancedSimulation::set_survival() some live on instead: each step,
// every individual survives with a chance that can depend on its age and its
// fitness, keeps its genome and its record, and is a year older.  The others
// are replaced by newborns, whose parents are drawn from everybody alive, in
// proportion to fitness times a fecundity that can depend on age.
//
//   Survival life;
//   life.rate = 0.8;                                  // four in five live on
//   life.max_age = 10;
//   life.fecundity = [](const Individual& who) { return who.age >= 2 ? 1.0 : 0.0; };
//   sim.set_survival(life);
//
// A step is then a season or a year, not a generation: a generation lasts
// generation_time() steps.  Individual::age counts the steps since birth.
//
// Without set_survival(), or with a rate of 0 and no `chance`, nothing
// changes: the results are those of the Wright–Fisher model, bit for bit.
//
// Expected, for a constant rate and no limit of age:
//   mean_age(), generation_time(), overlap_effective_size(), overlap_diversity()
// =============================================================================
#pragma once

#include "types.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace gensim {

struct Survival {
    /// Chance that an individual lives on into the next step.
    double rate = 0.0;

    /// Nobody lives on at this age or beyond.
    std::uint16_t max_age = std::numeric_limits<std::uint16_t>::max();

    /// The chance for one individual, in place of `rate`: from its record,
    /// with its age, and its fitness.  Values outside [0, 1] count as 0 or 1.
    std::function<double(const Individual&, Fitness)> chance{};

    /// What multiplies an individual's fitness when parents are chosen, such
    /// as 0 for those too young to breed.  Negative values count as 0.
    std::function<double(const Individual&)> fecundity{};

    /// Does anybody ever live on?
    [[nodiscard]] bool active() const noexcept { return rate > 0.0 || static_cast<bool>(chance); }

    [[nodiscard]] double chance_of(const Individual& who, Fitness fitness) const {
        if (who.age >= max_age) return 0.0;
        return std::clamp(chance ? chance(who, fitness) : rate, 0.0, 1.0);
    }

    void check() const {
        if (!(rate >= 0.0 && rate <= 1.0)) throw std::invalid_argument("The survival rate must be in [0, 1]");
    }
};

/// Give the individuals the ages of a population that has had the survival
/// `rate` for long: age a with probability (1 − rate) rate^a, below `max_age`.
inline void draw_ages(std::vector<Individual>& individuals, double rate, std::mt19937_64& rng,
                      std::uint16_t max_age = std::numeric_limits<std::uint16_t>::max()) {
    if (!(rate >= 0.0 && rate < 1.0)) throw std::invalid_argument("The survival rate must be in [0, 1)");
    std::geometric_distribution<unsigned> age(1.0 - rate);
    for (Individual& who : individuals) {
        unsigned a = age(rng);
        while (max_age > 0 && a >= max_age) a = age(rng);
        who.age = static_cast<std::uint16_t>(max_age > 0 ? a : 0);
    }
}

[[nodiscard]] inline double mean_age(const std::vector<Individual>& individuals) {
    if (individuals.empty()) return 0.0;
    double sum = 0.0;
    for (const Individual& who : individuals) sum += who.age;
    return sum / double(individuals.size());
}

/// Mean age where everybody survives a step with probability `rate`.
[[nodiscard]] inline double mean_age(double rate) noexcept { return rate / (1.0 - rate); }

/// Steps from the birth of a parent to the birth of its offspring, on
/// average, where parents are drawn from all ages alike.
[[nodiscard]] inline double generation_time(double rate) noexcept { return 1.0 / (1.0 - rate); }

/// The size of a Wright–Fisher population that loses variation as fast per
/// step: N / (1 − rate²).  Per generation it is N / (1 + rate).
[[nodiscard]] inline double overlap_effective_size(double N, double rate) noexcept {
    return N / (1.0 - rate * rate);
}

/// Expected diversity per site of neutral mutations at rate `mu` per site and
/// birth, once mutation and drift balance: 4 N mu / (1 + rate).
[[nodiscard]] inline double overlap_diversity(double N, double mu, double rate) noexcept {
    return 4.0 * N * mu / (1.0 + rate);
}

}  // namespace gensim
