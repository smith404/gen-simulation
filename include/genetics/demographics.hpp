// =============================================================================
// demographics.hpp — Demographic events and population-size schedules.
//
// Supports:
//   - Instantaneous size changes (bottlenecks, expansions)
//   - Exponential growth phases
//   - Arbitrary N(t) via a schedule of events
//
// Usage:
//   DemographicSchedule sched;
//   sched.add_size_change(50, 200);           // at gen 50, set N = 200
//   sched.add_exponential_growth(100, 0.01);  // from gen 100, grow at r=0.01
//   sched.add_size_change(200, 1000);         // at gen 200, snap back to 1000
//   sim.set_demographics(sched);              // AdvancedSimulation applies it
//
// Each event holds until the next one.  size_at(gen, initial_N) is the number
// of offspring produced in generation step `gen`.
//
// Instead of a schedule, PopulationDynamics lets the size follow from the
// fitness of the individuals, up to a carrying capacity:
//   sim.set_dynamics({.capacity = 1000, .growth = 2.0});
// =============================================================================
#pragma once

#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <random>
#include <stdexcept>
#include <variant>
#include <vector>

namespace gensim {

// ── Event types ─────────────────────────────────────────────────────────────

/// Instantaneous population-size change.
struct SizeChangeEvent {
    Generation when;
    std::size_t new_N;
};

/// Begin exponential growth: N(t) = N_start * exp(rate * (t - when)).
/// Growth continues until the next event overrides it.
struct ExponentialGrowthEvent {
    Generation when;
    double     rate;       // per-generation growth rate (can be negative for decline)
    std::size_t base_N;    // N at generation `when`; 0 = the size reached by then
};

using DemoEvent = std::variant<SizeChangeEvent, ExponentialGrowthEvent>;

// ── DemographicSchedule ─────────────────────────────────────────────────────

class DemographicSchedule {
public:
    DemographicSchedule() = default;

    /// Add an instantaneous size change at generation `when`.
    void add_size_change(Generation when, std::size_t new_N) {
        events_.push_back(SizeChangeEvent{when, new_N});
        sort_events();
    }

    /// Add exponential growth starting at generation `when`.
    /// `base_N` is the population size at the start of growth;
    /// if set to 0, it is the size the schedule has reached by then.
    void add_exponential_growth(Generation when, double rate,
                                 std::size_t base_N = 0)
    {
        events_.push_back(ExponentialGrowthEvent{when, rate, base_N});
        sort_events();
    }

    /// Add a bottleneck: shrink to bottleneck_N for `duration` generations
    /// starting at `when`, then restore to `restore_N`.  Shorthand for two
    /// size changes.
    void add_bottleneck(Generation when, std::size_t bottleneck_N,
                        Generation duration, std::size_t restore_N)
    {
        add_size_change(when, bottleneck_N);
        add_size_change(when + duration, restore_N);
    }

    /// Population size at generation `gen`, for a population that had
    /// `initial_N` individuals before the first event.  Always at least 1.
    /// Depends only on its arguments, so it may be called for any generation
    /// in any order; do not feed the previous result back in as `initial_N`.
    [[nodiscard]] std::size_t size_at(Generation gen, std::size_t initial_N) const
    {
        // The size is base * exp(rate * (t - start)) since the latest event.
        std::size_t base  = initial_N;
        double      rate  = 0.0;
        Generation  start = 0;

        for (const auto& ev : events_) {
            if (const auto* change = std::get_if<SizeChangeEvent>(&ev)) {
                if (change->when > gen) break;
                base  = change->new_N;
                rate  = 0.0;
                start = change->when;
            } else {
                const auto& growth = std::get<ExponentialGrowthEvent>(ev);
                if (growth.when > gen) break;
                base  = growth.base_N > 0 ? growth.base_N
                                          : grow(base, rate, growth.when - start);
                rate  = growth.rate;
                start = growth.when;
            }
        }
        return grow(base, rate, gen - start);
    }

    [[nodiscard]] bool empty() const noexcept { return events_.empty(); }

private:
    std::vector<DemoEvent> events_;

    void sort_events() {
        // Stable: of two events in the same generation, the one added last wins.
        std::stable_sort(events_.begin(), events_.end(), [](auto& a, auto& b) {
            auto when = [](auto& ev) -> Generation {
                return std::visit([](auto& e){ return e.when; }, ev);
            };
            return when(a) < when(b);
        });
    }

    static std::size_t grow(std::size_t base, double rate, Generation dt) {
        if (rate == 0.0) return std::max(base, std::size_t{1});
        const double n = std::round(static_cast<double>(base) *
                                    std::exp(rate * static_cast<double>(dt)));
        if (!(n < 1e15))
            throw std::overflow_error("DemographicSchedule: population size overflow");
        return std::max(static_cast<std::size_t>(n), std::size_t{1});
    }
};

// ── PopulationDynamics ──────────────────────────────────────────────────────
/// Population size that follows from fitness.  Fitness is then absolute: an
/// individual of fitness w leaves `growth` × w offspring on average while the
/// population is small, and fewer as it nears the carrying capacity.
///
/// With hard selection a population of lower mean fitness is smaller, and one
/// that cannot replace itself (growth × mean fitness < 1) shrinks until nobody
/// is left.  With soft selection the size does not depend on fitness, which
/// then only decides who the parents are.
struct PopulationDynamics {
    enum class Crowding {
        Ceiling,        // no effect of density below the capacity
        BevertonHolt,   // offspring numbers fall smoothly as the population fills up
    };

    std::size_t capacity   = 1000;   // K: the most individuals there can be
    double      growth     = 2.0;    // offspring per individual of fitness 1, uncrowded
    Crowding    crowding   = Crowding::BevertonHolt;
    bool        hard       = true;   // hard selection; false: soft
    bool        stochastic = true;   // Poisson number of offspring; false: the expected number

    /// Throws std::invalid_argument unless the values make sense.
    void check() const {
        if (capacity == 0) throw std::invalid_argument("PopulationDynamics: the capacity must be at least 1");
        if (!(growth > 0.0 && std::isfinite(growth)))
            throw std::invalid_argument("PopulationDynamics: growth must be a positive number");
    }

    /// Expected number of offspring of a population, or a deme, with these
    /// fitnesses, before the capacity cuts it off.
    ///
    /// Beverton–Holt: n × growth × w̄ / (1 + n (growth − 1) / capacity), which
    /// for w̄ = 1 settles at the capacity, and for lower mean fitness at
    /// capacity × (growth × w̄ − 1) / (growth − 1).
    [[nodiscard]] double expected_size(const std::vector<Fitness>& fitnesses) const {
        const double n = static_cast<double>(fitnesses.size());
        const double total = std::accumulate(fitnesses.begin(), fitnesses.end(), 0.0);
        if (!(total > 0.0)) return 0.0;                 // nobody can reproduce
        double expected = growth * (hard ? total : n);
        if (crowding == Crowding::BevertonHolt && growth > 1.0)
            expected /= 1.0 + n * (growth - 1.0) / static_cast<double>(capacity);
        return expected;
    }

    /// Number of offspring to produce: 0 to `capacity`.
    [[nodiscard]] std::size_t next_size(const std::vector<Fitness>& fitnesses,
                                        std::mt19937_64& rng) const {
        const double expected = expected_size(fitnesses);
        if (!(expected > 0.0)) return 0;
        const double cap = static_cast<double>(capacity);
        if (!stochastic) return static_cast<std::size_t>(std::min(std::round(expected), cap));
        if (expected > 1e9) return capacity;            // far beyond any capacity worth simulating
        return std::min(std::poisson_distribution<std::size_t>(expected)(rng), capacity);
    }
};

}  // namespace gensim
