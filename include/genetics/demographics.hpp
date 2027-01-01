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
// =============================================================================
#pragma once

#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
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

}  // namespace gensim
