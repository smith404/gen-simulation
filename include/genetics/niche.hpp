// =============================================================================
// niche.hpp — Niche construction: individuals change the environment that
// later generations are selected in.
//
//   Environment          a number for every deme, or for every cell of a grid
//                        on a Landscape, which lasts from one generation to
//                        the next
//   construct_niche()    lets the individuals of every generation change it
//   NicheFitness<Base>   fitness in which the worth of an allele depends on
//                        the environment where its carrier lives
//   niche_after()        the expected course in a large population, for
//                        checking a simulation against
//
// In generation g, fitness is evaluated in the environment that generations
// before g left.  Then the individuals of g change it, and reproduce.  What
// one generation does is felt by the next, so selection lags behind, and an
// allele that uses up what it needs overshoots its balance and swings around
// it.
//
// A fitness policy of your own can read the environment as well: keep the
// shared pointer, and take the record of the individual as a fourth argument,
//   fitness(storage, i, table, individual)  →  environment->at(individual).
// =============================================================================
#pragma once

#include "allele_table.hpp"
#include "fitness_model.hpp"
#include "space.hpp"
#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gensim {

// ─────────────────────────────────────────────────────────────────────────────
// Environment
// ─────────────────────────────────────────────────────────────────────────────
struct Environment {
    std::vector<double> state;       // one value per deme or cell

    double rest     = 0.0;           // where it settles if nobody changes it
    double recovery = 0.1;           // share of the way back to `rest` per generation

    // Cells: demes if `columns` is 0, otherwise a grid of columns × rows on `land`.
    std::size_t columns = 0, rows = 0;
    Landscape   land{};

    /// One value for each of `count` demes.  An individual without a deme is in the first.
    [[nodiscard]] static Environment demes(std::size_t count, double start, double rest, double recovery) {
        if (count == 0) throw std::invalid_argument("An environment needs at least one deme");
        Environment e;
        e.state.assign(count, start);
        e.rest = rest;
        e.recovery = check_recovery(recovery);
        return e;
    }

    /// One value for each cell of a grid laid over `land`.
    [[nodiscard]] static Environment grid(const Landscape& land, std::size_t columns, std::size_t rows,
                                          double start, double rest, double recovery) {
        if (columns == 0 || rows == 0 || !(land.width > 0.0) || !(land.height > 0.0))
            throw std::invalid_argument("A grid needs columns, rows and a landscape with sides above 0");
        Environment e;
        e.state.assign(columns * rows, start);
        e.rest = rest;
        e.recovery = check_recovery(recovery);
        e.columns = columns;
        e.rows = rows;
        e.land = land;
        return e;
    }

    [[nodiscard]] std::size_t cell_of(const Individual& ind) const noexcept {
        if (columns == 0) return ind.deme == kNoDeme ? 0 : std::min<std::size_t>(ind.deme, state.size() - 1);
        const auto along = [](double v, double side, std::size_t n) {
            return static_cast<std::size_t>(std::clamp(std::floor(v / side * double(n)), 0.0, double(n - 1)));
        };
        return along(ind.position.y, land.height, rows) * columns + along(ind.position.x, land.width, columns);
    }

    /// The environment where `ind` lives.
    [[nodiscard]] double at(const Individual& ind) const noexcept { return state[cell_of(ind)]; }

    /// A generation passes: every cell moves back towards `rest`, and changes
    /// by `gain` times the mean of effect(pop, i) among those who live there.
    template <typename Pop, typename Effect>
    void construct(const Pop& pop, const Effect& effect, double gain) {
        std::vector<double> sum(state.size(), 0.0);
        std::vector<std::size_t> count(state.size(), 0);
        const auto& inds = pop.individuals();
        for (std::size_t i = 0; i < inds.size(); ++i) {
            const std::size_t c = cell_of(inds[i]);
            sum[c] += effect(pop, i);
            ++count[c];
        }
        for (std::size_t c = 0; c < state.size(); ++c)
            state[c] += recovery * (rest - state[c]) + (count[c] ? gain * sum[c] / double(count[c]) : 0.0);
    }

private:
    static double check_recovery(double r) {
        if (!(r >= 0.0 && r <= 1.0)) throw std::invalid_argument("Recovery must be in [0, 1]");
        return r;
    }
};

/// An effect for Environment::construct(): the number of copies of `allele` at `site`.
[[nodiscard]] inline auto copies_of(SiteIndex site, AlleleID allele) {
    return [site, allele](const auto& pop, std::size_t i) {
        return double(pop.storage().get(2 * i, site) == allele) + double(pop.storage().get(2 * i + 1, site) == allele);
    };
}

/// Let every generation of `sim` change `environment`, after its fitness is
/// known and before it reproduces.  Hooks already set are kept.
template <typename Sim, typename Effect>
void construct_niche(Sim& sim, std::shared_ptr<Environment> environment, Effect effect, double gain) {
    if (!environment || environment->state.empty())
        throw std::invalid_argument("construct_niche() needs an environment with at least one cell");
    auto before = std::move(sim.events().on_post_fitness);
    sim.events().on_post_fitness =
        [before = std::move(before), environment = std::move(environment), effect = std::move(effect), gain]
        (Generation g, const auto& pop) {
            if (before) before(g, pop);
            environment->construct(pop, effect, gain);
        };
}

// ─────────────────────────────────────────────────────────────────────────────
// NicheFitness — the worth of an allele depends on the environment.
//
// Where the environment is E, the allele has the selection coefficient
// s = slope × (E − threshold): two copies multiply the fitness of `base` by
// 1 + s, one copy by 1 + h s.  Negative factors count as 0.
// ─────────────────────────────────────────────────────────────────────────────
template <typename Base = NeutralFitness>
struct NicheFitness {
    Base base{};
    std::shared_ptr<const Environment> environment{};

    SiteIndex site      = 0;
    AlleleID  allele    = kRefAllele;
    double    slope     = 0.0;
    double    threshold = 0.0;
    double    h         = 0.5;

    template <typename Storage>
    [[nodiscard]] Fitness operator()(const Storage& storage, std::size_t ind, const AlleleTable& table,
                                     const Individual& who) const
    {
        const Fitness w = base(storage, ind, table);
        const int copies = int(storage.get(2 * ind, site) == allele) + int(storage.get(2 * ind + 1, site) == allele);
        if (copies == 0 || !environment) return w;
        const double s = slope * (environment->at(who) - threshold);
        return w * std::max(0.0, 1.0 + (copies == 2 ? s : h * s));
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Expectation
// ─────────────────────────────────────────────────────────────────────────────
struct NicheState {
    double frequency   = 0.0;     // of the allele
    double environment = 0.0;
};

/// The allele's frequency and the environment a generation later, in one
/// large population that mates at random, when the allele both changes the
/// environment (copies_of, with `gain`) and is selected by it (NicheFitness).
[[nodiscard]] inline NicheState niche_after(NicheState now, double slope, double threshold, double h,
                                            double gain, double rest, double recovery)
{
    const double p = now.frequency, q = 1.0 - p;
    const double s = slope * (now.environment - threshold);
    const double w2 = std::max(0.0, 1.0 + s), w1 = std::max(0.0, 1.0 + h * s);
    const double mean = p * p * w2 + 2.0 * p * q * w1 + q * q;
    NicheState next;
    next.frequency = mean > 0.0 ? (p * p * w2 + p * q * w1) / mean : p;
    next.environment = now.environment + recovery * (rest - now.environment) + gain * 2.0 * p;
    return next;
}

}  // namespace gensim
