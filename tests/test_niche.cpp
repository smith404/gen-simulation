// =============================================================================
// test_niche.cpp — Checks on niche construction: an environment that the
// individuals change and that selects among them.
// No framework needed; exits non-zero on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -o test_niche tests/test_niche.cpp
//   ./test_niche
//
// All seeds are fixed, so results are reproducible.
// =============================================================================
#include "genetics/gensim.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gensim;

static int g_checks = 0, g_failures = 0;

static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_failures; std::printf("FAIL: %s\n", what.c_str()); }
}

static void check_near(double got, double want, double tol, const std::string& what) {
    check(std::abs(got - want) <= tol,
          what + ": got " + std::to_string(got) + ", want " + std::to_string(want) + " +/- " + std::to_string(tol));
}

template <typename Error, typename F>
static bool throws(F f) {
    try { f(); } catch (const Error&) { return true; } catch (...) {}
    return false;
}

struct NoMutation {
    template <typename Storage>
    void operator()(Storage&, AlleleTable&, Generation, std::mt19937_64&) const {}
};

static void put(DenseHaplotypes& s, std::size_t h, std::size_t site, AlleleID a) { s.hap_ptr(h)[site] = a; }
static void put(SparseVariants& s, std::size_t h, std::size_t site, AlleleID a) { s.set(h, site, a); }

template <typename Pop>
static double frequency(const Pop& pop, SiteIndex site, AlleleID a) {
    std::size_t copies = 0;
    for (std::size_t h = 0; h < 2 * pop.size(); ++h) copies += pop.storage().get(h, site) == a;
    return double(copies) / double(2 * pop.size());
}

// ── The environment itself ──────────────────────────────────────────────────
static void test_environment() {
    using Pop = Population<DenseHaplotypes, NoMutation, MultiBreakpoint, NeutralFitness>;
    AlleleTable table;
    const AlleleID a = table.new_allele({});
    Pop pop(6, 4, {}, {1.0}, {}, table);
    for (std::size_t i = 0; i < 6; ++i) pop.individuals()[i].deme = static_cast<DemeID>(i < 4 ? 0 : 1);
    for (const std::size_t h : {0u, 1u, 2u, 8u}) put(pop.storage(), h, 2, a);       // deme 0: 3 copies among 4; deme 1: 1 among 2

    Environment e = Environment::demes(3, 1.0, 2.0, 0.5);
    e.construct(pop, copies_of(2, a), 0.4);
    check_near(e.state[0], 1.0 + 0.5 + 0.4 * 0.75, 1e-12, "a deme changes by the mean effect of those who live there");
    check_near(e.state[1], 1.0 + 0.5 + 0.4 * 0.5, 1e-12, "each deme by its own");
    check_near(e.state[2], 1.5, 1e-12, "an empty deme only recovers");
    check(e.at(pop.individuals()[0]) == e.state[0] && e.at(pop.individuals()[5]) == e.state[1], "individuals live in their deme");
    Individual nowhere, beyond;
    beyond.deme = 7;
    check(e.cell_of(nowhere) == 0 && e.cell_of(beyond) == 2, "individuals without a deme, or beyond the last");
    for (int g = 0; g < 200; ++g) e.construct(pop, [](const Pop&, std::size_t) { return 0.0; }, 0.4);
    check_near(e.state[0], 2.0, 1e-9, "left alone, the environment returns to rest");

    const Landscape land{10.0, 4.0};
    Environment g = Environment::grid(land, 5, 2, 0.0, 0.0, 0.0);
    const double xs[6] = {0.5, 1.9, 2.1, 9.9, 10.0, 3.0}, ys[6] = {0.1, 1.9, 2.1, 3.9, 4.0, 0.0};
    const std::size_t cells[6] = {0, 0, 6, 9, 9, 1};
    bool placed = true;
    for (std::size_t i = 0; i < 6; ++i) {
        pop.individuals()[i].position = {xs[i], ys[i]};
        placed = placed && g.cell_of(pop.individuals()[i]) == cells[i];
    }
    check(placed && g.state.size() == 10, "individuals live in the cell of their place");
    g.construct(pop, [](const Pop&, std::size_t i) { return double(i); }, 1.0);
    check(g.state[0] == 0.5 && g.state[6] == 2.0 && g.state[9] == 3.5 && g.state[1] == 5.0 && g.state[2] == 0.0, "cells change by those who live in them");

    check(throws<std::invalid_argument>([] { (void)Environment::demes(0, 0, 0, 0.1); }) &&
          throws<std::invalid_argument>([] { (void)Environment::demes(2, 0, 0, 1.5); }) &&
          throws<std::invalid_argument>([&] { (void)Environment::grid(land, 0, 2, 0, 0, 0.1); }), "invalid environments are refused");

    // The expectation by hand
    const NicheState next = niche_after({0.25, 1.0}, 1.0, 0.5, 0.5, -0.05, 1.0, 0.1);
    // s = 0.5: fitness 1.5, 1.25, 1
    const double mean = 0.0625 * 1.5 + 0.375 * 1.25 + 0.5625;
    check_near(next.frequency, (0.0625 * 1.5 + 0.1875 * 1.25) / mean, 1e-12, "expected frequency");
    check_near(next.environment, 1.0 - 0.05 * 0.5, 1e-12, "expected environment");
}

// ── Feedback: an allele that uses up what it needs ──────────────────────────
template <typename Storage>
static void test_feedback(const std::string& backend) {
    using Fit = NicheFitness<>;
    using Pop = Population<Storage, NoMutation, MultiBreakpoint, Fit>;
    const std::size_t N = 20000;
    const SiteIndex site = 3;
    const double slope = 1.0, threshold = 0.5, h = 0.5, rest = 1.0, recovery = 0.1;

    struct Course { std::vector<double> p, e; };
    auto simulate = [&](double gain, Generation generations, std::size_t threads, bool second_hook) {
        AlleleTable table;
        const AlleleID user = table.new_allele({});
        auto env = std::make_shared<Environment>(Environment::demes(1, rest, rest, recovery));
        Fit fit;
        fit.environment = env;
        fit.site = site; fit.allele = user; fit.slope = slope; fit.threshold = threshold; fit.h = h;
        Pop pop(N, 8, {}, {1.0}, fit, table);
        for (std::size_t k = 0; k < 2 * N / 20; ++k) put(pop.storage(), 20 * k, site, user);            // 5%
        AdvancedSimulation<Pop> sim(pop, 21);
        std::size_t calls = 0;
        if (second_hook) sim.events().on_post_fitness = [&calls](Generation, const Pop&) { ++calls; };
        construct_niche(sim, env, copies_of(site, user), gain);
        if (threads) sim.set_threads(threads);
        Course course;
        for (Generation g = 0; g < generations; ++g) {
            course.p.push_back(frequency(pop, site, user));
            course.e.push_back(env->state[0]);
            sim.run(1);
        }
        if (second_hook) check(calls == generations, backend + ": a hook set before is still called");
        return course;
    };
    auto expect = [&](double gain, Generation generations) {
        Course course;
        NicheState now{0.05, rest};
        for (Generation g = 0; g < generations; ++g) {
            course.p.push_back(now.frequency);
            course.e.push_back(now.environment);
            now = niche_after(now, slope, threshold, h, gain, rest, recovery);
        }
        return course;
    };

    // The allele lowers the environment, and is favoured while the environment is above 0.5.
    // The two balance at p = (rest − threshold) × recovery / (−2 gain) = 0.5.
    const double gain = -0.05;
    const Course want = expect(gain, 200), got = simulate(gain, 200, 0, true);
    double worst_p = 0, worst_e = 0;
    for (std::size_t g = 0; g < want.p.size(); ++g) {
        worst_p = std::max(worst_p, std::abs(got.p[g] - want.p[g]));
        worst_e = std::max(worst_e, std::abs(got.e[g] - want.e[g]));
    }
    check(worst_p < 0.04 && worst_e < 0.02, backend + ": frequency and environment follow the expectation: off by at most " +
          std::to_string(worst_p) + " and " + std::to_string(worst_e));

    const auto peak = std::size_t(std::max_element(got.p.begin(), got.p.end()) - got.p.begin());
    const auto trough = std::size_t(std::min_element(got.p.begin() + long(peak), got.p.end()) - got.p.begin());
    check(got.p[peak] > 0.6 && peak < 60, backend + ": the allele overshoots its balance of 0.5: " + std::to_string(got.p[peak]) +
          " in generation " + std::to_string(peak));
    check(got.p[trough] < 0.48 && trough > peak, backend + ": and falls below it afterwards: " + std::to_string(got.p[trough]));
    const auto lowest = std::size_t(std::min_element(got.e.begin(), got.e.end()) - got.e.begin());
    check(lowest > peak && got.e[lowest] < threshold - 0.1, backend + ": the environment is at its worst after the allele is at its most: generation " +
          std::to_string(lowest) + " after " + std::to_string(peak));
    check_near(got.p.back(), 0.5, 0.08, backend + ": the swings die down towards the balance");
    check_near(got.e.back(), threshold, 0.05, backend + ": where the allele is neither good nor bad");

    // An allele that does not change the environment just spreads.
    const Course inert = simulate(0.0, 60, 0, false);
    check(inert.p.back() > 0.97 && inert.e.back() == rest, backend + ": without an effect on the environment the allele takes over");

    // An allele that improves what it needs: the more there are, the better for it.
    {
        const Course builder = simulate(0.05, 40, 0, false), plain = simulate(0.0, 40, 0, false);
        check(builder.e[30] > rest + 0.2 && builder.p[12] > plain.p[12] + 0.02,
              backend + ": an allele that improves its environment spreads faster: " + std::to_string(builder.p[12]) + " against " + std::to_string(plain.p[12]));
    }

    const Course again = simulate(gain, 50, 0, false), first = simulate(gain, 50, 0, false);
    check(again.p == first.p && again.e == first.e, backend + ": repeatable");
    const Course threads = simulate(gain, 50, 3, false), threads_again = simulate(gain, 50, 3, false);
    check(threads.p == threads_again.p && std::abs(threads.p[40] - want.p[40]) < 0.04, backend + ": on several threads");
}

// ── Demes and places of their own ───────────────────────────────────────────
static void test_local() {
    using Fit = NicheFitness<>;
    using Pop = Population<DenseHaplotypes, NoMutation, MultiBreakpoint, Fit>;
    const std::size_t N = 4000;
    const SiteIndex site = 1;

    // Two demes that exchange nobody.  The allele is useful only where the environment is above 0.5,
    // and only the first deme starts there.
    {
        AlleleTable table;
        const AlleleID a = table.new_allele({});
        auto env = std::make_shared<Environment>(Environment::demes(2, 0.0, 0.0, 0.0));
        env->state = {1.0, 0.0};
        Fit fit;
        fit.environment = env; fit.site = site; fit.allele = a; fit.slope = 0.6; fit.threshold = 0.5;
        Pop pop(N, 4, {}, {1.0}, fit, table);
        for (std::size_t h = 0; h < 2 * N; h += 2) put(pop.storage(), h, site, a);          // half everywhere
        AdvancedSimulation<Pop> sim(pop, 31);
        sim.set_migration(DemeAssignment(N, 2), MigrationMatrix::island_model(2, 0.0));
        construct_niche(sim, env, copies_of(site, a), 0.0);
        sim.run(40);
        std::size_t copies[2] = {0, 0}, size[2] = {0, 0};
        for (std::size_t i = 0; i < N; ++i) {
            const DemeID d = pop.individuals()[i].deme;
            ++size[d];
            copies[d] += (pop.storage().get(2 * i, site) == a) + (pop.storage().get(2 * i + 1, site) == a);
        }
        const double p0 = double(copies[0]) / double(2 * size[0]), p1 = double(copies[1]) / double(2 * size[1]);
        check(p0 > 0.95 && p1 < 0.05, "each deme selects by its own environment: " + std::to_string(p0) + " and " + std::to_string(p1));
    }

    // In space: the allele is used up where its carriers live.
    {
        using Rec = WithRules<MultiBreakpoint, Dispersal>;
        using SPop = Population<DenseHaplotypes, NoMutation, Rec, Fit>;
        const Landscape land{20.0, 1.0};
        AlleleTable table;
        const AlleleID a = table.new_allele({});
        auto env = std::make_shared<Environment>(Environment::grid(land, 20, 1, 1.0, 1.0, 0.05));
        Fit fit;
        fit.environment = env; fit.site = site; fit.allele = a; fit.slope = 1.0; fit.threshold = 0.5;
        Dispersal how;
        how.land = land;
        how.sigma = 0.2;
        SPop pop(N, 4, {}, Rec{{1.0}, how}, fit, table);
        std::mt19937_64 rng(3);
        scatter(pop.individuals(), land, rng);
        for (std::size_t i = 0; i < N; ++i)                       // carriers on the left half only
            if (pop.individuals()[i].position.x < 10.0) { put(pop.storage(), 2 * i, site, a); put(pop.storage(), 2 * i + 1, site, a); }
        AdvancedSimulation<SPop, FitnessProportionate, NearbyMating> sim(pop, 32, {}, NearbyMating{land, 0.5});
        const LocalCompetition c{land, 0.5, 50.0};
        sim.events().on_pre_selection_mut = [c](Generation, SPop& p) { compete(p, c); };
        construct_niche(sim, env, copies_of(site, a), -0.05);
        sim.run(8);
        double left = 0, right = 0;
        for (std::size_t c2 = 0; c2 < 8; ++c2) { left += env->state[c2] / 8; right += env->state[19 - c2] / 8; }
        check(left < 0.5 && right > 0.95, "the environment changes where the carriers live: " + std::to_string(left) + " and " + std::to_string(right));
    }

    AlleleTable table;
    Pop pop(10, 4, {}, {1.0}, Fit{}, table);
    AdvancedSimulation<Pop> sim(pop, 1);
    check(throws<std::invalid_argument>([&] { construct_niche(sim, std::shared_ptr<Environment>{}, copies_of(0, 1), 0.1); }),
          "an environment is needed");
    sim.run(3);
    check(pop.mean_fitness() == 1.0, "without an environment the fitness is that of the base");
}

int main() {
    test_environment();
    test_feedback<DenseHaplotypes>("Dense");
    test_feedback<SparseVariants>("Sparse");
    test_local();

    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
