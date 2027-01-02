// =============================================================================
// test_epigenetics.cpp — Checks on epigenetic marks: how often they arise and
// how long they last, that a population with them follows a changing
// environment, and that mutations take their place when it stays.
// No framework needed; exits non-zero on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -o test_epigenetics tests/test_epigenetics.cpp
//   ./test_epigenetics
//
// All seeds are fixed, so results are reproducible.
// =============================================================================
#include "genetics/gensim.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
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

static void put(DenseHaplotypes& s, std::size_t h, std::size_t site, AlleleID a) { s.hap_ptr(h)[site] = a; }
static void put(SparseVariants& s, std::size_t h, std::size_t site, AlleleID a) { s.set(h, site, a); }

static std::vector<SiteIndex> every(SiteIndex from, SiteIndex to, SiteIndex step = 1) {
    std::vector<SiteIndex> sites;
    for (SiteIndex s = from; s < to; s += step) sites.push_back(s);
    return sites;
}

// ── How many copies are marked, and for how long ────────────────────────────
template <typename Storage>
static void test_turnover(const std::string& backend) {
    using Mut = Epimutation<BernoulliInfiniteAlleles>;
    using Pop = Population<Storage, Mut, MultiBreakpoint, NeutralFitness>;
    const std::size_t N = 400, L = 40;

    check_near(mark_share_expected(0.02, 0.0, 5), 0.1 / 1.1, 1e-12, backend + ": expected share, marks of a fixed age");
    check_near(mark_share_expected(0.01, 0.03, 0), 0.25, 1e-12, backend + ": expected share, marks lost by chance");
    check(mark_share_expected(0.0, 0.1, 3) == 0.0 && mark_share_expected(0.1, 0.0, 0) == 1.0, backend + ": expected share, limits");

    auto settle = [&](double rate, double loss, Generation lifetime, const std::string& what) {
        AlleleTable table;
        Mut mut;
        mut.base.mu = 0.0;
        mut.sites = every(10, 30);
        mut.rate = rate; mut.loss = loss; mut.lifetime = lifetime;
        Pop pop(N, L, mut, {2.0}, {}, table);
        AdvancedSimulation<Pop> sim(pop, 17);
        sim.run(150);
        double share = 0;
        bool young = true, inside = true;
        for (Generation g = 150; g < 250; ++g) {
            sim.run(1);
            const Mut& policy = pop.mutation_policy();
            share += policy.share_marked(pop.storage()) / 100;
            for (std::size_t h = 0; h < 2 * N; ++h)
                for (SiteIndex s = 0; s < L; ++s) {
                    const AlleleID a = pop.storage().get(h, s);
                    if (a == kRefAllele) continue;
                    inside = inside && policy.is_mark(a) && s >= 10 && s < 30;
                    young = young && (lifetime == 0 || g - table[a].origin_gen < lifetime);          // made in generation g at the latest
                }
        }
        check_near(share, mark_share_expected(rate, loss, lifetime), 0.012, backend + ": share of marked copies, " + what);
        check(inside, backend + ": marks only at their sites, " + what);
        check(young, backend + ": no mark is older than allowed, " + what);
        check(table.size() == 1 + (lifetime ? lifetime + 1 : 1), backend + ": the allele table does not grow, " + what);
    };
    settle(0.02, 0.0, 5, "fixed age");
    settle(0.01, 0.03, 0, "lost by chance");
    settle(0.03, 0.05, 8, "both");

    // Marks are inherited, and gone when their time is up.
    {
        AlleleTable table;
        Mut mut;
        mut.base.mu = 0.0;
        mut.sites = {5};
        mut.rate = 0.0;
        mut.lifetime = 3;
        Pop pop(N, L, mut, {2.0}, {}, table);
        const AlleleID mark = pop.mutation_policy().allele_for(table, 0);
        for (std::size_t h = 0; h < 2 * N; h += 2) put(pop.storage(), h, 5, mark);
        check(pop.mutation_policy().is_mark(mark) && !pop.mutation_policy().is_mark(kRefAllele) && table[mark].label == "epimark",
              backend + ": marks to begin with");
        AdvancedSimulation<Pop> sim(pop, 18);
        std::vector<double> share;
        for (int g = 0; g < 5; ++g) { sim.run(1); share.push_back(pop.mutation_policy().share_marked(pop.storage())); }
        // Generations 0, 1 and 2 pass them on; the offspring of generation 3 lose them.
        check_near(share[0], 0.5, 0.06, backend + ": marks are inherited");

        // A policy made anew, as after a checkpoint, finds the marks in the table.
        Mut anew = mut;
        const std::size_t entries = table.size();
        check(!anew.is_mark(mark) && anew.allele_for(table, 0) == mark && anew.is_mark(mark) && table.size() == entries,
              backend + ": marks are found again in a table that has them");
        Mut other = mut;
        other.lifetime = 9;
        check(throws<std::logic_error>([&] { (void)other.allele_for(table, 0); }), backend + ": marks of another lifetime under the same label are refused");
        other.label = "other";
        check(other.allele_for(table, 0) != mark && table.size() == entries + 10 && !other.is_mark(mark), backend + ": marks with another label are a kind of their own");
        check(share[1] > 0.4 && share[2] > 0.4 && share[3] == 0.0 && share[4] == 0.0, backend + ": and removed when their time is up");
    }

    // Mutations at a site for marks are left alone, and marks have the effect given.
    {
        AlleleTable table;
        const AlleleID dna = table.new_allele({0, 0.0, 0.5, "dna"});
        Mut mut;
        mut.base.mu = 0.0;
        mut.sites = {5, 6};
        mut.rate = 1.0;
        mut.effect = 0.25;
        mut.dominance = 0.3;
        Pop pop(50, L, mut, {2.0}, {}, table);
        for (std::size_t h = 0; h < 100; ++h) put(pop.storage(), h, 5, dna);
        AdvancedSimulation<Pop> sim(pop, 19);
        sim.run(3);
        bool kept = true, marked = true;
        for (std::size_t h = 0; h < 100; ++h) {
            kept = kept && pop.storage().get(h, 5) == dna;
            const AlleleID a = pop.storage().get(h, 6);
            marked = marked && pop.mutation_policy().is_mark(a) && table[a].sel_coeff == 0.25 && table[a].dominance_h == 0.3;
        }
        check(kept, backend + ": a mutation at a site for marks is left alone");
        check(marked, backend + ": with a rate of 1 every copy is marked, with the effect given");
    }

    // Two kinds of marks, and the DNA still mutates.
    {
        using Two = Epimutation<Epimutation<BernoulliInfiniteAlleles>>;
        using Pop2 = Population<Storage, Two, MultiBreakpoint, NeutralFitness>;
        AlleleTable table;
        Two mut;
        mut.base.base.mu = 1e-3;
        mut.base.sites = every(0, 10);  mut.base.rate = 0.05; mut.base.lifetime = 4; mut.base.label = "up";   mut.base.effect = 0.5;
        mut.sites = every(10, 20);      mut.rate = 0.02;      mut.loss = 0.1;        mut.label = "down";       mut.effect = -0.5;
        Pop2 pop(N, L, mut, {2.0}, {}, table);
        AdvancedSimulation<Pop2> sim(pop, 20);
        sim.run(120);
        const Two& policy = pop.mutation_policy();
        check_near(policy.base.share_marked(pop.storage()), mark_share_expected(0.05, 0.0, 4), 0.03, backend + ": first kind of marks");
        check_near(policy.share_marked(pop.storage()), mark_share_expected(0.02, 0.1, 0), 0.03, backend + ": second kind of marks");
        std::size_t dna = 0;
        for (std::size_t h = 0; h < 2 * N; ++h)
            for (SiteIndex s = 20; s < L; ++s) dna += pop.storage().get(h, s) != kRefAllele;
        check(dna > 100, backend + ": the DNA mutates as well");
    }

    // Refused
    {
        AlleleTable table;
        Mut mut;
        mut.sites = {L};
        Pop pop(10, L, mut, {1.0}, {}, table);
        AdvancedSimulation<Pop> sim(pop, 1);
        check(throws<std::out_of_range>([&] { sim.run(1); }), backend + ": a site outside the genome is refused");
        Mut wrong;
        wrong.sites = {1};
        wrong.rate = 1.5;
        AlleleTable other;
        Pop pop2(10, L, wrong, {1.0}, {}, other);
        AdvancedSimulation<Pop> sim2(pop2, 1);
        check(throws<std::invalid_argument>([&] { sim2.run(1); }) && throws<std::invalid_argument>([] { (void)mark_share_expected(2.0, 0.0, 0); }),
              backend + ": a rate above 1 is refused");
    }

    // Repeatable; with the genealogy recorded, and on several threads, the same.
    {
        auto run = [&](bool trees, std::size_t threads) {
            AlleleTable table;
            Mut mut;
            mut.base.mu = 1e-4;
            mut.sites = every(0, 40, 4);
            mut.rate = 0.05; mut.lifetime = 6; mut.loss = 0.02;
            Pop pop(100, L, mut, {2.0}, {}, table);
            AdvancedSimulation<Pop> sim(pop, 23);
            if (trees) sim.enable_tree_sequence();
            if (threads) sim.set_threads(threads);
            sim.run(40);
            std::vector<AlleleID> all;
            for (std::size_t h = 0; h < 200; ++h)
                for (SiteIndex s = 0; s < L; ++s) all.push_back(pop.storage().get(h, s));
            if (trees) check(sim.tree_sequence().mutations.size() > 100, backend + ": marks are in the genealogy as mutations");
            return all;
        };
        const auto once = run(false, 0);
        check(once == run(false, 0) && once == run(true, 0), backend + ": repeatable, with or without the genealogy");
        check(run(false, 3) == run(false, 3), backend + ": repeatable on several threads");
    }
}

// ── A changing environment ──────────────────────────────────────────────────
// A trait under stabilising selection, with an optimum that swings between −3 and 3.
template <typename Storage>
static void test_tracking(const std::string& backend) {
    using Mut = Epimutation<Epimutation<DFEMutation>>;
    using Pop = Population<Storage, Mut, MultiBreakpoint, NeutralFitness>;
    const std::size_t N = 400, L = 60;

    struct Result { double gap, fitness, correlation; };
    auto follow = [&](double mark_rate, double dna_rate) {
        AlleleTable table;
        Mut mut;
        mut.base.base = DFEMutation{dna_rate, NormalDFE{0.0, 0.5}, 0.5};
        mut.base.sites = every(0, 20);  mut.base.rate = mark_rate; mut.base.lifetime = 8; mut.base.label = "up";   mut.base.effect = 0.25;
        mut.sites = every(20, 40);      mut.rate = mark_rate;      mut.lifetime = 8;      mut.label = "down";       mut.effect = -0.25;
        Pop pop(N, L, mut, {2.0}, {}, table);
        AdvancedSimulation<Pop> sim(pop, 41);
        const MovingOptimumSchedule optimum{0.0, 0.0, 3.0, 80.0};
        sim.set_trait_selection(AdditiveTraitModel{}, MovingOptimumFitness{optimum, 1.0});
        double gap = 0, fitness = 0, sz = 0, so = 0, szz = 0, soo = 0, szo = 0;
        std::size_t n = 0;
        sim.events().on_post_fitness = [&](Generation g, const Pop& p) {
            if (g < 80) return;
            const double z = compute_trait_statistics(p.individuals(), 0).mean, o = optimum.optimum_at(g);
            gap += (z - o) * (z - o);
            fitness += p.mean_fitness();
            sz += z; so += o; szz += z * z; soo += o * o; szo += z * o;
            ++n;
        };
        sim.run(480);
        const double dn = double(n), cov = szo / dn - sz / dn * so / dn;
        const double vz = szz / dn - sz / dn * sz / dn, vo = soo / dn - so / dn * so / dn;
        return Result{std::sqrt(gap / dn), fitness / dn, vz > 0 ? cov / std::sqrt(vz * vo) : 0.0};
    };
    const Result marks = follow(0.03, 1e-5), dna = follow(0.0, 1e-5);
    check(marks.correlation > 0.8, backend + ": with marks the trait follows the optimum: correlation " + std::to_string(marks.correlation));
    check(marks.gap < 0.7 * dna.gap, backend + ": and stays nearer to it than with mutations alone: " + std::to_string(marks.gap) +
          " against " + std::to_string(dna.gap));
    check(marks.fitness > dna.fitness + 0.1, backend + ": so mean fitness is higher: " + std::to_string(marks.fitness) + " against " + std::to_string(dna.fitness));
}

// ── Genetic assimilation ────────────────────────────────────────────────────
// The optimum moves to 3 and stays.  Marks bring the trait most of the way at once; mutations take their place later.
template <typename Storage>
static void test_assimilation(const std::string& backend) {
    using Mut = Epimutation<DFEMutation>;
    using Pop = Population<Storage, Mut, MultiBreakpoint, NeutralFitness>;
    const std::size_t N = 400, L = 60;
    AlleleTable table;
    Mut mut;
    mut.base = DFEMutation{5e-5, FixedDFE{0.5}, 0.5};
    mut.sites = every(0, 10);
    mut.rate = 0.01; mut.lifetime = 8; mut.effect = 0.5;
    Pop pop(N, L, mut, {2.0}, {}, table);
    AdvancedSimulation<Pop> sim(pop, 43);
    sim.set_trait_selection(AdditiveTraitModel{}, StabilizingTraitFitness{0, 3.0, 1.0});

    // What marks and what mutations add to the mean trait
    auto parts = [&] {
        double by_marks = 0, by_dna = 0;
        for (std::size_t h = 0; h < 2 * pop.size(); ++h)
            for (SiteIndex s = 0; s < L; ++s) {
                const AlleleID a = pop.storage().get(h, s);
                if (a == kRefAllele) continue;
                (pop.mutation_policy().is_mark(a) ? by_marks : by_dna) += table[a].sel_coeff;
            }
        return std::array<double, 2>{by_marks / double(pop.size()), by_dna / double(pop.size())};
    };
    sim.run(5);
    const auto early = parts();
    sim.run(295);
    const auto late = parts();
    check(early[0] + early[1] > 1.5 && early[0] > 4 * early[1],
          backend + ": at first the marks bring the trait towards the optimum: " + std::to_string(early[0]) + " by marks, " + std::to_string(early[1]) + " by mutations");
    check(late[1] > 2.0 && late[1] > 3 * late[0] && late[0] < 0.5 * early[0],
          backend + ": later mutations have taken their place: " + std::to_string(late[0]) + " by marks, " + std::to_string(late[1]) + " by mutations");
    check_near(late[0] + late[1], 3.0, 0.4, backend + ": and the trait is still at the optimum");
}

int main() {
    test_turnover<DenseHaplotypes>("Dense");
    test_turnover<SparseVariants>("Sparse");
    test_tracking<DenseHaplotypes>("Dense");
    test_tracking<SparseVariants>("Sparse");
    test_assimilation<DenseHaplotypes>("Dense");
    test_assimilation<SparseVariants>("Sparse");

    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
