// =============================================================================
// test_demographics.cpp — Checks on population-size schedules and on what
// happens to the population when its size changes.  Exits non-zero on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -o test_demographics tests/test_demographics.cpp
//   ./test_demographics
//
// All seeds are fixed, so results are reproducible.
// =============================================================================
#include "genetics/gensim.hpp"

#include <algorithm>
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

struct NoMutation {
    template <typename Storage>
    void operator()(Storage&, AlleleTable&, Generation, std::mt19937_64&) const {}
};

template <typename Storage, typename Mut = NoMutation>
using NeutralPop = Population<Storage, Mut, MultiBreakpoint, NeutralFitness>;

static void put(DenseHaplotypes& s, std::size_t h, std::size_t site, AlleleID a) {
    s.hap_ptr(h)[site] = a;
}
static void put(SparseVariants& s, std::size_t h, std::size_t site, AlleleID a) {
    s.set(h, site, a);
}

// ── Schedules ───────────────────────────────────────────────────────────────
// Sizes the population actually takes, one entry per generation.
template <typename Storage>
static std::vector<std::size_t> run_sizes(const DemographicSchedule& sched,
                                          std::size_t N0, Generation G) {
    AlleleTable table;
    using Pop = NeutralPop<Storage>;
    Pop pop(N0, 4, {}, {1.0}, {}, table);
    AdvancedSimulation<Pop> sim(pop, 1);
    std::vector<std::size_t> sizes;
    SimulationEvents<Pop> ev;
    ev.on_generation_end = [&](Generation, const Pop& p) {
        check(p.storage().num_individuals() == p.size() &&
              p.individuals().size() == p.size() && p.fitness().size() == p.size(),
              "population containers disagree about the size");
        sizes.push_back(p.size());
    };
    sim.set_events(ev).set_demographics(sched);
    sim.run(G / 2);          // stopping and continuing must not matter
    sim.run(G - G / 2);
    return sizes;
}

template <typename Want>
static void check_sizes(const std::string& name, const DemographicSchedule& sched,
                        std::size_t N0, Generation G, Want want) {
    for (bool sparse : {false, true}) {
        auto got = sparse ? run_sizes<SparseVariants>(sched, N0, G)
                          : run_sizes<DenseHaplotypes>(sched, N0, G);
        for (Generation g = 0; g < G; ++g) {
            const std::size_t w = want(g);
            if (got[g] == w) continue;
            check(false, name + (sparse ? " (sparse)" : " (dense)") + ": size at gen " +
                  std::to_string(g) + " is " + std::to_string(got[g]) +
                  ", want " + std::to_string(w));
            break;
        }
        check(true, name);
    }
}

static std::size_t grown(double base, double rate, double t) {
    return std::max<std::size_t>(1, std::size_t(std::round(base * std::exp(rate * t))));
}

static void test_schedules() {
    DemographicSchedule s1;
    s1.add_size_change(3, 20);
    check_sizes("size change", s1, 50, 8, [](Generation g) { return g < 3 ? 50u : 20u; });

    DemographicSchedule s2;
    s2.add_exponential_growth(5, 0.05);
    check_sizes("growth from the current size", s2, 50, 40, [](Generation g) {
        return g < 5 ? 50 : grown(50, 0.05, double(g - 5)); });

    DemographicSchedule s3;                     // must not stall on rounding
    s3.add_exponential_growth(0, 0.01);
    check_sizes("slow growth of a small population", s3, 10, 100,
                [](Generation g) { return grown(10, 0.01, double(g)); });

    DemographicSchedule s4;
    s4.add_exponential_growth(4, 0.1, 30);
    check_sizes("growth from a given size", s4, 50, 15, [](Generation g) {
        return g < 4 ? 50 : grown(30, 0.1, double(g - 4)); });

    DemographicSchedule s5;
    s5.add_exponential_growth(0, -0.5);
    check_sizes("decline stops at one individual", s5, 50, 20,
                [](Generation g) { return grown(50, -0.5, double(g)); });

    // The example in demographics.hpp, scaled down, with events out of order.
    DemographicSchedule s6;
    s6.add_size_change(20, 100);
    s6.add_exponential_growth(10, 0.1);
    s6.add_size_change(5, 20);
    check_sizes("size change ends growth", s6, 50, 30, [](Generation g) -> std::size_t {
        return g < 5 ? 50 : g < 10 ? 20 : g < 20 ? grown(20, 0.1, double(g - 10)) : 100; });

    DemographicSchedule s7;
    s7.add_bottleneck(5, 8, 4, 60);
    check_sizes("bottleneck", s7, 50, 15, [](Generation g) -> std::size_t {
        return g < 5 ? 50 : g < 9 ? 8 : 60; });

    DemographicSchedule s8;                     // growth, then faster decline
    s8.add_exponential_growth(2, 0.1);
    s8.add_exponential_growth(10, -0.2);
    check_sizes("consecutive growth phases", s8, 20, 20, [](Generation g) -> std::size_t {
        return g < 2 ? 20 : g < 10 ? grown(20, 0.1, double(g - 2))
                          : grown(double(grown(20, 0.1, 8)), -0.2, double(g - 10)); });

    check_sizes("empty schedule", DemographicSchedule{}, 12, 5,
                [](Generation) { return 12u; });

    DemographicSchedule big;
    big.add_exponential_growth(0, 1.0);
    bool threw = false;
    try { (void)big.size_at(1000, 100); } catch (const std::overflow_error&) { threw = true; }
    check(threw, "overflowing growth is reported");
}

// ── Genotypes survive a size change ─────────────────────────────────────────
// With clonal reproduction every offspring must match its recorded parent.
template <typename Storage>
static void test_genotypes(const std::string& name) {
    const std::size_t N0 = 30, L = 12;
    AlleleTable table;
    table.ensure_permanent(2 * N0 + 1);
    using Pop = NeutralPop<Storage>;
    Pop pop(N0, L, {}, {1.0}, {}, table);
    for (std::size_t h = 0; h < 2 * N0; ++h)
        for (std::size_t s = 0; s < L; ++s) put(pop.storage(), h, s, AlleleID(h + 1));

    DemographicSchedule sched;
    sched.add_size_change(2, 7);
    sched.add_size_change(4, 90);
    sched.add_size_change(6, 30);
    AdvancedSimulation<Pop, FitnessProportionate, ClonalMating> sim(pop, 2);
    sim.set_demographics(sched).enable_ancestry();

    bool ok = true;
    for (int g = 0; g < 8; ++g) {
        const Storage before = pop.storage();
        sim.run(1);
        auto born = sim.ancestry()->offspring_of_generation(Generation(g) + 1);
        ok = ok && born.size() == pop.size();
        for (const auto* r : born) {
            ok = ok && r->parent0.index < before.num_individuals();
            for (std::size_t k = 0; ok && k < 2; ++k)
                for (std::size_t s = 0; s < L; ++s)
                    ok = ok && pop.storage().get(2 * r->offspring.index + k, s) ==
                               before.get(2 * r->parent0.index + k, s);
        }
    }
    check(ok && pop.size() == 30, name + ": offspring do not match their parents");
}

// ── Genetic drift ───────────────────────────────────────────────────────────
// Expected heterozygosity falls by a factor 1 - 1/(2N) for each generation of
// N offspring.
static void test_drift() {
    const std::size_t N0 = 50, L = 200;
    const Generation G = 20;
    DemographicSchedule sched;
    sched.add_bottleneck(5, 5, 6, 50);
    double want = 0.5, got = 0;
    for (Generation g = 0; g < G; ++g) want *= 1 - 1.0 / (2.0 * (g >= 5 && g < 11 ? 5 : 50));

    const int reps = 400;
    for (int r = 0; r < reps; ++r) {
        AlleleTable table;
        const AlleleID a = table.new_allele({});
        using Pop = NeutralPop<DenseHaplotypes>;
        Pop pop(N0, L, {}, {20.0}, {}, table);
        for (std::size_t h = 0; h < 2 * N0; ++h)
            for (std::size_t s = 0; s < L; ++s)
                if ((h + s) % 2) put(pop.storage(), h, s, a);
        AdvancedSimulation<Pop> sim(pop, 1000 + r);
        sim.set_demographics(sched);
        sim.run(G);
        got += mean_heterozygosity(pop.storage()) / reps;
    }
    check(std::abs(got - want) < 0.05 * want,
          "heterozygosity after a bottleneck: got " + std::to_string(got) +
          ", want " + std::to_string(want));
}

// ── Mutation reaches every offspring, whatever the parents' number ──────────
template <typename Storage, typename Mut>
static void test_mutation(const std::string& name, Mut mut) {
    for (std::size_t new_N : {5, 60}) {
        AlleleTable table;
        using Pop = NeutralPop<Storage, Mut>;
        Pop pop(20, 200, mut, {1.0}, {}, table);
        DemographicSchedule sched;
        sched.add_size_change(0, new_N);
        AdvancedSimulation<Pop> sim(pop, 3);
        sim.set_demographics(sched);
        sim.run(1);                       // ~20 mutations per haplotype
        bool all = pop.size() == new_N;
        for (std::size_t h = 0; h < 2 * pop.size(); ++h) {
            std::size_t n = 0;
            for (std::size_t s = 0; s < 200; ++s) n += pop.storage().get(h, s) != kRefAllele;
            all = all && n > 0;
        }
        check(all, name + ": unmutated offspring after changing N from 20 to " +
                   std::to_string(new_N));
    }
}

template <typename Storage>
static void test_mutation_all(const std::string& b) {
    const auto rates = MutationRateMap::uniform(200, 0.1);
    test_mutation<Storage>(b + " infinite alleles", BernoulliInfiniteAlleles{0.1});
    test_mutation<Storage>(b + " finite alleles", BernoulliFiniteAlleles{0.1, 4});
    test_mutation<Storage>(b + " DFE", DFEMutation{0.1, FixedDFE{0.0}, 0.5});
    test_mutation<Storage>(b + " mapped", MappedMutation{rates});
    test_mutation<Storage>(b + " regional DFE", RegionalDFEMutation{rates, {}});
}

// ── Sexes ───────────────────────────────────────────────────────────────────
static void test_sexes() {
    bool both = true;
    for (int seed = 0; seed < 50; ++seed) {
        AlleleTable table;
        using Pop = NeutralPop<DenseHaplotypes>;
        Pop pop(40, 4, {}, {1.0}, {}, table);
        for (std::size_t i = 0; i < 40; ++i)          // females first, 1 in 4 male
            pop.individuals()[i].sex = i < 30 ? Sex::Female : Sex::Male;
        DemographicSchedule sched;
        sched.add_size_change(1, 2);
        sched.add_size_change(3, 40);
        AdvancedSimulation<Pop, FitnessProportionate, SexualMating> sim(pop, seed);
        sim.set_demographics(sched);
        for (int g = 0; g < 5; ++g) {
            sim.run(1);
            std::size_t f = 0, m = 0;
            for (std::size_t i = 0; i < pop.size(); ++i) {
                f += pop.individuals()[i].sex == Sex::Female;
                m += pop.individuals()[i].sex == Sex::Male;
                both = both && pop.individuals()[i].index == i;
            }
            both = both && f > 0 && m > 0 && f + m == (g == 1 || g == 2 ? 2u : 40u);
        }
    }
    check(both, "both sexes survive a bottleneck of two");

    // Shrinking keeps the sex ratio on average: 500 of 2000 are male.
    AlleleTable table;
    using Pop = NeutralPop<DenseHaplotypes>;
    Pop pop(2000, 2, {}, {1.0}, {}, table);
    for (std::size_t i = 0; i < 2000; ++i)
        pop.individuals()[i].sex = i < 1500 ? Sex::Female : Sex::Male;
    DemographicSchedule sched;
    sched.add_size_change(0, 1000);
    AdvancedSimulation<Pop, FitnessProportionate, SexualMating> sim(pop, 9);
    sim.set_demographics(sched);
    sim.run(1);
    const auto males = std::count_if(pop.individuals().begin(), pop.individuals().end(),
                                     [](const Individual& i) { return i.sex == Sex::Male; });
    check(males > 200 && males < 300, "sex ratio after shrinking: " +
          std::to_string(males) + " males of 1000, want about 250");
}

// ── GC gives the same fitness while the size changes ────────────────────────
template <typename Storage>
static void test_gc(const std::string& name) {
    using Pop = Population<Storage, DFEMutation, MultiBreakpoint, AdditiveFitness>;
    DemographicSchedule sched;
    sched.add_bottleneck(20, 6, 15, 30);
    sched.add_exponential_growth(60, 0.02);
    const DFEMutation mut{2e-3, GammaDFE{-0.01, 0.3}, 0.3};
    AlleleTable t1, t2;
    Pop a(20, 60, mut, {1.0}, {}, t1), b(20, 60, mut, {1.0}, {}, t2);
    AdvancedSimulation<Pop> s1(a, 6), s2(b, 6);
    s1.set_demographics(sched);
    s2.set_demographics(sched).set_gc_interval(7);
    s1.run(100);
    s2.run(100);
    a.compute_fitness();
    b.compute_fitness();
    bool same = a.size() == b.size() && a.size() == grown(30, 0.02, 39);
    for (std::size_t i = 0; same && i < a.size(); ++i)
        same = std::abs(a.fitness()[i] - b.fitness()[i]) < 1e-9;
    check(same && s2.lost_count() > 0, name + ": GC changed fitness while N changed");
}

// ── Size changes without a schedule, and unsupported storage ────────────────
struct FixedSizeStorage : DenseHaplotypes {
    using DenseHaplotypes::DenseHaplotypes;
    void resize_offspring(std::size_t) = delete;
};
static_assert(ResizableOffspringStorage<DenseHaplotypes>);
static_assert(ResizableOffspringStorage<SparseVariants>);
static_assert(HaplotypeStorage<FixedSizeStorage> &&
              !ResizableOffspringStorage<FixedSizeStorage>);

static void test_manual_and_unsupported() {
    AlleleTable table;
    using Pop = NeutralPop<DenseHaplotypes>;
    Pop pop(10, 4, {}, {1.0}, {}, table);
    AdvancedSimulation<Pop> sim(pop, 1);
    SimulationEvents<Pop> ev;
    std::mt19937_64 rng(1);
    ev.on_pre_selection_mut = [&](Generation g, Pop& p) {
        if (g == 1) p.set_offspring_size(25, rng);
    };
    sim.set_events(ev);
    sim.run(4);
    check(pop.size() == 25, "set_offspring_size() from a hook");

    pop.set_offspring_size(8, rng);          // changing one's mind is allowed
    pop.set_offspring_size(25, rng);
    Simulation<Pop> basic(pop, 1);
    basic.run(2);
    check(pop.size() == 25, "cancelled size change");
    pop.set_offspring_size(8, rng);
    basic.run(2);
    check(pop.size() == 8, "size change with the basic driver");

    using Fixed = NeutralPop<FixedSizeStorage>;
    Fixed fixed(10, 4, {}, {1.0}, {}, table);
    AdvancedSimulation<Fixed> fsim(fixed, 1);
    DemographicSchedule sched;
    sched.add_size_change(2, 5);
    fsim.set_demographics(sched);
    fsim.run(2);
    bool threw = false;
    try { fsim.run(1); } catch (const std::logic_error&) { threw = true; }
    check(threw && fixed.size() == 10, "unsupported storage reports a size change");
}

// ── Size that follows from fitness ──────────────────────────────────────────
// Sizes over `generations`, for a population in which everybody has fitness w.
template <typename Storage, typename Mating = RandomMating>
static std::vector<std::size_t> regulated_sizes(PopulationDynamics dynamics, std::size_t N, double w,
                                                Generation generations, std::uint64_t seed,
                                                bool* extinct = nullptr, Generation* ended = nullptr) {
    AlleleTable table;
    const AlleleID load = table.new_allele({0, w - 1.0, 0.5, {}});
    using P = Population<Storage, NoMutation, MultiBreakpoint, MultiplicativeFitness>;
    P pop(N, 4, {}, {1.0}, {}, table);
    for (std::size_t h = 0; h < 2 * N; ++h) put(pop.storage(), h, 2, load);   // homozygous: 1 + s = w
    for (std::size_t i = 0; i < N; ++i) pop.individuals()[i].sex = i % 2 ? Sex::Male : Sex::Female;
    AdvancedSimulation<P, FitnessProportionate, Mating> sim(pop, seed);
    sim.set_dynamics(dynamics);
    std::vector<std::size_t> sizes;
    for (Generation g = 0; g < generations && !sim.extinct(); ++g) {
        sim.run(1);
        sizes.push_back(pop.size());
        if (pop.size() != pop.storage().num_individuals() || pop.fitness().size() != pop.size())
            sizes.back() = 999999;                           // inconsistent
    }
    if (extinct) *extinct = sim.extinct();
    if (ended) *ended = sim.generation();
    return sizes;
}
static double late_mean(const std::vector<std::size_t>& sizes, std::size_t skip) {
    double sum = 0;
    for (std::size_t g = skip; g < sizes.size(); ++g) sum += double(sizes[g]);
    return sum / double(sizes.size() - skip);
}

template <typename Storage>
static void test_dynamics(const std::string& name) {
    using Crowding = PopulationDynamics::Crowding;
    const std::size_t K = 400;
    auto most = [](const std::vector<std::size_t>& v) { return *std::max_element(v.begin(), v.end()); };

    // Without chance: the numbers are those of the formulas.
    PopulationDynamics exact{.capacity = 100, .growth = 2.0, .crowding = Crowding::Ceiling, .stochastic = false};
    check(regulated_sizes<Storage>(exact, 10, 1.0, 5, 1) == std::vector<std::size_t>{20, 40, 80, 100, 100}, name + ": ceiling");
    exact.crowding = Crowding::BevertonHolt;
    check(regulated_sizes<Storage>(exact, 10, 1.0, 4, 1) == std::vector<std::size_t>{18, 31, 47, 64}, name + ": Beverton-Holt");
    // Whole numbers stop a step short of the values they approach.
    check(regulated_sizes<Storage>(exact, 10, 1.0, 60, 1).back() == 99, name + ": settles at the capacity");
    check(regulated_sizes<Storage>(exact, 100, 0.8, 60, 1).back() == 61, name + ": a load lowers the size");
    exact.hard = false;
    check(regulated_sizes<Storage>(exact, 100, 0.8, 60, 1).back() == 100, name + ": but not under soft selection");

    // With chance, around the same values and never above the capacity.
    PopulationDynamics dyn{.capacity = K, .growth = 2.0};
    const auto full = regulated_sizes<Storage>(dyn, 20, 1.0, 300, 2);
    check(full[0] > 20 && most(full) <= K && std::abs(late_mean(full, 50) / double(K) - 1) < 0.05, name + ": growth to the capacity");
    const auto loaded = regulated_sizes<Storage>(dyn, K, 0.8, 300, 3);
    check(std::abs(late_mean(loaded, 50) / (0.6 * double(K)) - 1) < 0.05, name + ": hard selection, size with a load");
    dyn.hard = false;
    const auto soft = regulated_sizes<Storage>(dyn, K, 0.8, 300, 3);
    check(std::abs(late_mean(soft, 50) / double(K) - 1) < 0.05, name + ": soft selection, size with a load");
    dyn = {.capacity = K, .growth = 1.5, .crowding = Crowding::Ceiling};
    const auto ceiling = regulated_sizes<Storage>(dyn, 20, 1.0, 100, 4);
    check(most(ceiling) == K && late_mean(ceiling, 30) == double(K), name + ": ceiling, with chance");
    const auto sexual = regulated_sizes<Storage, SexualMating>({.capacity = K, .growth = 2.0}, 20, 1.0, 100, 5);
    check(std::abs(late_mean(sexual, 50) / double(K) - 1) < 0.05, name + ": two sexes");

    // A population that cannot replace itself dwindles away.
    bool extinct = false;
    Generation ended = 0;
    const auto doomed = regulated_sizes<Storage>({.capacity = K, .growth = 2.0}, K, 0.4, 1000, 6, &extinct, &ended);
    check(extinct && doomed.back() == 0 && doomed.size() == ended && ended > 10 && ended < 200 &&
          doomed[20] < doomed[0] && doomed[doomed.size() - 2] > 0, name + ": decline to extinction");
    const auto barren = regulated_sizes<Storage>({.capacity = K, .growth = 2.0}, K, 0.0, 10, 7, &extinct, &ended);
    check(extinct && barren == std::vector<std::size_t>{0} && ended == 1, name + ": nobody can reproduce");

    // Mutational meltdown: harmful mutations accumulate until the population
    // cannot replace itself.  Without them it persists.
    for (const double mu : {0.0, 0.004}) {
        AlleleTable table;
        using P = Population<Storage, DFEMutation, MultiBreakpoint, MultiplicativeFitness>;
        P pop(200, 300, DFEMutation{mu, FixedDFE{-0.05}, 0.5}, {1.0}, {}, table);
        AdvancedSimulation<P> sim(pop, 8);
        sim.set_dynamics({.capacity = 200, .growth = 1.3}).set_gc_interval(10);
        sim.run(600);
        if (mu == 0) check(!sim.extinct() && sim.generation() == 600 && pop.size() > 150, name + ": persistence without mutation");
        else         check(sim.extinct() && sim.generation() < 600 && pop.size() == 0, name + ": mutational meltdown");
    }

    // Demes regulate themselves; an empty one stays empty.
    using P = Population<Storage, NoMutation, MultiBreakpoint, NeutralFitness>;
    AlleleTable table;
    P pop(40, 4, {}, {1.0}, {}, table);
    AdvancedSimulation<P> sim(pop, 9);
    sim.set_migration(DemeAssignment(40, 2), MigrationMatrix::island_model(2, 0.1)).set_dynamics({.capacity = 150, .growth = 2.0});
    sim.run(60);
    const DemeAssignment two(pop.individuals(), 2);
    check(two.deme_size(0) > 110 && two.deme_size(0) <= 150 && two.deme_size(1) > 110 && two.deme_size(1) <= 150,
          name + ": every deme has its capacity");
    bool ordered = true;
    for (std::size_t i = 0; i < pop.size(); ++i) ordered = ordered && pop.individuals()[i].index == i;
    check(ordered, name + ": records are numbered");
    for (Individual& x : pop.individuals()) x.deme = 1;
    sim.run(30);
    const DemeAssignment one(pop.individuals(), 2);
    check(one.deme_size(0) == 0 && one.deme_size(1) > 110 && pop.size() == one.deme_size(1), name + ": an empty deme stays empty");

    // A schedule and dynamics replace each other.
    DemographicSchedule sched;
    sched.add_size_change(0, 33);
    sim.clear_dynamics().set_migration(MigrationMatrix(2)).set_demographics(sched);
    sim.run(3);
    check(pop.size() == 33, name + ": a schedule replaces the dynamics");
    sim.set_dynamics({.capacity = 80, .growth = 3.0, .crowding = Crowding::Ceiling});
    sim.run(5);
    check(pop.size() == 80, name + ": dynamics replace the schedule");
    bool refused = true;
    for (const PopulationDynamics bad : {PopulationDynamics{.capacity = 0}, PopulationDynamics{.growth = 0.0},
                                         PopulationDynamics{.growth = -1.0}})
        try { sim.set_dynamics(bad); refused = false; } catch (const std::invalid_argument&) {}
    check(refused, name + ": invalid dynamics are refused");
}

int main() {
    test_dynamics<DenseHaplotypes>("Dense dynamics");
    test_dynamics<SparseVariants>("Sparse dynamics");
    test_schedules();
    test_genotypes<DenseHaplotypes>("Dense");
    test_genotypes<SparseVariants>("Sparse");
    test_drift();
    test_mutation_all<DenseHaplotypes>("Dense");
    test_mutation_all<SparseVariants>("Sparse");
    test_sexes();
    test_gc<DenseHaplotypes>("Dense");
    test_gc<SparseVariants>("Sparse");
    test_manual_and_unsupported();

    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
