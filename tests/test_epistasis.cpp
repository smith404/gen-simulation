// =============================================================================
// test_epistasis.cpp — Checks on fitness that depends on pairs of alleles.
// No framework needed; exits non-zero on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -o test_epistasis tests/test_epistasis.cpp
//   ./test_epistasis
//
// All seeds are fixed, so results are reproducible.
// =============================================================================
#include "genetics/gensim.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>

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

constexpr SiteIndex kA = 10, kB = 60;

// ── The fitness of single individuals ───────────────────────────────────────
static void test_fitness() {
    AlleleTable table;
    const AlleleID a = table.new_allele({0, -0.2, 0.5, "a"}), b = table.new_allele({0, 0.1, 1.0, "b"});
    const AlleleID c = table.new_allele({0, 0.0, 0.5, "c"});
    DenseHaplotypes g(6, 100);
    auto give = [&](std::size_t ind, int copies_a, int copies_b) {
        for (int k = 0; k < copies_a; ++k) g.hap_ptr(2 * ind + 1 - std::size_t(k))[kA] = a;     // second copy first
        for (int k = 0; k < copies_b; ++k) g.hap_ptr(2 * ind + std::size_t(k))[kB] = b;
    };
    give(1, 1, 0); give(2, 0, 1); give(3, 1, 1); give(4, 2, 2); give(5, 2, 1);

    EpistaticFitness<> fitness;
    fitness.add(kA, a, kB, b, 0.5);
    const double expected[6] = {1.0, 0.9, 1.1, 0.9 * 1.1 * 1.5, 0.8 * 1.1 * 1.5, 0.8 * 1.1 * 1.5};
    for (std::size_t i = 0; i < 6; ++i) check_near(fitness(g, i, table), expected[i], 1e-12, "fitness of individual " + std::to_string(i));
    check(fitness.interactions(g, 3) == 1.5 && fitness.interactions(g, 1) == 1.0, "only carriers of both");

    // The alleles need not be on the same copy, and the order of the pair does not matter.
    EpistaticFitness<> other;
    other.add(kB, b, kA, a, 0.5);
    for (std::size_t i = 0; i < 6; ++i) check_near(other(g, i, table), expected[i], 1e-12, "the pair the other way round");

    // Several pairs multiply; a factor below 0 counts as 0.
    g.hap_ptr(6)[20] = c;
    fitness.add(kA, a, 20, c, -0.4);
    check_near(fitness(g, 3, table), 0.9 * 1.1 * 1.5 * 0.6, 1e-12, "two interactions");
    EpistaticFitness<> lethal;
    lethal.add(kA, a, kB, b, -3.0);
    check(lethal(g, 3, table) == 0.0 && lethal(g, 1, table) == 0.9, "a lethal combination");

    // On another base, and on one that reads the individual's record.
    EpistaticFitness<AdditiveFitness> additive;
    additive.add(kA, a, kB, b, 0.5);
    check_near(additive(g, 3, table), AdditiveFitness{}(g, 3, table) * 1.5, 1e-12, "on additive fitness");
    EpistaticFitness<CulturalFitness<>> cultural;
    cultural.base.benefit = 1.0;
    cultural.add(kA, a, kB, b, 0.5);
    Individual who;
    who.info_fields = {1.0};
    check_near(cultural(g, 3, table, who), 2.0 * 1.5, 1e-12, "on a base that reads the record");

    EpistaticFitness<> none;
    for (std::size_t i = 0; i < 6; ++i) check(none(g, i, table) == MultiplicativeFitness{}(g, i, table), "without pairs: the base");
    check(throws<std::invalid_argument>([&] { none.add(kA, kRefAllele, kB, b, 0.1); }) &&
          throws<std::invalid_argument>([&] { none.add(kA, a, kB, b, std::nan("")); }) && none.pairs.empty(),
          "pairs that cannot be are refused");
}

// ── The expectation ─────────────────────────────────────────────────────────
static void test_expectation() {
    const TwoLocus even = TwoLocus::independent(0.3, 0.2);
    check_near(even.none + even.a + even.b + even.both, 1.0, 1e-12, "frequencies add up");
    check_near(even.frequency_a(), 0.3, 1e-12, "frequency of A");
    check_near(even.frequency_b(), 0.2, 1e-12, "frequency of B");
    check_near(even.disequilibrium(), 0.0, 1e-12, "no association");

    // Without selection, frequencies stay and the association halves with free recombination.
    const TwoLocusFitness neutral = two_locus_fitness(0, 0.5, 0, 0.5, 0);
    TwoLocus linked{0.5, 0.0, 0.0, 0.5};
    const TwoLocus next = two_locus_after(linked, neutral, 0.5);
    check_near(next.frequency_a(), 0.5, 1e-12, "neutral: A stays");
    check_near(next.disequilibrium(), 0.125, 1e-12, "neutral: the association halves");
    check_near(two_locus_after(linked, neutral, 0.0).both, 0.5, 1e-12, "no recombination: nothing changes");

    // One site alone: as for a single allele.
    const TwoLocusFitness single = two_locus_fitness(0.2, 0.5, 0, 0.5, 0);
    const double p = 0.1, q = 0.9, mean = p * p * 1.2 + 2 * p * q * 1.1 + q * q;
    check_near(two_locus_after(TwoLocus::independent(p, 0.0), single, 0.5).frequency_a(), (p * p * 1.2 + p * q * 1.1) / mean, 1e-12,
               "one site: the usual change");

    const TwoLocusFitness w = two_locus_fitness(-0.2, 0.5, 0.1, 1.0, 0.5);
    check_near(w[0][0], 1.0, 1e-12, "fitness: neither");
    check_near(w[1][0], 0.9, 1e-12, "fitness: one copy of A");
    check_near(w[2][1], 0.8 * 1.1 * 1.5, 1e-12, "fitness: both");
}

// ── Simulations against it ──────────────────────────────────────────────────
struct Course {
    TwoLocus simulated, expected;
};
static Course run(double crossovers, double r, double start, std::size_t N, Generation generations, std::uint64_t seed,
                  double cost, double effect) {
    AlleleTable table;
    const AlleleID a = table.new_allele({0, -cost, 0.5, "a"}), b = table.new_allele({0, -cost, 0.5, "b"});
    EpistaticFitness<> fitness;
    fitness.add(kA, a, kB, b, effect);
    using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, MultiBreakpoint, EpistaticFitness<>>;
    Pop pop(N, 100, BernoulliInfiniteAlleles{0.0}, MultiBreakpoint{crossovers}, fitness, table);
    std::mt19937_64 rng(seed);
    for (std::size_t h = 0; h < 2 * N; ++h) {
        if (std::bernoulli_distribution(start)(rng)) pop.storage().hap_ptr(h)[kA] = a;
        if (std::bernoulli_distribution(start)(rng)) pop.storage().hap_ptr(h)[kB] = b;
    }
    Course c;
    c.expected = two_locus_frequencies(pop.storage(), kA, a, kB, b);
    AdvancedSimulation<Pop> sim(pop, seed + 1);
    sim.run(generations);
    const TwoLocusFitness w = two_locus_fitness(-cost, 0.5, -cost, 0.5, effect);
    for (Generation g = 0; g < generations; ++g) c.expected = two_locus_after(c.expected, w, r);
    c.simulated = two_locus_frequencies(pop.storage(), kA, a, kB, b);
    return c;
}

static void test_simulation() {
    // Free recombination and none, in a large population.
    for (const auto& [crossovers, r] : {std::pair{30.0, 0.5}, std::pair{0.0, 0.0}}) {
        const Course c = run(crossovers, r, 0.35, 20000, 20, 5, 0.1, 0.5);
        const std::string with = r > 0 ? " with recombination" : " without recombination";
        check_near(c.simulated.frequency_a(), c.expected.frequency_a(), 0.02, "frequency of A" + with);
        check_near(c.simulated.both, c.expected.both, 0.02, "both together" + with);
        check_near(c.simulated.disequilibrium(), c.expected.disequilibrium(), 0.01, "association" + with);
    }
    // Selection for the pair builds an association that recombination takes apart.
    const Course tight = run(0.0, 0.0, 0.35, 20000, 20, 6, 0.1, 0.5), loose = run(30.0, 0.5, 0.35, 20000, 20, 6, 0.1, 0.5);
    check(tight.simulated.disequilibrium() > 0.04 && tight.simulated.disequilibrium() > 5 * std::abs(loose.simulated.disequilibrium()),
          "linked sites stay associated");

    // A valley: each allele is costly alone.  Rare, both are lost; common, both take over.
    const Course rare = run(30.0, 0.5, 0.05, 5000, 120, 7, 0.3, 1.0), common = run(30.0, 0.5, 0.3, 5000, 120, 7, 0.3, 1.0);
    check(rare.simulated.frequency_a() < 0.005 && rare.simulated.frequency_b() < 0.005 && rare.expected.frequency_a() < 0.005,
          "below the valley the alleles are lost");
    // One copy of each is enough for the advantage and two cost more, so they settle short of 1.
    check(common.simulated.frequency_a() > 0.55 && common.simulated.frequency_b() > 0.55, "beyond it they spread");
    check_near(common.simulated.frequency_a(), common.expected.frequency_a(), 0.05, "to where the expectation has them");

    // An interaction without effect changes nothing.
    auto neutral_pair = [](bool with) {
        AlleleTable table;
        const AlleleID a = table.new_allele({0, 0.05, 0.5, "a"}), b = table.new_allele({0, -0.05, 0.5, "b"});
        EpistaticFitness<> fitness;
        if (with) fitness.add(kA, a, kB, b, 0.0);
        using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, MultiBreakpoint, EpistaticFitness<>>;
        Pop pop(300, 100, BernoulliInfiniteAlleles{1e-4}, MultiBreakpoint{1.0}, fitness, table);
        for (std::size_t h = 0; h < 600; h += 3) { pop.storage().hap_ptr(h)[kA] = a; pop.storage().hap_ptr(h + 1)[kB] = b; }
        AdvancedSimulation<Pop> sim(pop, 9);
        sim.run(50);
        std::vector<AlleleID> all;
        for (std::size_t h = 0; h < 600; ++h) all.insert(all.end(), pop.storage().hap_ptr(h), pop.storage().hap_ptr(h) + 100);
        return all;
    };
    check(neutral_pair(true) == neutral_pair(false), "an effect of 0 leaves the results as they are");

    // On several threads, as on one.
    auto threaded = [](std::size_t threads) {
        AlleleTable table;
        const AlleleID a = table.new_allele({0, -0.1, 0.5, "a"}), b = table.new_allele({0, -0.1, 0.5, "b"});
        EpistaticFitness<> fitness;
        fitness.add(kA, a, kB, b, 0.5);
        using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, MultiBreakpoint, EpistaticFitness<>>;
        Pop pop(2000, 100, BernoulliInfiniteAlleles{0.0}, MultiBreakpoint{1.0}, fitness, table);
        for (std::size_t h = 0; h + 1 < 4000; h += 3) { pop.storage().hap_ptr(h)[kA] = a; pop.storage().hap_ptr(h + 1)[kB] = b; }
        AdvancedSimulation<Pop> sim(pop, 9);
        sim.set_threads(threads);
        sim.run(10);
        return two_locus_frequencies(pop.storage(), kA, a, kB, b).both;
    };
    check(threaded(1) == threaded(4), "the same on one thread and on four");
}

int main() {
    test_fitness();
    test_expectation();
    test_simulation();
    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
