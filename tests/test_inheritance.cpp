// =============================================================================
// test_inheritance.cpp — Checks on how parents are chosen and how their
// genomes are passed on.  No framework needed; exits non-zero on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -o test_inheritance tests/test_inheritance.cpp
//   ./test_inheritance
//
// All seeds are fixed, so results are reproducible.  Tolerances on random
// quantities are several standard errors wide.
// =============================================================================
#include "genetics/gensim.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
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
          what + ": got " + std::to_string(got) + ", want " +
          std::to_string(want) + " +/- " + std::to_string(tol));
}

struct NoMutation {
    template <typename Storage>
    void operator()(Storage&, AlleleTable&, Generation, std::mt19937_64&) const {}
};

// Write an allele into the current generation, on either backend.
static void put(DenseHaplotypes& s, std::size_t h, std::size_t site, AlleleID a) {
    s.hap_ptr(h)[site] = a;
}
static void put(SparseVariants& s, std::size_t h, std::size_t site, AlleleID a) {
    s.set(h, site, a);
}

// ── Mendelian transmission ──────────────────────────────────────────────────
// Each parental haplotype must be passed on half the time at every site.
template <typename Storage, typename Rec>
static void test_transmission(const std::string& name, Rec rec) {
    const std::size_t L = 20;
    const int trials = 20000;
    AlleleTable table;
    const AlleleID a = table.new_allele({}), b = table.new_allele({});
    Population<Storage, NoMutation, Rec, NeutralFitness> pop(1, L, {}, rec, {}, table);
    for (std::size_t s = 0; s < L; ++s) {
        put(pop.storage(), 0, s, a);
        put(pop.storage(), 1, s, b);
    }

    std::mt19937_64 rng(1);
    std::vector<int> from_hap1(L, 0);
    for (int t = 0; t < trials; ++t) {
        pop.prepare_offspring_buffer();
        pop.recombine(0, 0, rng);
        for (std::size_t s = 0; s < L; ++s)
            from_hap1[s] += pop.storage().offspring_get(0, s) == b;
    }
    for (std::size_t s = 0; s < L; ++s)
        check_near(from_hap1[s] / double(trials), 0.5, 0.02,
                   name + ": share from haplotype 1 at site " + std::to_string(s));
}

template <typename Storage>
static void test_transmission_all(const std::string& backend) {
    test_transmission<Storage>(backend + " SingleCrossover", SingleCrossover{});
    test_transmission<Storage>(backend + " MultiBreakpoint(0.01)", MultiBreakpoint{0.01});
    test_transmission<Storage>(backend + " MultiBreakpoint(1)", MultiBreakpoint{1.0});
    test_transmission<Storage>(backend + " MappedCrossover",
        MappedCrossover{RecombinationMap::uniform(20, 1e-3)});
}

// ── Neutral diversity ───────────────────────────────────────────────────────
// At equilibrium, infinite-alleles heterozygosity is 4Nu / (1 + 4Nu), at the
// ends of the genome as well as in the middle.
static void test_neutral_diversity() {
    const std::size_t N = 20, L = 60, edge = 10;
    const double mu = 1.25e-3, want = 4 * N * mu / (1 + 4 * N * mu);
    double left = 0, right = 0, all = 0;
    int samples = 0;
    for (int rep = 0; rep < 60; ++rep) {
        AlleleTable table;
        using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles,
                               MultiBreakpoint, NeutralFitness>;
        Pop pop(N, L, {mu}, {1.0}, {}, table);
        Simulation<Pop> sim(pop, 100 + rep);
        sim.run(1200, [&](Generation g, const Pop& p) {
            if (g < 200 || g % 20 != 0) return;
            ++samples;
            all += mean_heterozygosity(p.storage());
            for (std::size_t s = 0; s < edge; ++s) {
                left  += site_heterozygosity(p.storage(), s) / edge;
                right += site_heterozygosity(p.storage(), L - 1 - s) / edge;
            }
        });
    }
    check_near(all   / samples, want, 0.05 * want, "neutral diversity, all sites");
    check_near(left  / samples, want, 0.10 * want, "neutral diversity, left end");
    check_near(right / samples, want, 0.10 * want, "neutral diversity, right end");
}

// ── Selection policies reach the mating systems ─────────────────────────────
// Individual i has fitness 1 + 0.01 i; odd individuals are male.  Returns the
// parents used for one generation.
template <typename Selection, typename Mating>
static std::vector<BirthRecord> births(Selection sel, Mating mate,
                                       std::size_t N = 100) {
    AlleleTable table;
    using Pop = Population<DenseHaplotypes, NoMutation, SingleCrossover, AdditiveFitness>;
    Pop pop(N, 2, {}, {}, {}, table);
    for (std::size_t i = 0; i < N; ++i) {
        const AlleleID a = table.new_allele({0, 0.01 * double(i), 0.5, {}});
        pop.storage().hap_ptr(2 * i)[0] = a;
        pop.storage().hap_ptr(2 * i + 1)[0] = a;
        pop.individuals()[i].sex = i % 2 ? Sex::Male : Sex::Female;
    }
    AdvancedSimulation<Pop, Selection, Mating> sim(pop, 5, sel, mate);
    sim.enable_ancestry();
    sim.run(1);
    return sim.ancestry()->records();
}

// A tournament this large always finds the fittest eligible individual.
static const TournamentSelection kBestWins{5000};

template <typename Mating>
static void test_best_wins(const std::string& name, Mating mate,
                           std::size_t want0, std::size_t want1) {
    bool ok = true;
    for (const auto& r : births(kBestWins, mate))
        ok = ok && r.parent0.index == want0 && r.parent1.index == want1;
    check(ok, name + " does not use the selection policy");
}

static void test_selection_policies() {
    test_best_wins("RandomMating", RandomMating{}, 99, 99);
    test_best_wins("SelfingMating", SelfingMating{0.5}, 99, 99);
    test_best_wins("AssortativeMating", AssortativeMating{}, 99, 99);
    test_best_wins("ClonalMating", ClonalMating{}, 99, 99);
    test_best_wins("SexualSelfingMating", SexualSelfingMating{0.5, true}, 99, 99);
    // Selection acts within each sex: best female is 98, best male is 99.
    test_best_wins("SexualMating", SexualMating{}, 98, 99);
    test_best_wins("SexualSelfingMating (two sexes)", SexualSelfingMating{0.0, false}, 98, 99);

    // Under monogamy the best individual and its one partner have all offspring.
    auto mono = births(kBestWins, MonogamousMating{});
    bool one_pair = true;
    for (const auto& r : mono)
        one_pair = one_pair && r.parent1.index == 99 && r.parent0.index % 2 == 0 &&
                   r.parent0.index == mono[0].parent0.index;
    check(one_pair, "MonogamousMating does not use the selection policy");

    bool top = true;
    for (const auto& r : births(TruncationSelection{0.1}, RandomMating{}))
        top = top && r.parent0.index >= 90 && r.parent1.index >= 90;
    check(top, "TruncationSelection(0.1) used a parent outside the top 10%");

    // Mean parent index, N = 2000.  Individual i has fitness 1 + 0.01 i, so
    // fitness-proportionate selection gives sum(i w) / sum(w).
    auto mean_parent = [](auto sel) {
        double sum = 0;
        auto recs = births(sel, RandomMating{}, 2000);
        for (const auto& r : recs) sum += double(r.parent0.index + r.parent1.index);
        return sum / (2.0 * double(recs.size()));
    };
    double num = 0, den = 0;
    for (int i = 0; i < 2000; ++i) { num += i * (1 + 0.01 * i); den += 1 + 0.01 * i; }
    check_near(mean_parent(FitnessProportionate{}), num / den, 40,
               "FitnessProportionate mean parent");
    check_near(mean_parent(TournamentSelection{1}), 999.5, 50,
               "TournamentSelection(1) is uniform");
}

// A mating system written for the three-argument interface still works with
// the default selection policy.
struct FirstTwo {
    ParentPair operator()(const std::vector<Individual>&, const std::vector<Fitness>&,
                          std::mt19937_64&) const { return {0, 1}; }
};
static_assert(MatingSystemConcept<FirstTwo>);

static void test_custom_mating() {
    bool ok = true;
    for (const auto& r : births(FitnessProportionate{}, FirstTwo{}))
        ok = ok && r.parent0.index == 0 && r.parent1.index == 1;
    check(ok, "three-argument custom mating system");
}

// ── Clonal reproduction and selfing ─────────────────────────────────────────
// Every haplotype in the population starts with its own alleles, so each
// offspring haplotype can be traced to its source.
template <typename Storage>
static void test_clonal(const std::string& backend) {
    const std::size_t N = 50, L = 40;
    AlleleTable table;
    table.ensure_permanent(2 * N + 1);
    using Pop = Population<Storage, NoMutation, MultiBreakpoint, NeutralFitness>;
    Pop pop(N, L, {}, {3.0}, {}, table);
    for (std::size_t h = 0; h < 2 * N; ++h)
        for (std::size_t s = 0; s < L; ++s) put(pop.storage(), h, s, AlleleID(h + 1));

    AdvancedSimulation<Pop, FitnessProportionate, ClonalMating> sim(pop, 3);
    sim.run(20);

    bool exact = true;
    for (std::size_t i = 0; i < N; ++i) {
        const AlleleID a = pop.storage().get(2 * i, 0);
        exact = exact && a % 2 == 1;            // haplotype 0 of some ancestor
        for (std::size_t s = 0; s < L; ++s)
            exact = exact && pop.storage().get(2 * i, s) == a &&
                    pop.storage().get(2 * i + 1, s) == a + 1;
    }
    check(exact, backend + ": clones are not exact copies");
}

static void test_selfing_halves_heterozygosity() {
    const std::size_t N = 2000, L = 10;
    AlleleTable table;
    const AlleleID a = table.new_allele({});
    using Pop = Population<DenseHaplotypes, NoMutation, MultiBreakpoint, NeutralFitness>;
    Pop pop(N, L, {}, {1.0}, {}, table);
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t s = 0; s < L; ++s) put(pop.storage(), 2 * i, s, a);

    AdvancedSimulation<Pop, FitnessProportionate, SelfingMating> sim(pop, 4, {}, {1.0});
    sim.run(1);
    for (std::size_t s = 0; s < L; ++s) {
        int het = 0;
        for (std::size_t i = 0; i < N; ++i)
            het += pop.storage().get(2 * i, s) != pop.storage().get(2 * i + 1, s);
        check_near(het / double(N), 0.5, 0.05,
                   "heterozygosity after selfing at site " + std::to_string(s));
    }
}

int main() {
    test_transmission_all<DenseHaplotypes>("Dense");
    test_transmission_all<SparseVariants>("Sparse");
    test_neutral_diversity();
    test_selection_policies();
    test_custom_mating();
    test_clonal<DenseHaplotypes>("Dense");
    test_clonal<SparseVariants>("Sparse");
    test_selfing_halves_heterozygosity();

    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
