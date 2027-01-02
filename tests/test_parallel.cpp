// =============================================================================
// test_parallel.cpp — Checks on simulations that use several threads.
// Exits non-zero on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -pthread -o test_parallel tests/test_parallel.cpp
//   ./test_parallel
//
// The results must not depend on the number of threads.
// =============================================================================
#include "genetics/gensim.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gensim;

static int g_checks = 0, g_failures = 0;

static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_failures; std::printf("FAIL: %s\n", what.c_str()); }
}

// Everything about a population, for comparing two of them.
template <typename Pop>
static std::string describe(const Pop& pop) {
    std::ostringstream os;
    const auto& s = pop.storage();
    os << pop.size() << ' ' << pop.alleles().size() << '\n';
    for (std::size_t h = 0; h < s.num_haplotypes(); ++h) {
        for (SiteIndex site = 0; site < s.num_sites(); ++site)
            if (const AlleleID a = s.get(h, site); a != kRefAllele)
                os << site << ':' << a << '(' << pop.alleles()[a].sel_coeff << ") ";
        os << '\n';
    }
    for (const Individual& x : pop.individuals()) {
        os << x.index << ' ' << int(x.sex) << ' ' << x.deme;
        for (const double v : x.info_fields) os << ' ' << v;
        os << '\n';
    }
    return os.str();
}

// ── The helper itself ───────────────────────────────────────────────────────
static void test_blocks() {
    for (const std::size_t threads : {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{16}})
        for (const std::size_t count : {std::size_t{0}, std::size_t{1}, std::size_t{7}, std::size_t{8}, std::size_t{1000}}) {
            std::vector<std::atomic<int>> seen(count);
            std::atomic<bool> right{true};
            detail::for_each_block(count, 8, threads, [&](std::size_t block, std::size_t begin, std::size_t end) {
                if (begin != 8 * block || end > count || end <= begin || end - begin > 8) right = false;
                for (std::size_t i = begin; i < end; ++i) ++seen[i];
            });
            bool once = true;
            for (const auto& n : seen) once = once && n == 1;
            check(right && once, "every item is in one block, " + std::to_string(count) + " items, " +
                                 std::to_string(threads) + " threads");
        }
    bool passed_on = false;
    try {
        detail::for_each_block(1000, 8, 4, [](std::size_t block, std::size_t, std::size_t) {
            if (block == 50) throw std::invalid_argument("block 50");
        });
    } catch (const std::invalid_argument& e) { passed_on = std::string(e.what()) == "block 50"; }
    check(passed_on, "an exception in a thread is passed on");
    check(detail::block_seed(1, 0) != detail::block_seed(1, 1) && detail::block_seed(1, 0) != detail::block_seed(2, 0) &&
          detail::block_seed(5, 9) == detail::block_seed(5, 9) && hardware_threads() >= 1, "seeds of blocks");
}

// ── The same results for every number of threads ────────────────────────────
struct Upbringing {
    void inherit(Individual& child, const Individual& mother, const Individual&, std::mt19937_64& rng) const {
        child.info_fields = {mother.info_fields.empty() ? 0.0 : mother.info_fields[0] + 1,
                             double(std::uniform_int_distribution<int>(0, 9)(rng))};
    }
};
struct RaisedCrossovers : MultiBreakpoint, Upbringing {};

template <typename Storage, typename Rec, typename Mating, typename Setup>
static void test_same(const std::string& name, Rec rec, Mating mating, Setup setup, std::size_t L = 60) {
    std::string first, serial, trees_first;
    for (const std::size_t threads : {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{8}}) {
        AlleleTable table;
        using Pop = Population<Storage, DFEMutation, Rec, MultiplicativeFitness>;
        Pop pop(300, L, DFEMutation{0.002, ExponentialDFE{-0.02}, 0.3}, rec, {}, table);
        for (std::size_t i = 0; i < pop.size(); ++i) pop.individuals()[i].sex = i % 2 ? Sex::Male : Sex::Female;
        AdvancedSimulation<Pop, FitnessProportionate, Mating> sim(pop, 42, {}, mating);
        sim.set_threads(threads).set_gc_interval(7).enable_ancestry().enable_tree_sequence();
        setup(sim, pop);
        sim.run(30);
        const std::string now = describe(pop);
        std::ostringstream trees;
        if (!sim.extinct()) write_trees(trees, sim.tree_sequence());
        if (threads == 0) { serial = now; continue; }
        if (threads == 1) { first = now; trees_first = trees.str(); }
        check(now == first, name + ": " + std::to_string(threads) + " threads give the results of 1");
        check(trees.str() == trees_first && !trees_first.empty(), name + ": " + std::to_string(threads) + " threads, genealogy");
        check(sim.ancestry()->size() > 0 && pop.size() > 50 && pop.segregating_sites() > 5, name + ": a real run");
    }
    check(first != serial, name + ": blocks have random numbers of their own");
}

template <typename Storage>
static void test_same_all(const std::string& b) {
    auto nothing = [](auto&, auto&) {};
    test_same<Storage>(b + ", random mating", MultiBreakpoint{2.0}, RandomMating{}, nothing);
    test_same<Storage>(b + ", two sexes", SingleCrossover{}, SexualMating{}, nothing);
    test_same<Storage>(b + ", selfing", MultiBreakpoint{1.0}, SelfingMating{0.5}, nothing);
    test_same<Storage>(b + ", clones", MultiBreakpoint{1.0}, ClonalMating{}, nothing);
    test_same<Storage>(b + ", inherit", RaisedCrossovers{{1.0}, {}}, RandomMating{}, nothing);
    // The first two alleles made: the drive and its resistant allele.
    test_same<Storage>(b + ", gene drive", Driven<MultiBreakpoint, GeneDrive>{{1.0}, GeneDrive{}.add(30, 1, 2, 0.9, 0.2)}, RandomMating{},
                       [](auto&, auto& pop) {
        const AlleleID drive = pop.alleles().new_allele({0, -0.2, 0.5, "drive"});
        (void)pop.alleles().new_allele({});
        for (std::size_t h = 0; h < 60; ++h) {
            if constexpr (requires { pop.storage().hap_ptr(h); }) pop.storage().hap_ptr(h)[30] = drive;
            else pop.storage().set(h, 30, drive);
        }
    });
    test_same<Storage>(b + ", demes and a schedule", MultiBreakpoint{1.0}, RandomMating{}, [](auto& sim, auto& pop) {
        DemographicSchedule sizes;
        sizes.add_bottleneck(5, 60, 5, 500);
        sim.set_migration(DemeAssignment(pop.size(), 3), MigrationMatrix::island_model(3, 0.05)).set_demographics(sizes);
    });
    test_same<Storage>(b + ", size from fitness", MultiBreakpoint{1.0}, RandomMating{}, [](auto& sim, auto&) {
        sim.set_dynamics({.capacity = 700, .growth = 1.8});
    });
    GenomeSpec genome = GenomeSpec::uniform_autosomes(2, 20, 0.02);
    genome.chromosomes.push_back({2, "X", 15, ChromosomeType::X, 0.02, {}});
    genome.chromosomes.push_back({3, "Y", 5, ChromosomeType::Y, 0.0, {}});
    test_same<Storage>(b + ", chromosomes", ChromosomeRecombination{genome}, SexualMating{}, nothing, genome.total_sites());
}

// ── Still a correct simulation ──────────────────────────────────────────────
template <typename Storage>
static void test_inheritance(const std::string& b) {
    // Heterozygous parents pass on either allele half the time, at every site,
    // and the blocks do not repeat each other.
    const std::size_t N = 4000, L = 12;
    AlleleTable table;
    const AlleleID a = table.new_allele({});
    struct NoMutation {
        void operator()(Storage&, AlleleTable&, Generation, std::mt19937_64&) const {}
    };
    using Pop = Population<Storage, NoMutation, MultiBreakpoint, NeutralFitness>;
    Pop pop(N, L, {}, {1.5}, {}, table);
    auto put = [&](std::size_t h, SiteIndex s) {
        if constexpr (requires { pop.storage().hap_ptr(h); }) pop.storage().hap_ptr(h)[s] = a;
        else pop.storage().set(h, s, a);
    };
    for (std::size_t i = 0; i < N; ++i)
        for (SiteIndex s = 0; s < L; ++s) put(2 * i + (i + s) % 2, s);
    AdvancedSimulation<Pop> sim(pop, 3);
    sim.set_threads(4).run(1);
    bool mendel = true;
    for (SiteIndex s = 0; s < L; ++s) {
        double copies = 0;
        for (std::size_t h = 0; h < 2 * N; ++h) copies += pop.storage().get(h, s) == a;
        mendel = mendel && std::abs(copies / double(2 * N) - 0.5) < 0.025;
    }
    check(mendel, b + ": half the gametes carry each allele");
    std::size_t alike = 0;
    const std::size_t B = AdvancedSimulation<Pop>::kOffspringBlock;
    for (std::size_t i = 0; i + B < N; ++i) {
        bool same = true;
        for (SiteIndex s = 0; s < L; ++s)
            for (std::size_t k = 0; k < 2; ++k)
                same = same && pop.storage().get(2 * i + k, s) == pop.storage().get(2 * (i + B) + k, s);
        alike += same;
    }
    check(alike < N / 20, b + ": blocks differ");

    // Fitness is the same however it is computed.
    AlleleTable t2;
    using Selected = Population<Storage, DFEMutation, MultiBreakpoint, AdditiveFitness>;
    Selected sel(500, 200, DFEMutation{0.01, ExponentialDFE{-0.05}, 0.5}, {1.0}, {}, t2);
    AdvancedSimulation<Selected> s2(sel, 1);
    s2.run(5);
    sel.compute_fitness();
    const std::vector<Fitness> one = sel.fitness();
    sel.compute_fitness(5);
    check(one == sel.fitness() && *std::min_element(one.begin(), one.end()) < 1, b + ": fitness on several threads");
}

// Sparse storage: what the threads leave behind is as compact as always.
static void test_sparse_layout() {
    AlleleTable table;
    using Pop = Population<SparseVariants, BernoulliInfiniteAlleles, MultiBreakpoint, NeutralFitness>;
    Pop pop(40, 5000, {0.0005}, {1.0}, {}, table);
    AdvancedSimulation<Pop> sim(pop, 1);
    sim.set_threads(3).run(60);
    const auto& variants = pop.storage().variants();
    bool sorted = true, used = true, sized = true;
    for (std::size_t v = 0; v < variants.size(); ++v) {
        sorted = sorted && (v == 0 || variants[v - 1].pos < variants[v].pos);
        used = used && std::any_of(variants[v].alleles.begin(), variants[v].alleles.end(),
                                   [](AlleleID x) { return x != kRefAllele; });
        sized = sized && variants[v].alleles.size() == 80;
    }
    check(!variants.empty() && sorted && used && sized, "sparse variants are sorted and carried by somebody");
}

// An error in a thread reaches the caller.
static void test_errors() {
    AlleleTable table;
    GenomeSpec genome = GenomeSpec::uniform_autosomes(1, 10);
    genome.chromosomes.push_back({1, "X", 10, ChromosomeType::X, 0.01, {}});
    using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, ChromosomeRecombination, NeutralFitness>;
    Pop pop(600, 20, {0.001}, ChromosomeRecombination{genome}, {}, table);   // hermaphrodites: no sex chromosomes possible
    AdvancedSimulation<Pop> sim(pop, 1);
    sim.set_threads(4);
    bool refused = false;
    try { sim.run(1); } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "an error while producing offspring is reported");
}

int main() {
    test_blocks();
    test_same_all<DenseHaplotypes>("dense");
    test_same_all<SparseVariants>("sparse");
    test_inheritance<DenseHaplotypes>("dense");
    test_inheritance<SparseVariants>("sparse");
    test_sparse_layout();
    test_errors();
    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
