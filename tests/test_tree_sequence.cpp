// =============================================================================
// test_tree_sequence.cpp — Checks that recorded genealogies explain the
// genotypes exactly.  Exits non-zero on failure.  tests/check_trees.py checks
// the files with tskit.
//
//   g++ -O2 -std=c++20 -Iinclude -o test_tree_sequence tests/test_tree_sequence.cpp
//   ./test_tree_sequence
// =============================================================================
#include "genetics/gensim.hpp"

#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

using namespace gensim;

static int g_checks = 0, g_failures = 0;

static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_failures; std::printf("FAIL: %s\n", what.c_str()); }
}

// Valid, minimal, and giving exactly these genotypes?  `fixed` are alleles that
// garbage collection has replaced by the reference.
template <typename Pop>
static void check_trees(const TreeSequence& ts, const Pop& pop, const std::string& name,
                        const std::vector<Substitution>& fixed = {}) {
    const std::size_t n = ts.nodes.size(), H = 2 * pop.size(), L = ts.num_sites;
    bool valid = ts.num_samples() == H && L == pop.storage().num_sites();
    std::vector<int> used(n, 0);
    for (const auto& e : ts.edges) {
        valid = valid && e.left < e.right && e.right <= L && e.parent < e.child && e.child < n &&
                ts.nodes[e.parent].birth < ts.nodes[e.child].birth;
        ++used[e.parent];
    }
    for (std::size_t x = 1; x < n; ++x) valid = valid && ts.nodes[x - 1].birth <= ts.nodes[x].birth;
    for (std::size_t x = 0; x < ts.first_sample(); ++x) valid = valid && used[x] > 0;
    for (std::size_t x = ts.first_sample(); x < n; ++x)
        valid = valid && !used[x] && ts.nodes[x].deme == pop.individuals()[(x - ts.first_sample()) / 2].deme;
    check(valid, name + ": valid nodes and edges");

    std::map<std::pair<SiteIndex, AlleleID>, bool> reset;
    for (const auto& s : fixed) reset[{s.site, s.allele_id}] = true;
    bool same = true, unique = true, joined = true;
    std::vector<std::vector<TreeSequence::Mutation>> at(L);
    for (const auto& m : ts.mutations) at[m.site].push_back(m);
    for (SiteIndex site = 0; site < L; ++site) {
        std::vector<std::uint32_t> parent(n, std::uint32_t(n));
        std::vector<int> children(n, 0);
        for (const auto& e : ts.edges)
            if (e.left <= site && site < e.right) {
                unique = unique && parent[e.child] == n;
                parent[e.child] = e.parent;
                ++children[e.parent];
            }
        for (std::size_t x = 0; x < n; ++x)           // only founders may have a single child
            joined = joined && (children[x] != 1 || ts.nodes[x].founder);
        // Parents have smaller numbers than their children.
        std::vector<AlleleID> state(n, kRefAllele);
        std::vector<std::vector<AlleleID>> here(n);
        for (const auto& m : at[site]) here[m.node].push_back(m.allele);     // oldest first
        for (std::size_t x = 0; x < n; ++x) {
            if (parent[x] < n) state[x] = state[parent[x]];
            if (!here[x].empty()) state[x] = here[x].back();
        }
        for (std::size_t h = 0; h < H; ++h) {
            const AlleleID expected = pop.storage().get(h, site), found = state[ts.first_sample() + h];
            same = same && (found == expected || (expected == kRefAllele && reset.count({site, found})));
        }
    }
    check(unique, name + ": one parent per node and site");
    check(joined, name + ": simplified");
    check(same, name + ": mutations on the trees give the genotypes");
}

template <typename Storage>
static void mutate_by_hand(Storage& s, std::size_t h, SiteIndex site, AlleleID a) {
    if constexpr (PointerAccessStorage<Storage>) s.hap_ptr(h)[site] = a;
    else                                         s.set(h, site, a);
}

// Everything at once: changing size, demes, GC and hooks that edit genotypes.
// The results must be the same as without recording.
template <typename Storage, typename Mating, typename Mutation, typename Recombination>
static void test_run(const std::string& name, const Mutation& mut, const Recombination& rec, Mating mating = {}) {
    using Pop = Population<Storage, Mutation, Recombination, AdditiveFitness>;
    using Sim = AdvancedSimulation<Pop, FitnessProportionate, Mating>;
    const std::size_t L = 40;
    auto run = [&](int mode) {              // 0: not recorded, 1: recorded, 2: and simplified all the time
        AlleleTable table;
        Pop pop(20, L, mut, rec, {}, table);
        std::mt19937_64 rng(1);
        for (std::size_t i = 0; i < 20; ++i) pop.individuals()[i].sex = i % 4 > 1 ? Sex::Male : Sex::Female;
        const AlleleID standing = table.new_allele({0, 0.1, 0.5, ""});
        for (std::size_t h = 0; h < 40; h += 3) mutate_by_hand(pop.storage(), h, 7, standing);
        Sim sim(pop, 5, {}, mating);
        DemographicSchedule sizes;
        sizes.add_size_change(20, 50);
        sizes.add_size_change(40, 30);
        sim.set_demographics(sizes).set_gc_interval(10);
        sim.set_migration(DemeAssignment(20, 2), MigrationMatrix::island_model(2, 0.2));
        SimulationEvents<Pop> events;
        events.on_post_advance_mut = [&](Generation g, Pop& p) {
            if (g % 9 == 4) mutate_by_hand(p.storage(), g % p.size(), 11, p.alleles().new_allele({g, 0.0, 0.5, ""}));
        };
        events.on_pre_selection_mut = [&](Generation g, Pop& p) {
            if (g % 13 == 5) mutate_by_hand(p.storage(), 3, g % L, kRefAllele);
        };
        sim.set_events(events);
        if (mode) sim.enable_tree_sequence(true, mode == 1 ? 1000000 : 0);
        std::ostringstream result, file;
        for (const int G : {0, 1, 30, 50}) {
            sim.run(Generation(G));
            if (!mode) continue;
            check_trees(sim.tree_sequence(), pop, name + " after " + std::to_string(sim.generation()), sim.substitutions());
            write_trees(file, sim.tree_sequence());
        }
        for (std::size_t h = 0; h < 2 * pop.size(); ++h)
            for (SiteIndex s = 0; s < L; ++s) result << pop.storage().get(h, s) << ' ';
        result << sim.rng();
        return std::pair{result.str(), file.str()};
    };
    const auto plain = run(0), once = run(1), often = run(2);
    check(plain.first == once.first && plain.first == often.first, name + ": recording changes nothing");
    check(once.second == often.second && once.second.size() > 10000, name + ": the time of simplification does not matter");
}

// Missing copies are isolated samples.
template <typename Storage>
static void test_chromosomes(const std::string& name) {
    auto genome = GenomeSpec::uniform_autosomes(1, 10, 0.05);
    genome.add_sex_chromosomes(10, 10, 0.05).add_mitochondrial(10);
    AlleleTable table;
    using Pop = Population<Storage, BernoulliInfiniteAlleles, ChromosomeRecombination, NeutralFitness>;
    Pop pop(24, 40, {0.002}, ChromosomeRecombination{genome}, {}, table);
    for (std::size_t i = 0; i < 24; ++i) pop.individuals()[i].sex = i % 3 ? Sex::Male : Sex::Female;
    AdvancedSimulation<Pop, FitnessProportionate, SexualMating> sim(pop, 8);
    sim.enable_tree_sequence().run(200);
    const TreeSequence& ts = sim.tree_sequence();
    check_trees(ts, pop, name);
    bool ok = true;
    for (std::size_t h = 0; h < 48; ++h)
        for (std::size_t c = 0; c < 4; ++c) {
            std::size_t covered = 0;
            for (const auto& e : ts.edges)
                if (e.child == ts.first_sample() + h)
                    covered += std::max(std::min(e.right, 10 * c + 10), 10 * c) - std::min(std::max(e.left, 10 * c), 10 * c + 10);
            ok = ok && covered == (has_copy(genome.chromosomes[c].type, h, pop.individuals()[h / 2].sex) ? 10u : 0u);
        }
    check(ok, name + ": ancestry of exactly the copies that exist");
}

// Two copies descend from the same parental copy with probability 1/2N per
// generation, so the time to their common ancestor is 2N on average.
static void test_coalescence() {
    const std::size_t N = 10, R = 1500;
    double sum = 0, squares = 0;
    using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, MultiBreakpoint, NeutralFitness>;
    for (std::size_t r = 0; r < R; ++r) {
        AlleleTable table;
        Pop pop(N, 1, {0.0}, {0.0}, {}, table);
        AdvancedSimulation<Pop> sim(pop, r);
        sim.enable_tree_sequence().run(400);
        const TreeSequence& ts = sim.tree_sequence();
        std::map<std::uint32_t, std::uint32_t> parent;
        for (const auto& e : ts.edges) parent[e.child] = e.parent;
        std::uint32_t a = std::uint32_t(ts.first_sample()), b = a + 2 * std::uint32_t(r % (N - 1)) + 3;
        while (a != b) { std::uint32_t& x = a > b ? a : b; x = parent.at(x); }
        const double t = double(ts.nodes.back().birth - ts.nodes[a].birth);
        sum += t / double(R);
        squares += t * t / double(R);
    }
    const double se = std::sqrt((squares - sum * sum) / double(R));
    check(std::abs(sum - 20) < 4 * se && se < 1, "time to the common ancestor: " + std::to_string(sum));
}

struct NoBreakpoints {
    void operator()(const DenseHaplotypes&, DenseHaplotypes& s, std::size_t a, std::size_t, std::size_t o, std::mt19937_64&) const {
        s.copy_segment(a, o, 0, s.num_sites());
    }
};

static void test_errors() {
    AlleleTable table;
    auto fails = [](auto f) { try { f(); } catch (const std::logic_error&) { return true; } return false; };
    using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, MultiBreakpoint, NeutralFitness>;
    Pop pop(5, 10, {0.01}, {1.0}, {}, table);
    AdvancedSimulation<Pop, FitnessProportionate, SexualMating> sim(pop, 1);
    check(fails([&] { (void)sim.tree_sequence(); }), "not enabled");
    sim.enable_tree_sequence();
    sim.run(1);
    check(sim.extinct() && fails([&] { (void)sim.tree_sequence(); }), "no genealogy of an extinct population");
    pop.restore(DenseHaplotypes(5, 10), {});
    for (std::size_t i = 0; i < 5; ++i) pop.individuals()[i].sex = i % 2 ? Sex::Male : Sex::Female;
    sim.run(20);
    check_trees(sim.tree_sequence(), pop, "after an extinction");
    pop.restore(DenseHaplotypes(7, 10), {});
    check(fails([&] { (void)sim.tree_sequence(); }), "another population");
    sim.restore(0, std::mt19937_64(1), 7);
    check_trees(sim.tree_sequence(), pop, "after a restore");

    using Custom = Population<DenseHaplotypes, BernoulliInfiniteAlleles, NoBreakpoints, NeutralFitness>;
    Custom custom(5, 10, {0.01}, {}, {}, table);
    AdvancedSimulation<Custom> other(custom, 1);
    other.run(2);
    other.enable_tree_sequence();
    check(fails([&] { other.run(1); }), "a policy without breakpoints");
}

// Storage that the recorder knows nothing about.
struct OtherStorage : DenseHaplotypes { using DenseHaplotypes::DenseHaplotypes; };

// Genotypes that were swapped for others must not go unnoticed.
static void test_replaced() {
    AlleleTable table;
    using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, MultiBreakpoint, NeutralFitness>;
    Pop pop(6, 10, {0.05}, {1.0}, {}, table);
    AdvancedSimulation<Pop> sim(pop, 1);
    sim.enable_tree_sequence().run(5);
    const DenseHaplotypes old = pop.storage();
    sim.run(5);
    pop.storage() = old;
    bool noticed = false;
    try { sim.run(1); } catch (const std::logic_error&) { noticed = true; }
    check(noticed, "replaced genotypes");
}

int main() {
    const BernoulliInfiniteAlleles infinite{0.002};
    const BernoulliFiniteAlleles finite{0.01, 3};
    test_run<DenseHaplotypes, RandomMating>("dense", infinite, MultiBreakpoint{2.0});
    test_run<SparseVariants, RandomMating>("sparse", infinite, MultiBreakpoint{2.0});
    test_run<DenseHaplotypes, SexualMating>("dense, finite alleles", finite, SingleCrossover{});
    test_run<SparseVariants, SexualMating>("sparse, finite alleles", finite, SingleCrossover{});
    test_run<DenseHaplotypes, ClonalMating>("clonal", infinite, MultiBreakpoint{1.0});
    // Conversion by a gene drive is recorded as a mutation.  The drive is the allele test_run puts at site 7;
    // no allele becomes resistant.
    const Driven<MultiBreakpoint, GeneDrive> driven{{2.0}, GeneDrive{}.add(7, 1, 1000000, 0.8, 0.0)};
    test_run<DenseHaplotypes, RandomMating>("dense, gene drive", infinite, driven);
    test_run<SparseVariants, RandomMating>("sparse, gene drive", infinite, driven);
    test_run<DenseHaplotypes, SelfingMating>("selfing", infinite, MappedCrossover{RecombinationMap::uniform(40, 0.02)}, {0.7});
    test_run<OtherStorage, RandomMating>("other storage", infinite, MultiBreakpoint{2.0});
    test_replaced();
    test_chromosomes<DenseHaplotypes>("dense chromosomes");
    test_chromosomes<SparseVariants>("sparse chromosomes");
    test_coalescence();
    test_errors();
    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
