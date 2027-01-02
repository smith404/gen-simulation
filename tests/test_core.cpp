// =============================================================================
// test_core.cpp — Checks on monogamy, extinction, fitness limits, zero rates,
// mixture DFEs, run() and checkpoints.  Exits non-zero on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -o test_core tests/test_core.cpp
//   ./test_core
//
// Writes temporary checkpoint files to the system's temporary directory.
// =============================================================================
#include "genetics/gensim.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

using namespace gensim;

static int g_checks = 0, g_failures = 0;

static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_failures; std::printf("FAIL: %s\n", what.c_str()); }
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

// ── Monogamy ────────────────────────────────────────────────────────────────
static void test_monogamy(bool sexes, std::size_t N, std::size_t max_breeders) {
    const std::string name = sexes ? "monogamy, two sexes" : "monogamy, hermaphrodites";
    AlleleTable table;
    using Pop = Population<DenseHaplotypes, NoMutation, MultiBreakpoint, NeutralFitness>;
    Pop pop(N, 4, {}, {1.0}, {}, table);
    if (sexes)
        for (std::size_t i = 0; i < N; ++i)        // one in three is male
            pop.individuals()[i].sex = i % 3 ? Sex::Female : Sex::Male;
    AdvancedSimulation<Pop, FitnessProportionate, MonogamousMating> sim(pop, 3);
    sim.enable_ancestry();
    sim.run(5);

    bool faithful = true, roles = true, renewed = false, limit = true;
    std::map<std::size_t, std::size_t> previous;
    for (Generation g = 1; g <= 5; ++g) {
        std::map<std::size_t, std::size_t> partner;
        for (const auto* r : sim.ancestry()->offspring_of_generation(g)) {
            const auto a = r->parent0.index, b = r->parent1.index;
            faithful = faithful && a != b && partner.try_emplace(a, b).first->second == b &&
                       partner.try_emplace(b, a).first->second == a;
            if (sexes) roles = roles && a % 3 != 0 && b % 3 == 0;
        }
        limit = limit && partner.size() <= max_breeders;
        renewed = renewed || (g > 1 && partner != previous);
        previous = partner;
    }
    check(faithful, name + ": an individual had two partners in one generation");
    check(roles, name + ": parent0 must be the mother and parent1 the father");
    check(renewed, name + ": pairs are not renewed between generations");
    check(limit, name + ": unpaired individuals reproduced");
}
static_assert(MatingSystemConcept<MonogamousMating>);

// ── Extinction ──────────────────────────────────────────────────────────────
static void test_extinction() {
    AlleleTable table;
    const AlleleID lethal = table.new_allele({0, -1.0, 1.0, {}});
    using Pop = Population<DenseHaplotypes, NoMutation, MultiBreakpoint, AdditiveFitness>;
    Pop pop(10, 3, {}, {1.0}, {}, table);
    for (std::size_t h = 0; h < 20; ++h) pop.storage().hap_ptr(h)[1] = lethal;

    // Nobody can reproduce: the next generation is empty, and the run ends.
    const DenseHaplotypes doomed = pop.storage();
    Simulation<Pop> basic(pop, 1);
    basic.run(5);
    check(basic.extinct() && basic.generation() == 1 && pop.size() == 0 && pop.extinct() &&
          pop.storage().num_individuals() == 0 && pop.fitness().empty(), "extinction, basic driver");
    basic.step(1);
    pop.compute_fitness();
    check(pop.mean_fitness() == 0 && pop.segregating_sites() == 0, "an empty population can be asked");
    std::mt19937_64 rng(1);
    check(throws<std::logic_error>([&] { pop.set_offspring_size(5, rng); }), "an extinct population cannot grow");

    int hooks = 0;
    SimulationEvents<Pop> events;
    events.on_generation_end = [&](Generation, const Pop&) { ++hooks; };
    pop.restore(doomed, {});
    AdvancedSimulation<Pop> adv(pop, 1);
    adv.set_events(events).enable_ancestry().set_gc_interval(1);
    adv.run(5);
    check(adv.extinct() && adv.generation() == 1 && pop.size() == 0 && hooks == 0 &&
          adv.ancestry()->size() == 0, "extinction, advanced driver");
    adv.run(5);
    check(adv.generation() == 1, "an extinct population does not run on");

    // A single viable individual is the parent of everyone.
    pop.restore(doomed, {});
    pop.storage().hap_ptr(14)[1] = pop.storage().hap_ptr(15)[1] = kRefAllele;
    AdvancedSimulation<Pop> one(pop, 1);
    one.enable_ancestry();
    one.run(1);
    bool only7 = true;
    for (const auto& r : one.ancestry()->records())
        only7 = only7 && r.parent0.index == 7 && r.parent1.index == 7;
    check(only7 && !one.extinct() && pop.size() == 10, "only the viable individual reproduces");

    AdvancedSimulation<Pop, FitnessProportionate, SexualMating> sexual(pop, 1);
    sexual.run(3);
    check(sexual.extinct() && sexual.generation() == 1, "sexual mating without sexes");
}

// ── Multiplicative fitness ──────────────────────────────────────────────────
template <typename Storage>
static void test_lethal_sites() {
    AlleleTable table;
    const AlleleID a = table.new_allele({0, -1.5, 1.0, {}});
    Storage s(3, 4);                // 0: two lethal sites, 1: one, 2: both het
    for (std::size_t h : {0, 1}) { s.offspring_set(h, 0, a); s.offspring_set(h, 2, a); }
    for (std::size_t h : {2, 3}) s.offspring_set(h, 0, a);
    s.offspring_set(4, 0, a);
    s.offspring_set(4, 2, a);
    s.swap_buffers();
    for (std::size_t i = 0; i < 3; ++i)
        check(MultiplicativeFitness{}(s, i, table) == 0.0,
              "multiplicative fitness of a lethal genotype");
}

// ── Zero rates and tiny genomes ─────────────────────────────────────────────
template <typename Storage, typename Mut, typename Rec>
static void run_small(const std::string& name, Mut mut, Rec rec, std::size_t L) {
    AlleleTable table;
    using Pop = Population<Storage, Mut, Rec, NeutralFitness>;
    Pop pop(8, L, mut, rec, {}, table);
    const AlleleID a = table.new_allele({});
    for (std::size_t h = 0; h < 16; h += 2)
        for (std::size_t i = 0; i < L; ++i) pop.storage().offspring_set(h, i, a);
    pop.advance();
    Simulation<Pop> sim(pop, 1);
    sim.run(3);
    bool intact = true;              // no crossover: each haplotype is uniform
    for (std::size_t h = 0; h < 16; ++h)
        for (std::size_t i = 1; i < L; ++i)
            intact = intact && pop.storage().get(h, i) == pop.storage().get(h, 0);
    check(intact && table.size() <= 5, name);
}

template <typename Storage>
static void test_zero_rates() {
    const auto none = MutationRateMap::uniform(6, 0.0);
    const MultiBreakpoint no_rec{0.0};
    run_small<Storage>("no mutation, infinite alleles", BernoulliInfiniteAlleles{0.0}, no_rec, 6);
    run_small<Storage>("no mutation, finite alleles", BernoulliFiniteAlleles{0.0, 4}, no_rec, 6);
    run_small<Storage>("one allele, finite alleles", BernoulliFiniteAlleles{0.5, 1}, no_rec, 6);
    run_small<Storage>("no mutation, DFE", DFEMutation{0.0, FixedDFE{}, 0.5}, no_rec, 6);
    run_small<Storage>("no mutation, mapped", MappedMutation{none}, no_rec, 6);
    run_small<Storage>("no mutation, regional", RegionalDFEMutation{none, {}}, no_rec, 6);
    run_small<Storage>("one site, multi-breakpoint", NoMutation{}, MultiBreakpoint{2.0}, 1);
    run_small<Storage>("one site, single crossover", NoMutation{}, SingleCrossover{}, 1);
    run_small<Storage>("one site, mapped crossover", NoMutation{},
                       MappedCrossover{RecombinationMap::uniform(1, 0.5)}, 1);
}

// ── Mixture DFE ─────────────────────────────────────────────────────────────
static void test_mixture() {
    const MixtureDFE mix{{{0.7, FixedDFE{0.0}}, {0.0, FixedDFE{9.0}},
                          {0.2, FixedDFE{-0.1}}, {0.1, FixedDFE{0.05}}}};
    AlleleTable table(200000);
    DenseHaplotypes s(500, 100);
    std::mt19937_64 rng(4);
    DFEMutation{1.0, mix, 0.5}(s, table, 0, rng);
    std::map<double, double> share;
    for (std::size_t i = 1; i < table.size(); ++i)
        share[table[AlleleID(i)].sel_coeff] += 1.0 / double(table.size() - 1);
    check(share.size() == 3 && std::abs(share[0.0] - 0.7) < 0.01 &&
          std::abs(share[-0.1] - 0.2) < 0.01 && std::abs(share[0.05] - 0.1) < 0.01,
          "mixture DFE in a mutation policy");
    check(throws<std::invalid_argument>([&] { (void)MixtureDFE{}(rng); }), "empty mixture");
}

// ── Running in several parts ────────────────────────────────────────────────
static void test_run_twice() {
    auto run = [](std::vector<Generation> parts) {
        AlleleTable table;
        using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles,
                               MultiBreakpoint, NeutralFitness>;
        Pop pop(20, 50, {1e-2}, {1.0}, {}, table);
        Simulation<Pop> sim(pop, 1);
        for (auto g : parts) sim.run(g);
        std::vector<Generation> origin;
        for (std::size_t i = 1; i < table.size(); ++i) origin.push_back(table[AlleleID(i)].origin_gen);
        return origin;
    };
    const auto whole = run({20}), split = run({10, 10});
    check(whole == split && *std::max_element(split.begin(), split.end()) == 19,
          "mutation origin when run() is called twice");
}

// ── Checkpoints ─────────────────────────────────────────────────────────────
template <typename Storage>
static bool same_genotypes(const Storage& a, const Storage& b) {
    if (a.num_haplotypes() != b.num_haplotypes() || a.num_sites() != b.num_sites()) return false;
    for (std::size_t h = 0; h < a.num_haplotypes(); ++h)
        for (std::size_t i = 0; i < a.num_sites(); ++i)
            if (a.get(h, i) != b.get(h, i)) return false;
    return true;
}

template <typename Storage>
static void test_checkpoint(const std::string& name) {
    using Pop = Population<Storage, DFEMutation, MultiBreakpoint, AdditiveFitness>;
    using Sim = AdvancedSimulation<Pop, FitnessProportionate, SexualMating>;
    const DFEMutation mut{5e-3, GammaDFE{-0.02, 0.3}, 0.3};
    DemographicSchedule sched;                  // growth spans the checkpoint
    sched.add_exponential_growth(10, 0.02);
    const auto path = (std::filesystem::temp_directory_path() /
                       ("gensim_test_core_" + name + ".ckpt")).string();

    AlleleTable t1;
    Pop p1(20, 30, mut, {1.0}, {}, t1);
    std::mt19937_64 rng(8);
    p1.assign_sex(0.4, rng);
    p1.individuals()[3].traits = {1.5, -2.0};
    Sim s1(p1, 5);
    s1.set_demographics(sched).set_gc_interval(7);
    s1.run(30);
    p1.individuals()[3].traits = {1.5, -2.0};
    save_checkpoint(path, s1);
    s1.run(30);

    AlleleTable t2;
    Pop p2(6, 30, mut, {1.0}, {}, t2);          // size comes from the file
    Sim s2(p2, 999);
    s2.set_demographics(sched).set_gc_interval(7);
    resume_checkpoint(path, s2);
    check(s2.generation() == 30 && p2.individuals()[3].traits == std::vector<double>{1.5, -2.0},
          name + ": generation and individual records are restored");
    s2.run(30);
    bool sexes = p1.size() == p2.size();
    for (std::size_t i = 0; sexes && i < p1.size(); ++i)
        sexes = p1.individuals()[i].sex == p2.individuals()[i].sex;
    check(same_genotypes(p1.storage(), p2.storage()) && sexes && t1.size() == t2.size() &&
          p1.fitness() == p2.fitness(), name + ": a resumed run differs from the original");

    // Cut the file anywhere: loading must fail and change nothing.
    const auto full = std::filesystem::file_size(path);
    bool caught = true;
    for (std::uintmax_t size = 0; size < full; size += 1 + full / 97) {
        std::filesystem::copy_file(path, path + ".cut",
                                   std::filesystem::copy_options::overwrite_existing);
        std::filesystem::resize_file(path + ".cut", size);
        AlleleTable t3;
        Pop p3(6, 30, mut, {1.0}, {}, t3);
        Sim s3(p3, 1);
        caught = caught && throws<std::runtime_error>([&] { resume_checkpoint(path + ".cut", s3); }) &&
                 p3.size() == 6 && t3.size() == 1 && s3.generation() == 0;
    }
    check(caught, name + ": truncated checkpoint was accepted");

    // The lower-level functions, and resuming from a file without individuals.
    save_checkpoint(path, 12, p1.storage(), t1, s1.rng());
    AlleleTable t4;
    Pop p4(6, 30, mut, {1.0}, {}, t4);
    Simulation<Pop> s4(p4, 1);
    resume_checkpoint(path, s4);
    check(s4.generation() == 12 && p4.size() == p1.size() && s4.rng() == s1.rng() &&
          same_genotypes(p1.storage(), p4.storage()), name + ": basic checkpoint");
    AlleleTable t5;
    if constexpr (std::same_as<Storage, DenseHaplotypes>)
        check(same_genotypes(load_checkpoint_dense(path, t5).storage, p1.storage()), name + ": load_checkpoint");
    else
        check(same_genotypes(load_checkpoint_sparse(path, t5).storage, p1.storage()), name + ": load_checkpoint");

    std::filesystem::remove(path);
    std::filesystem::remove(path + ".cut");
}

int main() {
    test_monogamy(false, 21, 20);
    test_monogamy(true, 30, 20);
    test_extinction();
    test_lethal_sites<DenseHaplotypes>();
    test_lethal_sites<SparseVariants>();
    test_zero_rates<DenseHaplotypes>();
    test_zero_rates<SparseVariants>();
    test_mixture();
    test_run_twice();
    test_checkpoint<DenseHaplotypes>("Dense");
    test_checkpoint<SparseVariants>("Sparse");

    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
