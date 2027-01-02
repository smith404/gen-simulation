// =============================================================================
// test_migration.cpp — Checks on demes and migration, by following who the
// parents were and against theory for Fst.  Exits non-zero on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -o test_migration tests/test_migration.cpp
//   ./test_migration
// =============================================================================
#include "genetics/gensim.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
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
using Pop = Population<DenseHaplotypes, NoMutation, MultiBreakpoint, NeutralFitness>;

static void test_matrices() {
    const auto line = MigrationMatrix::stepping_stone(4, 0.2);
    check(line.is_valid() && line.get(0, 1) == 0.1 && line.get(2, 1) == 0.1 && line.get(0, 2) == 0 &&
          std::abs(line.get(0, 0) - 0.9) < 1e-12 && std::abs(line.get(1, 1) - 0.8) < 1e-12, "stepping stones");
    check(MigrationMatrix::island_model(1, 0.3).is_valid(), "one island");
    check(MigrationMatrix::island_model(3, 1).is_valid(), "everyone migrates");
    check(throws<std::invalid_argument>([] { (void)MigrationMatrix::island_model(3, 1.5); }), "rate above 1");

    AlleleTable t;
    Pop pop(6, 2, {}, {}, {}, t);
    AdvancedSimulation<Pop> sim(pop, 1);
    MigrationMatrix bad(2);
    bad.set(0, 1, 0.5);
    check(throws<std::invalid_argument>([&] { sim.set_migration(bad); }), "rows must sum to 1");
    bad.set(0, 0, 1.5); bad.set(0, 1, -0.5);
    check(throws<std::invalid_argument>([&] { sim.set_migration(bad); }), "no negative entries");
    check(throws<std::invalid_argument>([&] { sim.set_migration(DemeAssignment(6, 3), MigrationMatrix(2)); }), "number of demes must match");
    sim.set_migration(MigrationMatrix(2));
    check(throws<std::invalid_argument>([&] { sim.run(1); }), "individuals need a deme");
}

// Where parents come from, with every mating system.
template <typename Mating>
static void test_sources(const std::string& name, Mating mating = {}) {
    const std::size_t N = 300;
    const Generation G = 100;
    AlleleTable t;
    Pop pop(N, 2, {}, {}, {}, t);
    std::vector<DemeID> where(N);                 // unequal sizes, interleaved
    for (std::size_t i = 0; i < N; ++i) {
        where[i] = i % 6 == 0 ? 0 : i % 6 < 3 ? 1 : 2;
        pop.individuals()[i].sex = (i / 6) % 2 ? Sex::Male : Sex::Female;
        pop.individuals()[i].traits = {double(i % 7)};
    }
    MigrationMatrix m(3);
    const double M[3][3] = {{0.7, 0.3, 0}, {0.1, 0.8, 0.1}, {0, 0.05, 0.95}};
    for (DemeID i = 0; i < 3; ++i) for (DemeID j = 0; j < 3; ++j) m.set(i, j, M[i][j]);

    AdvancedSimulation<Pop, FitnessProportionate, Mating> sim(pop, 5, {}, mating);
    sim.set_migration(DemeAssignment(where), m).enable_ancestry();
    sim.run(G);

    double count[3][3] = {}, total[3] = {};
    bool together = true;
    for (const auto& r : sim.ancestry()->records()) {
        const DemeID to = where[r.offspring.index], from = where[r.parent0.index];
        together = together && from == where[r.parent1.index];
        ++count[to][from];
        ++total[to];
    }
    check(together, name + ": both parents from one deme");
    bool rates = true;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const double se = std::sqrt(M[i][j] * (1 - M[i][j]) / total[i]);
            rates = rates && std::abs(count[i][j] / total[i] - M[i][j]) <= 4.5 * se;
        }
    check(rates, name + ": rates follow the matrix");
}

// Without migration, demes never exchange alleles.
static void test_isolation() {
    AlleleTable t;
    Pop pop(40, 5, {}, {}, {}, t);
    const DemeAssignment demes(40, 4);
    for (std::size_t h = 0; h < 80; ++h)
        for (std::size_t s = 0; s < 5; ++s) pop.storage().hap_ptr(h)[s] = demes.deme_of(h / 2) + 1;
    AdvancedSimulation<Pop> sim(pop, 2);
    sim.set_migration(demes, MigrationMatrix(4));
    sim.run(50);
    bool apart = true;
    for (std::size_t h = 0; h < 80; ++h) apart = apart && pop.storage().get(h, 0) == demes.deme_of(h / 2) + 1;
    check(apart, "isolated demes stay apart");
}

// Selection acts within demes: a bad deme keeps its size.
static void test_soft_selection() {
    AlleleTable t;
    const AlleleID bad = t.new_allele({0, -0.9, 0.5, ""});
    using Sel = Population<DenseHaplotypes, NoMutation, MultiBreakpoint, AdditiveFitness>;
    Sel pop(40, 1, {}, {}, {}, t);
    for (std::size_t h = 0; h < 40; ++h) pop.storage().hap_ptr(h)[0] = bad;      // all of deme 0
    AdvancedSimulation<Sel> sim(pop, 3);
    sim.set_migration(DemeAssignment(40, 2), MigrationMatrix(2));
    sim.run(20);
    std::size_t copies = 0;
    for (std::size_t h = 0; h < 80; ++h) copies += pop.storage().get(h, 0) == bad;
    check(copies == 40, "selection within demes only");
}

static void test_changes() {
    AlleleTable t;
    Pop pop(90, 3, {}, {}, {}, t);
    AdvancedSimulation<Pop> sim(pop, 4);
    DemographicSchedule sizes;
    sizes.add_size_change(3, 30);
    sizes.add_size_change(6, 300);
    sim.set_migration(DemeAssignment(90, 3), MigrationMatrix::island_model(3, 0.1)).set_demographics(sizes);
    sim.run(4);
    check(pop.size() == 30 && DemeAssignment(pop.individuals(), 3).total_size() == 30, "demes after shrinking");
    sim.run(6);
    const DemeAssignment after(pop.individuals());
    check(pop.size() == 300 && after.num_demes() == 3 && after.deme_size(0) > 30, "demes after growing");

    // An empty deme sends nobody; its share goes to the others.
    Pop half(20, 1, {}, {}, {}, t);
    AdvancedSimulation<Pop> sim2(half, 4);
    sim2.set_migration(DemeAssignment(std::vector<DemeID>(20, 0)), MigrationMatrix(1));
    for (auto& ind : half.individuals()) ind.deme = 1;
    sim2.set_migration(MigrationMatrix::island_model(2, 0.5));
    sim2.run(3);
    check(sim2.generation() == 3, "an empty deme sends no migrants");
    half.individuals()[0].deme = 0;
    sim2.set_migration(MigrationMatrix::island_model(2, 1));
    sim2.run(1);
    half.individuals()[0].deme = 1;
    sim2.run(3);
    check(sim2.extinct() && sim2.generation() == 5 && half.size() == 0, "no possible source");

    // A deme without males cannot reproduce: it is empty afterwards, and the
    // other carries on.
    auto without_males = [&](Pop& sexes) {
        for (std::size_t i = 0; i < 20; ++i) sexes.individuals()[i].sex = i < 10 || i % 2 ? Sex::Female : Sex::Male;
    };
    Pop sexes(20, 1, {}, {}, {}, t);
    without_males(sexes);
    AdvancedSimulation<Pop, FitnessProportionate, SexualMating> sim3(sexes, 4);
    sim3.set_migration(DemeAssignment(20, 2), MigrationMatrix(2)).enable_ancestry();
    sim3.run(5);
    bool second = true;
    for (const Individual& x : sexes.individuals()) second = second && x.deme == 1 && x.index < 10;
    check(!sim3.extinct() && sim3.generation() == 5 && sexes.size() == 10 && second &&
          sim3.ancestry()->size() == 50, "a deme without males dies out");

    // With migration its offspring come from the other deme instead.
    Pop mixed(20, 1, {}, {}, {}, t);
    without_males(mixed);
    AdvancedSimulation<Pop, FitnessProportionate, SexualMating> sim4(mixed, 4);
    sim4.set_migration(DemeAssignment(20, 2), MigrationMatrix::island_model(2, 0.2)).enable_ancestry();
    sim4.run(1);
    bool from_second = true;
    for (const auto& r : sim4.ancestry()->records())
        from_second = from_second && r.parent0.index >= 10 && r.parent1.index >= 10;
    check(mixed.size() == 20 && from_second, "a deme without males receives its offspring from the other");
}

static void test_checkpoint() {
    const auto path = (std::filesystem::temp_directory_path() / "gensim_test_migration.ckpt").string();
    AlleleTable t1, t2;
    auto founders = [](Pop& p) {
        for (std::size_t h = 0; h < 120; ++h)
            for (std::size_t s = 0; s < 4; ++s) p.storage().hap_ptr(h)[s] = AlleleID(h % 3);
    };
    for (auto* t : {&t1, &t2}) t->ensure_permanent(3);
    Pop a(60, 4, {}, {}, {}, t1), b(60, 4, {}, {}, {}, t2);
    founders(a);
    const auto m = MigrationMatrix::island_model(3, 0.2);
    AdvancedSimulation<Pop> x(a, 6), y(b, 99);
    x.set_migration(DemeAssignment(60, 3), m);
    x.run(5);
    save_checkpoint(path, x);
    x.run(5);
    y.set_migration(m);
    resume_checkpoint(path, y);
    y.run(5);
    bool same = true;
    for (std::size_t h = 0; h < 120; ++h)
        for (std::size_t s = 0; s < 4; ++s) same = same && a.storage().get(h, s) == b.storage().get(h, s);
    check(same, "a resumed simulation continues identically");
    std::filesystem::remove(path);
}

// Equilibrium Fst in the finite island model against the exact recursion for
// the probability that two alleles are identical in state.
static void test_fst() {
    const std::size_t D = 4, n = 25, L = 1000;
    const double m = 0.02, mu = 2e-4;
    AlleleTable t;
    using Mut = Population<DenseHaplotypes, BernoulliInfiniteAlleles, MultiBreakpoint, NeutralFitness>;
    Mut pop(D * n, L, {mu}, {30.0}, {}, t);
    AdvancedSimulation<Mut> sim(pop, 7);
    const DemeAssignment demes(D * n, D);
    sim.set_migration(demes, MigrationMatrix::island_model(D, m)).set_gc_interval(50);
    sim.run(4000);
    double within = 0, between = 0;
    int samples = 0;
    for (; samples < 60; ++samples) {
        sim.run(50);
        for (std::size_t s = 0; s < L; ++s) {
            double hw = 0, same_all = 0;
            std::vector<std::vector<std::pair<AlleleID, int>>> c(D);
            for (std::size_t d = 0; d < D; ++d) {
                for (std::size_t i : demes.individuals_in(DemeID(d)))
                    for (std::size_t h : {2 * i, 2 * i + 1}) {
                        const AlleleID a = pop.storage().get(h, s);
                        bool found = false;
                        for (auto& [id, k] : c[d]) if (id == a) { ++k; found = true; }
                        if (!found) c[d].push_back({a, 1});
                    }
                double f = 0;
                for (auto& [id, k] : c[d]) f += double(k) * (k - 1);
                hw += 1 - f / (2.0 * n * (2 * n - 1));
            }
            for (std::size_t x = 0; x < D; ++x)
                for (std::size_t y = x + 1; y < D; ++y)
                    for (auto& [i, k] : c[x]) for (auto& [j, l] : c[y]) if (i == j) same_all += double(k) * l;
            within  += hw / D;
            between += 1 - same_all / (D * (D - 1) / 2.0 * 4 * n * n);
        }
    }
    // f0, f1: identity of two different copies within a deme / in two demes.
    // Two offspring in one deme have the same source with probability a, and
    // two in different demes with probability b.  Copies in one individual
    // always share a source, which is a fraction 1/(2n-1) of the pairs.
    double f0 = 0, f1 = 0;
    const double a = (1 - m) * (1 - m) + m * m / (D - 1.0);
    const double b = (1 - a) / (D - 1.0), one = 1 / (2.0 * n - 1), keep = (1 - mu) * (1 - mu);
    for (int k = 0; k < 200000; ++k) {
        const double local = 1 / (2.0 * n) + (1 - 1 / (2.0 * n)) * f0;
        const double same = one + (1 - one) * a;
        const double g0 = keep * (same * local + (1 - same) * f1);
        const double g1 = keep * (b * local + (1 - b) * f1);
        f0 = g0; f1 = g1;
    }
    const double expected = 1 - (1 - f0) / (1 - f1), got = 1 - within / between;
    check(std::abs(got - expected) < 0.06 * expected + 0.005,
          "Fst: " + std::to_string(got) + ", expected " + std::to_string(expected));
    const double hw = within / (samples * double(L));
    check(std::abs(hw - (1 - f0)) < 0.06 * (1 - f0),
          "diversity within demes: " + std::to_string(hw) + ", expected " + std::to_string(1 - f0));
}

int main() {
    test_matrices();
    test_sources<RandomMating>("random");
    test_sources<SexualMating>("sexual");
    test_sources<MonogamousMating>("monogamous");
    test_sources<ClonalMating>("clonal");
    test_sources<SelfingMating>("selfing", {0.5});
    test_sources<AssortativeMating>("assortative", {0, 1.0});
    test_isolation();
    test_soft_selection();
    test_changes();
    test_checkpoint();
    test_fst();
    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
