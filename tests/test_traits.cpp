// =============================================================================
// test_traits.cpp — Checks on quantitative traits: genetic values, variance
// components and heritability.  Exits non-zero on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -o test_traits tests/test_traits.cpp
//   ./test_traits
// =============================================================================
#include "genetics/gensim.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace gensim;

static int g_checks = 0, g_failures = 0;

static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_failures; std::printf("FAIL: %s\n", what.c_str()); }
}

static void near(double got, double want, double tol, const std::string& what) {
    check(std::abs(got - want) <= tol, what + ": got " + std::to_string(got) +
                                       ", expected " + std::to_string(want));
}

static double variance(const std::vector<double>& v) {
    double m = 0, s = 0;
    for (double x : v) m += x;
    m /= double(v.size());
    for (double x : v) s += (x - m) * (x - m);
    return s / double(v.size());
}

// One site, with the given numbers of ref/ref, ref/alt and alt/alt.
static DenseHaplotypes one_site(std::size_t rr, std::size_t ra, std::size_t aa, AlleleID alt) {
    DenseHaplotypes g(rr + ra + aa, 1);
    for (std::size_t i = rr; i < rr + ra + aa; ++i) {
        g.offspring_set(2 * i, 0, alt);
        if (i >= rr + ra) g.offspring_set(2 * i + 1, 0, alt);
    }
    g.swap_buffers();
    return g;
}

// ── V_A at one locus against Falconer's formula ─────────────────────────────
static void test_one_locus() {
    for (double p : {0.1, 0.5, 0.8})
        for (double h : {0.0, 0.5, 1.0, 1.5}) {
            const double q = 1 - p, s = 0.3, a = s / 2, d = h * s - a;
            AlleleTable t;
            const AlleleID alt = t.new_allele({0, s, h, ""});
            auto g = one_site(std::size_t(std::lround(1000 * q * q)),      // exact HWE
                              std::size_t(std::lround(2000 * p * q)),
                              std::size_t(std::lround(1000 * p * p)), alt);
            const double alpha = a + d * (q - p);
            const double va = 2 * p * q * alpha * alpha, vd = std::pow(2 * p * q * d, 2);
            const std::string name = "one locus, p=" + std::to_string(p) + " h=" + std::to_string(h);

            std::vector<Individual> inds(g.num_individuals());
            const DominanceTraitModel model;
            for (std::size_t i = 0; i < inds.size(); ++i)
                inds[i].traits = {model.genetic_value(g, i, t)};
            const auto ts = compute_trait_statistics(inds, 0, model, g, t);
            near(ts.additive_var, va, 1e-12, name + " V_A");
            near(ts.genetic_var, va + vd, 1e-12, name + " V_G");
            near(ts.heritability, va / (va + vd), 1e-9, name + " h2");
            near(ts.broad_heritability, 1, 1e-9, name + " H2");
        }
}

// Under inbreeding the average effect is the regression on allele number.
static void test_inbred() {
    AlleleTable t;
    const AlleleID alt = t.new_allele({0, 1.0, 0.9, ""});
    auto g = one_site(50, 10, 40, alt);
    const double n = 100, mx = 0.9, mg = (10 * 0.9 + 40) / n;
    const double cov = (10 * 1 * 0.9 + 40 * 2 * 1.0) / n - mx * mg;
    const double vx  = (10 * 1 + 40 * 4) / n - mx * mx;
    near(additive_genetic_variance(DominanceTraitModel{}, g, t), cov * cov / vx, 1e-12, "inbred V_A");

    auto het = one_site(0, 20, 0, alt);       // a singular system
    near(additive_genetic_variance(DominanceTraitModel{}, het, t), 0, 1e-12, "all heterozygous");
}

// ── Many linked sites with several alleles ──────────────────────────────────
template <typename Storage>
static Storage random_genotypes(std::size_t N, std::size_t L, AlleleID K, std::uint64_t seed) {
    Storage g(N, L);
    std::mt19937_64 rng(seed);
    for (std::size_t h = 0; h < 2 * N; ++h)
        for (std::size_t s = 0; s < L; ++s)
            if (const auto a = static_cast<AlleleID>(rng() % (s % 2 ? 2 : K)))
                g.offspring_set(h, s, a);
    g.swap_buffers();
    return g;
}

static AlleleTable random_alleles(AlleleID K) {
    AlleleTable t;
    std::mt19937_64 rng(4);
    std::uniform_real_distribution<double> u(-1, 1);
    for (AlleleID a = 1; a < K; ++a) {
        const double s = u(rng), h = 2 * u(rng);
        (void)t.new_allele({0, s, h, ""});
    }
    return t;
}

static void test_additive() {
    auto t = random_alleles(5);
    auto g = random_genotypes<DenseHaplotypes>(60, 12, 5, 1);
    std::vector<double> v;
    for (std::size_t i = 0; i < 60; ++i) v.push_back(AdditiveTraitModel{}.genetic_value(g, i, t));
    near(additive_genetic_variance(AdditiveTraitModel{}, g, t), variance(v), 1e-9,
         "without dominance, V_A = V_G");
}

static void test_backends() {
    auto t = random_alleles(5);
    auto d = random_genotypes<DenseHaplotypes>(30, 12, 5, 2);
    auto s = random_genotypes<SparseVariants>(30, 12, 5, 2);
    bool same = true;
    for (std::size_t i = 0; i < 30; ++i)
        same = same && std::abs(DominanceTraitModel{}.genetic_value(d, i, t) -
                                DominanceTraitModel{}.genetic_value(s, i, t)) < 1e-12;
    check(same, "dominance: Dense and Sparse agree");
    near(additive_genetic_variance(DominanceTraitModel{}, s, t),
         additive_genetic_variance(DominanceTraitModel{}, d, t), 1e-12, "V_A: Dense and Sparse agree");
}

// The covariance of a parent with its offspring by random mates is V_A / 2,
// whatever the dominance.  This uses none of the code for average effects.
//
// It holds under random mating, so the population contains every pair of the 64
// possible haplotypes once: exact Hardy-Weinberg and linkage equilibrium.
static void test_parent_offspring() {
    const std::size_t L = 3, H = 64, N = H * H, n = 2000000;
    const AlleleID site[3][4] = {{0, 1, 1, 2}, {0, 0, 3, 3}, {0, 0, 0, 4}};
    DenseHaplotypes g(N, L);
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t s = 0; s < L; ++s) {
            g.offspring_set(2 * i,     s, site[s][(i / H) >> (2 * s) & 3]);
            g.offspring_set(2 * i + 1, s, site[s][(i % H) >> (2 * s) & 3]);
        }
    g.swap_buffers();
    AlleleTable t;
    for (const auto& [e, h] : {std::pair{0.5, 1.4}, {-0.7, 0.1}, {0.6, 1.2}, {0.9, 0.0}})
        (void)t.new_allele({0, e, h, ""});

    const DominanceTraitModel model;
    std::vector<double> parent(N);
    double mean = 0;
    for (std::size_t i = 0; i < N; ++i) mean += parent[i] = model.genetic_value(g, i, t);
    mean /= double(N);
    std::mt19937_64 rng(7);
    double sum = 0, sq = 0;
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t a = rng() % N, b = rng() % N;
        double child = 0;
        for (std::size_t s = 0; s < L; ++s)
            child += model.site_value(g.get(2 * a + (rng() >> 63), s), g.get(2 * b + (rng() >> 63), s), t);
        const double x = (parent[a] - mean) * child;
        sum += x; sq += x * x;
    }
    const double cov = sum / double(n), se = std::sqrt((sq / double(n) - cov * cov) / double(n));
    const double va = additive_genetic_variance(model, g, t);
    near(cov, va / 2, 4 * se, "parent-offspring covariance");
    check(se < 0.01 * va, "the parent-offspring check is precise");
    check(variance(parent) > 1.2 * va, "the example has real dominance variance");
}

// ── Using the models with a population ──────────────────────────────────────
static void test_population() {
    AlleleTable t;
    std::mt19937_64 rng(2);
    using Pop = Population<DenseHaplotypes, DFEMutation, MultiBreakpoint, NeutralFitness>;
    Pop pop(4000, 20, {1e-3, NormalDFE{0, 1}, 0.9}, {1.0}, {}, t);
    Simulation<Pop> sim(pop, 1);
    sim.run(20);

    pop.compute_traits(AdditiveTraitModel{}, rng);
    bool exact = true;
    for (std::size_t i = 0; i < pop.size(); ++i)
        exact = exact && pop.individuals()[i].traits ==
                         std::vector{AdditiveTraitModel{}.genetic_value(pop.storage(), i, t)};
    check(exact, "compute_traits: without noise, phenotype = genetic value");

    const DominanceTraitModel noisy{0.5};
    pop.compute_traits(noisy, rng);
    const auto ts = compute_trait_statistics(pop.individuals(), 0, noisy, pop.storage(), t);
    near(ts.variance, ts.genetic_var + 0.5, 0.1, "compute_traits: V_P = V_G + V_E");

    MultiTraitAdditiveModel multi;
    multi.num_traits = 2;
    const AlleleID a = t.new_allele({}), b = t.new_allele({});
    multi.set_effects(a, {1, 10});
    multi.set_effects(b, {2});                     // none on the second trait
    AlleleID* h = pop.storage().hap_ptr(0);
    std::fill(h, h + 40, kRefAllele);              // both haplotypes of individual 0
    h[3] = a; h[20 + 3] = a; h[7] = b;
    pop.compute_traits(multi, rng);
    check(pop.individuals()[0].traits == std::vector<double>{4, 20}, "compute_traits: several traits");
}

static void test_trait_fitness() {
    std::vector<Individual> inds(4);
    inds[0].traits = {1, 2};
    inds[1].traits = {-200, 0};
    inds[3].traits = {1.01, 0};
    near(StabilizingTraitFitness{0, 3, 2}(inds, 0), std::exp(-1), 1e-12, "stabilizing");
    near(StabilizingTraitFitness{}(inds, 2), 1, 0, "stabilizing, no trait");
    near(DirectionalTraitFitness{0, 0.01}(inds, 0), 1.01, 1e-12, "directional");
    near(DirectionalTraitFitness{0, 0.01}(inds, 1), 0, 0, "directional, not below 0");
    near(CorrelationalTraitFitness{0, 1, 0, 0, 2, 0.5}(inds, 0), std::exp(-7 / 4.0), 1e-12, "correlational");
    const MovingOptimumSchedule move{1, 0.1, 2, 40};
    near(move.optimum_at(0), 1, 1e-12, "optimum at the start");
    near(move.optimum_at(10), 4, 1e-12, "optimum after a quarter period");

    // Bins of width 0.1: individuals 0 and 3 share one, 1 and 2 are alone.
    const auto f = FrequencyDependentFitness{0.4, 0, 0.1}.compute_adjustments(inds);
    near(f[0], 1.2, 1e-12, "frequency dependence, common");
    near(f[1], 1.3, 1e-12, "frequency dependence, rare");
    near(f[3], 1.2, 1e-12, "frequency dependence, same bin");
}

// ── Selection on traits in a simulation ─────────────────────────────────────
using TraitPop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, MultiBreakpoint, NeutralFitness>;

// The breeder's equation: with w = 1 + βz, one generation changes the mean by
// β V_A / w̄.  Dominance and environmental noise must not add to the response.
static void test_response() {
    const std::size_t N = 40000, L = 12;
    const double beta = 0.1;
    auto t = random_alleles(4);
    TraitPop pop(N, L, {0.0}, {20.0}, {}, t);
    std::mt19937_64 rng(12);
    for (std::size_t h = 0; h < 2 * N; ++h)
        for (std::size_t s = 0; s < L; ++s) pop.storage().hap_ptr(h)[s] = AlleleID(rng() % 4);
    const DominanceTraitModel genes, noisy{1.0};
    auto mean_g = [&] {
        double sum = 0;
        for (std::size_t i = 0; i < pop.size(); ++i) sum += genes.genetic_value(pop.storage(), i, t);
        return sum / double(pop.size());
    };
    const double before = mean_g(), va = additive_genetic_variance(genes, pop.storage(), t);
    AdvancedSimulation<TraitPop> sim(pop, 3);
    sim.set_trait_selection(noisy, DirectionalTraitFitness{0, beta});
    double expected = 0, lowest = 1;
    SimulationEvents<TraitPop> events;
    events.on_post_fitness = [&](Generation, const TraitPop& p) {
        expected = beta * va / p.mean_fitness();
        lowest = *std::min_element(p.fitness().begin(), p.fitness().end());
    };
    sim.set_events(events);
    sim.run(1);
    std::vector<double> g;
    for (std::size_t i = 0; i < N; ++i) g.push_back(genes.genetic_value(pop.storage(), i, t));
    const double vg = variance(g), se = std::sqrt(vg / double(N));
    near(mean_g() - before, expected, 4 * se, "breeder's equation");
    check(lowest > 0, "fitness is linear in the trait here");
    check(expected * (vg / va - 1) > 8 * se, "the test can tell V_A from V_G");
}

static void test_moving_optimum() {
    AlleleTable t;
    TraitPop pop(300, 40, {0.0}, {20.0}, {}, t);
    std::mt19937_64 rng(1);
    for (std::size_t s = 0; s < 40; ++s) {
        const AlleleID a = t.new_allele({0, s % 2 ? 0.5 : -0.5, 0.5, ""});
        for (std::size_t h = 0; h < 600; ++h) if (rng() & 1) pop.storage().hap_ptr(h)[s] = a;
    }
    AdvancedSimulation<TraitPop> sim(pop, 2);
    sim.set_trait_selection(AdditiveTraitModel{}, MovingOptimumFitness{{0.0, 0.1}, 4.0});
    auto trait = [&] {
        pop.compute_traits(AdditiveTraitModel{}, rng);
        return compute_trait_statistics(pop.individuals(), 0).mean;
    };
    near(trait(), 0, 0.6, "trait before selection");
    sim.run(60);
    near(trait(), 6, 1.5, "the trait follows a moving optimum");
}

static void test_driver_details() {
    AlleleTable t;
    const AlleleID a = t.new_allele({0, 1.0, 0.5, ""});
    TraitPop pop(4, 1, {0.0}, {}, {}, t);
    pop.storage().hap_ptr(0)[0] = a;                       // only individual 0 has trait 1
    AdvancedSimulation<TraitPop> sim(pop, 2);
    std::vector<Fitness> seen;
    SimulationEvents<TraitPop> events;
    events.on_post_fitness = [&](Generation, const TraitPop& p) { seen = p.fitness(); };
    sim.set_events(events).set_trait_selection(AdditiveTraitModel{}, FrequencyDependentFitness{1.0, 0, 0.1});
    sim.run(1);
    check(seen == std::vector<Fitness>{1.75, 1.25, 1.25, 1.25}, "frequency dependence in a simulation");

    auto rejected = [&](std::vector<Fitness> w) {
        try { pop.set_fitness(std::move(w)); } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    check(rejected({1, 1, 1}) && rejected({1, 1, 1, -1}) && rejected({1, 1, 1, NAN}) && !rejected({1, 0, 2, 1}),
          "set_fitness checks its values");
}

static void test_phenotypes_only() {
    std::mt19937_64 rng(6);
    std::normal_distribution<double> z(2, 2);
    std::vector<Individual> inds(100000);
    for (auto& i : inds) i.traits = {z(rng)};
    const auto ts = compute_trait_statistics(inds, 0, 1.0);
    near(ts.mean, 2, 0.05, "mean");
    near(ts.variance, 4, 0.1, "V_P");
    near(ts.genetic_var, 3, 0.1, "V_G = V_P - V_E");
    near(ts.broad_heritability, 0.75, 0.01, "H2");
    check(std::isnan(ts.additive_var) && std::isnan(ts.heritability),
          "V_A and h2 are unknown without genotypes");
}

int main() {
    test_one_locus();
    test_inbred();
    test_additive();
    test_backends();
    test_parent_offspring();
    test_population();
    test_trait_fitness();
    test_response();
    test_moving_optimum();
    test_driver_details();
    test_phenotypes_only();
    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
