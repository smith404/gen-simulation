// =============================================================================
// test_regulatory.cpp — Checks on gene regulatory networks as the map from
// genotype to phenotype.  No framework needed; exits non-zero on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -o test_regulatory tests/test_regulatory.cpp
//   ./test_regulatory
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

// ── Development ─────────────────────────────────────────────────────────────
static void test_development() {
    RegulatoryNetwork one;
    one.genes = 1;
    const auto on = one.develop({1.0});
    check(on && std::abs((*on)[0] - (2.0 / (1.0 + std::exp(-5.0 * (*on)[0])) - 1.0)) < 1e-3 && (*on)[0] > 0.9,
          "a gene that switches itself on stays on");
    check(!one.develop({-2.0}), "a gene that switches itself off never settles");
    const auto off = one.develop({0.0});
    check(off && (*off)[0] == 0.0, "without regulation the level is 0");
    one.initial = {-1.0};
    const auto low = one.develop({1.0});
    check(low && (*low)[0] < -0.9, "where development ends depends on where it starts");

    // Gene 0 keeps itself on and switches 1 on and 2 off.
    RegulatoryNetwork three;
    three.genes = 3;
    const RegulatoryNetwork::Matrix w{1, 0, 0,   1, 0, 0,   -1, 0, 0};
    const auto levels = three.develop(w);
    check(levels && (*levels)[0] > 0.9 && (*levels)[1] > 0.9 && (*levels)[2] < -0.9, "one gene regulates two others");

    // Pleiotropy: one change alters all three traits.
    RegulatoryNetwork::Matrix changed = w;
    changed[0] = 0.0;                                   // gene 0 no longer keeps itself on
    const auto after = three.develop(changed);
    check(after && std::abs((*after)[0]) < 0.01 && std::abs((*after)[1]) < 0.01 && std::abs((*after)[2]) < 0.01,
          "one change of the matrix alters several traits");
    // Epistasis: what a change does depends on the rest of the matrix.
    RegulatoryNetwork::Matrix stronger = w, stronger_off = changed;
    stronger[3] = -1.0;                                 // gene 0 now switches gene 1 off
    stronger_off[3] = -1.0;
    const auto a = three.develop(stronger), b = three.develop(stronger_off);
    check(a && b && (*a)[1] < -0.9 && std::abs((*b)[1]) < 0.01, "the same change has an effect in one background and none in the other");

    check(throws<std::invalid_argument>([&] { (void)three.develop({1.0, 2.0}); }), "a matrix of the wrong size is refused");
    three.initial = {1.0};
    check(throws<std::invalid_argument>([&] { (void)three.develop(w); }), "initial levels of the wrong number are refused");

    // Fitness
    std::vector<Individual> inds(3);
    inds[0].traits = {1.0, -1.0};
    inds[1].traits = {-1.0, 1.0};
    inds[2].traits = {std::numeric_limits<double>::quiet_NaN(), 0.0};
    NetworkFitness fit;
    fit.optimum = {1.0, -1.0};
    fit.strength = 0.5;
    check(fit(inds, 0) == 1.0, "at the optimum the fitness is 1");
    check_near(fit(inds, 1), std::exp(-2.0), 1e-12, "all levels opposite");
    check(fit(inds, 2) == 0.0 && !settled(inds[2]) && settled(inds[0]) && !settled(Individual{}), "no fitness without a settled state");
    fit.unsettled = 0.3;
    check(fit(inds, 2) == 0.3, "unless it is given one");
    NetworkFitness any;
    check(any(inds, 0) == 1.0 && any(inds, 1) == 1.0 && any(inds, 2) == 0.0, "without an optimum only settling counts");
    fit.optimum = {1.0};
    check(throws<std::invalid_argument>([&] { (void)fit(inds, 0); }), "an optimum of the wrong size is refused");

    // Robustness
    std::mt19937_64 rng(3);
    check(robustness(one, {-2.0}, 50, rng) == 0.0, "a network that does not settle has no robustness");
    RegulatoryNetwork plain;
    plain.genes = 3;
    const double r = robustness(plain, w, 2000, rng);
    // Only the three entries that are not 0 are changed; a new number must have the sign and about the size of the old.
    check(r > 0.1 && r < 0.5, "robustness of a small network: " + std::to_string(r));
    std::mt19937_64 again(3), once(3);
    check(robustness(plain, w, 100, again) == robustness(plain, w, 100, once), "robustness is repeatable");
    check(robustness(plain, RegulatoryNetwork::Matrix(9, 0.0), 10, rng) == 1.0, "nothing to change");
}

// ── In the genome ───────────────────────────────────────────────────────────
template <typename Storage>
static void test_genome(const std::string& backend) {
    using Pop = Population<Storage, DFEMutation, MultiBreakpoint, NeutralFitness>;
    AlleleTable table;
    RegulatoryNetwork net;
    net.genes = 2;
    net.first_site = 3;
    Pop pop(4, 10, DFEMutation{0.0, NormalDFE{0.0, 1.0}, 0.5}, {1.0}, {}, table);
    const AlleleID one = table.new_allele({0, 1.0, 0.5, ""}), minus = table.new_allele({0, -3.0, 0.5, ""});
    // Individual 0: entry (0,0) is 1 on both copies.  Individual 1: on one copy.  Individual 2: (0,0) = −3 twice.
    put(pop.storage(), 0, 3, one); put(pop.storage(), 1, 3, one);
    put(pop.storage(), 2, 3, one);
    put(pop.storage(), 4, 3, minus); put(pop.storage(), 5, 3, minus);
    put(pop.storage(), 0, 6, minus);                                    // entry (1,1) of individual 0, one copy
    const auto w0 = net.matrix(pop.storage(), table, 0), w1 = net.matrix(pop.storage(), table, 1);
    check(w0 == RegulatoryNetwork::Matrix{1.0, 0.0, 0.0, -1.5} && w1 == RegulatoryNetwork::Matrix{0.5, 0.0, 0.0, 0.0},
          backend + ": the matrix is the mean of the two copies, from the first site on");
    std::mt19937_64 rng(1);
    pop.compute_traits(net, rng);
    const auto& inds = pop.individuals();
    check(settled(inds[1]) && inds[1].traits.size() == 2 && inds[1].traits[0] > 0.5 && inds[1].traits[1] == 0.0, backend + ": traits are the levels reached");
    check(!settled(inds[2]) && inds[2].traits.size() == 2 && settled(inds[3]), backend + ": NaN where development does not settle");
    net.first_site = 7;
    check(throws<std::out_of_range>([&] { (void)net.matrix(pop.storage(), table, 0); }), backend + ": a network beyond the genome is refused");

    // A founder network
    RegulatoryNetwork big;
    big.genes = 6;
    AlleleTable t2;
    Pop founders(20, 40, DFEMutation{0.0, NormalDFE{0.0, 1.0}, 0.5}, {1.0}, {}, t2);
    std::mt19937_64 r2(5);
    big.first_site = 4;
    const auto optimum = found_network(founders, big, 0.5, r2);
    founders.compute_traits(big, r2);
    bool same = true;
    for (const Individual& ind : founders.individuals()) same = same && ind.traits == optimum;
    std::size_t entries = 0, outside = 0;
    for (SiteIndex s = 0; s < 40; ++s) (s >= 4 ? entries : outside) += founders.storage().get(7, s) != kRefAllele;
    check(same && optimum.size() == 6, backend + ": everybody has the founder network and its phenotype");
    check(outside == 0 && entries > 8 && entries < 30 && t2.size() == entries + 1 && t2.state(1) == AlleleState::Permanent,
          backend + ": about half of the entries are set, by permanent alleles: " + std::to_string(entries));
    check(throws<std::invalid_argument>([&] { (void)found_network(founders, big, 0.0, r2); }) &&
          throws<std::out_of_range>([&] { RegulatoryNetwork far = big; far.first_site = 10; (void)found_network(founders, far, 0.5, r2); }),
          backend + ": invalid founders are refused");
}

// ── Evolution ───────────────────────────────────────────────────────────────
template <typename Storage>
static void test_evolution(const std::string& backend) {
    using Pop = Population<Storage, DFEMutation, MultiBreakpoint, NeutralFitness>;
    RegulatoryNetwork net;
    net.genes = 8;
    struct Outcome { NetworkSummary before, after; std::vector<double> traits; };
    // selection: 0 towards the founder's phenotype, 1 none (all are fit), 2 for settling only
    auto evolve = [&](int selection, double mu, std::size_t threads) {
        AlleleTable table;
        Pop pop(300, 64, DFEMutation{mu, NormalDFE{0.0, 1.0}, 0.5}, {1.0}, {}, table);
        std::mt19937_64 rng(2);
        NetworkFitness fit;
        const auto optimum = found_network(pop, net, 0.75, rng);
        if (selection == 0) fit.optimum = optimum;
        if (selection == 1) fit.unsettled = 1.0;
        AdvancedSimulation<Pop> sim(pop, 12);
        sim.set_trait_selection(net, fit);
        if (threads) sim.set_threads(threads);
        Outcome out;
        out.before = summarize_networks(pop, net, 40, rng);
        sim.run(300);
        out.after = summarize_networks(pop, net, 40, rng);
        pop.compute_traits(net, rng);
        for (const Individual& ind : pop.individuals()) out.traits.push_back(settled(ind) ? ind.traits[0] : 9.0);
        return out;
    };
    const double mu = 0.1 / 64;                         // one change of the matrix in every tenth gamete
    const Outcome selected = evolve(0, mu, 0), drift = evolve(1, mu, 0), still = evolve(0, 0.0, 0), viable = evolve(2, mu, 0);
    check(selected.before.settled == 1.0 && selected.before.robustness > 0.3 && selected.before.robustness < 0.8,
          backend + ": the founder: robustness " + std::to_string(selected.before.robustness));
    check(selected.after.robustness > selected.before.robustness + 0.15,
          backend + ": robustness rises under stabilising selection: " + std::to_string(selected.before.robustness) + " to " + std::to_string(selected.after.robustness));
    check(selected.after.settled > 0.9, backend + ": and nearly all settle: " + std::to_string(selected.after.settled));
    check(drift.after.settled < 0.8 && drift.after.robustness < selected.after.robustness - 0.1,
          backend + ": without selection neither: settled " + std::to_string(drift.after.settled) + ", robustness " + std::to_string(drift.after.robustness));
    check(still.after.settled == 1.0 && std::abs(still.after.robustness - still.before.robustness) < 0.05,
          backend + ": without mutation nothing changes");
    check(viable.after.settled > 0.9 && viable.after.robustness > viable.before.robustness + 0.05,
          backend + ": selection for settling alone is enough: " + std::to_string(viable.before.robustness) + " to " + std::to_string(viable.after.robustness));
    const Outcome again = evolve(0, mu, 0);
    check(again.traits == selected.traits, backend + ": repeatable");
    const Outcome threads = evolve(0, mu, 3), threads_again = evolve(0, mu, 3);
    check(threads.traits == threads_again.traits && threads.after.robustness > threads.before.robustness + 0.15, backend + ": on several threads");
}

int main() {
    test_development();
    test_genome<DenseHaplotypes>("Dense");
    test_genome<SparseVariants>("Sparse");
    test_evolution<DenseHaplotypes>("Dense");
    test_evolution<SparseVariants>("Sparse");

    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
