// =============================================================================
// test_coevolution.cpp — Checks on hosts and parasites: two populations whose
// fitness depends on each other.  No framework needed; exits non-zero on
// failure.
//
//   g++ -O2 -std=c++20 -Iinclude -o test_coevolution tests/test_coevolution.cpp
//   ./test_coevolution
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

template <typename Pop>
static double frequency(const Pop& pop, SiteIndex site, AlleleID a) {
    std::size_t copies = 0;
    for (std::size_t h = 0; h < 2 * pop.size(); ++h) copies += pop.storage().get(h, site) == a;
    return double(copies) / double(2 * pop.size());
}

// Put allele `a` at `site` into a share of the haplotypes, chosen at random: the expectations
// assume that the two copies of an individual are independent.
template <typename Pop>
static void seed(Pop& pop, SiteIndex site, AlleleID a, double share) {
    const std::size_t H = 2 * pop.size();
    std::vector<std::size_t> order(H);
    for (std::size_t h = 0; h < H; ++h) order[h] = h;
    std::mt19937_64 rng(99);
    std::shuffle(order.begin(), order.end(), rng);
    const auto copies = std::size_t(std::llround(share * double(H)));
    for (std::size_t k = 0; k < copies; ++k) put(pop.storage(), order[k], site, a);
}

// ── Who infects whom ────────────────────────────────────────────────────────
static void test_interaction() {
    Interaction match;
    check(match.infects({1}, {1}) && !match.infects({1}, {0}) && match.infects({0, 2}, {0, 2}) && !match.infects({0, 2}, {0, 1}),
          "matching alleles: infection needs the same allele at every site");
    Interaction gfg;
    gfg.kind = Interaction::Kind::GeneForGene;
    check(gfg.infects({0}, {0}) && gfg.infects({0}, {3}) && !gfg.infects({2}, {0}) && gfg.infects({2}, {3}),
          "gene for gene: resistance stops all but the virulent");
    check(gfg.infects({2, 0}, {1, 0}) && !gfg.infects({2, 2}, {1, 0}) && gfg.infects({2, 2}, {1, 5}),
          "gene for gene: at every site");

    const CoevolutionState next = matching_allele_after({0.6, 0.3}, 0.5, 0.4);
    // Hosts: chance of infection 0.3, 0.5, 0.7 for the three genotypes
    const double wh[3] = {1 - 0.5 * 0.3, 1 - 0.5 * 0.5, 1 - 0.5 * 0.7};
    const double mh = 0.36 * wh[0] + 0.48 * wh[1] + 0.16 * wh[2];
    check_near(next.host, (0.36 * wh[0] + 0.24 * wh[1]) / mh, 1e-12, "expected frequency among the hosts");
    // Parasites: they infect a share 0.6, 0.5, 0.4 of the hosts
    const double wp[3] = {1 - 0.4 * 0.4, 1 - 0.4 * 0.5, 1 - 0.4 * 0.6};
    const double mp = 0.09 * wp[0] + 0.42 * wp[1] + 0.49 * wp[2];
    check_near(next.parasite, (0.09 * wp[0] + 0.21 * wp[1]) / mp, 1e-12, "expected frequency among the parasites");
    const CoevolutionState still = matching_allele_after({0.5, 0.5}, 0.5, 0.5);
    check_near(still.host, 0.5, 1e-12, "at one half each nothing moves");
}

struct NoMutation {
    template <typename Storage>
    void operator()(Storage&, AlleleTable&, Generation, std::mt19937_64&) const {}
};

// ── The driver ──────────────────────────────────────────────────────────────
template <typename Storage>
static void test_driver(const std::string& backend) {
    using Pop = Population<Storage, NoMutation, MultiBreakpoint, NeutralFitness>;
    using Sim = AdvancedSimulation<Pop>;

    // Fitness by hand: four hosts and four parasites.
    {
        AlleleTable th, tp;
        const AlleleID a = th.new_allele({}), b = tp.new_allele({});
        check(a == b, backend + ": both tables number their alleles alike");
        Pop hosts(4, 3, {}, {0.0}, {}, th), parasites(4, 2, {}, {0.0}, {}, tp);
        // Hosts at site 2: individual 0 has a twice, 1 once, 2 and 3 not.  Parasites at site 1: 0, 1, 2 have a twice.
        for (const std::size_t h : {0u, 1u, 2u}) put(hosts.storage(), h, 2, a);
        for (std::size_t h = 0; h < 6; ++h) put(parasites.storage(), h, 1, a);
        Sim hs(hosts, 1), ps(parasites, 2);
        int earlier = 0;
        hs.events().on_pre_selection_mut = [&earlier](Generation, Pop&) { ++earlier; };
        Interaction how;
        how.host_sites = {2};
        how.parasite_sites = {1};
        how.virulence = 0.4;
        how.benefit = 0.8;
        Coevolution co(hs, ps, how);
        check_near(co.infection_rate(), 0.375 * 0.75 + 0.625 * 0.25, 1e-12, backend + ": chance that a parasite infects a host");
        std::vector<Fitness> host_w, parasite_w;
        auto watch = [](Sim& sim, std::vector<Fitness>& seen) {
            auto before = sim.events().on_pre_selection_mut;
            sim.events().on_pre_selection_mut = [before, &seen](Generation g, Pop& p) { before(g, p); seen = p.fitness(); };
        };
        watch(hs, host_w);
        watch(ps, parasite_w);
        co.step();
        // Three quarters of the parasite haplotypes carry a.
        check(host_w.size() == 4 && std::abs(host_w[0] - (1 - 0.4 * 0.75)) < 1e-12 && std::abs(host_w[1] - (1 - 0.4 * 0.5)) < 1e-12 &&
              std::abs(host_w[2] - (1 - 0.4 * 0.25)) < 1e-12 && host_w[3] == host_w[2], backend + ": a host loses by the share of the parasites that infect it");
        // 3 of 8 host haplotypes carry a.
        check(parasite_w.size() == 4 && std::abs(parasite_w[0] - (1 - 0.8 * (1 - 0.375))) < 1e-12 && parasite_w[1] == parasite_w[0] &&
              std::abs(parasite_w[3] - (1 - 0.8 * (1 - 0.625))) < 1e-12, backend + ": a parasite loses by the share of the hosts it cannot infect");
        check(earlier == 1 && hs.generation() == 1 && ps.generation() == 1, backend + ": one generation each, and a hook set before is kept");

        hs.run(1);
        check(host_w == std::vector<Fitness>(4, 1.0) && earlier == 2, backend + ": run on its own, a simulation is not coupled");
        co.parasite_generations = 3;
        co.step();
        check(hs.generation() == 3 && ps.generation() == 4, backend + ": several generations of the parasites for one of the hosts");

        Interaction bad = how;
        bad.parasite_sites = {0, 1};
        check(throws<std::invalid_argument>([&] { Coevolution c(hs, ps, bad); }), backend + ": sites must pair up");
        bad.parasite_sites = {2};
        check(throws<std::out_of_range>([&] { Coevolution c(hs, ps, bad); }), backend + ": sites must be in the genome");
        bad = how;
        bad.virulence = 1.5;
        check(throws<std::invalid_argument>([&] { Coevolution c(hs, ps, bad); }), backend + ": virulence must be a share");
        bad = how;
        bad.host_sites.clear(); bad.parasite_sites.clear();
        check(throws<std::invalid_argument>([&] { Coevolution c(hs, ps, bad); }), backend + ": an interaction needs a site");
    }

    // One generation in two large populations against the expectation
    for (const CoevolutionState start : {CoevolutionState{0.6, 0.3}, CoevolutionState{0.2, 0.8}, CoevolutionState{0.5, 0.5}}) {
        const std::size_t N = 20000;
        AlleleTable th, tp;
        const AlleleID a = th.new_allele({});
        (void)tp.new_allele({});
        Pop hosts(N, 2, {}, {0.0}, {}, th), parasites(N, 2, {}, {0.0}, {}, tp);
        seed(hosts, 0, a, start.host);
        seed(parasites, 1, a, start.parasite);
        Sim hs(hosts, 3), ps(parasites, 4);
        Interaction how;
        how.host_sites = {0};
        how.parasite_sites = {1};
        how.virulence = 0.6;
        how.benefit = 0.4;
        Coevolution co(hs, ps, how);
        CoevolutionState want = start;
        for (int g = 0; g < 3; ++g) { co.step(); want = matching_allele_after(want, 0.6, 0.4); }
        const std::string from = " from " + std::to_string(start.host) + " and " + std::to_string(start.parasite);
        check_near(frequency(hosts, 0, a), want.host, 0.012, backend + ": hosts after three generations," + from);
        check_near(frequency(parasites, 1, a), want.parasite, 0.012, backend + ": parasites after three generations," + from);
    }
}

// ── Cycles ──────────────────────────────────────────────────────────────────
template <typename Storage>
static void test_cycles(const std::string& backend) {
    using Pop = Population<Storage, BernoulliFiniteAlleles, MultiBreakpoint, NeutralFitness>;
    using Sim = AdvancedSimulation<Pop>;
    struct Course { std::vector<double> host, parasite; };
    auto course = [&](double strength, std::size_t threads, double host_start) {
        const std::size_t N = 2000;
        AlleleTable th, tp;
        th.ensure_permanent(2);
        tp.ensure_permanent(2);
        Pop hosts(N, 1, BernoulliFiniteAlleles{1e-3, 2}, {0.0}, {}, th), parasites(N, 1, BernoulliFiniteAlleles{1e-3, 2}, {0.0}, {}, tp);
        seed(hosts, 0, 1, host_start);
        seed(parasites, 0, 1, 0.3);
        Sim hs(hosts, 1), ps(parasites, 2);
        if (threads) { hs.set_threads(threads); ps.set_threads(threads); }
        Interaction how;
        how.host_sites = {0};
        how.parasite_sites = {0};
        how.virulence = how.benefit = strength;
        Coevolution co(hs, ps, how);
        Course c;
        co.run(400, [&](Generation, const Pop& h, const Pop& p) {
            c.host.push_back(frequency(h, 0, 1));
            c.parasite.push_back(frequency(p, 0, 1));
        });
        return c;
    };
    auto crossings = [](const std::vector<double>& f) {
        int n = 0;
        for (std::size_t g = 1; g < f.size(); ++g) n += (f[g] - 0.5) * (f[g - 1] - 0.5) < 0;
        return n;
    };
    const Course coupled = course(0.5, 0, 0.6);
    CoevolutionState want{0.6, 0.3};
    double worst = 0;
    for (std::size_t g = 0; g < 30; ++g) {
        want = matching_allele_after(want, 0.5, 0.5);
        worst = std::max({worst, std::abs(coupled.host[g] - want.host), std::abs(coupled.parasite[g] - want.parasite)});
    }
    check(worst < 0.08, backend + ": the first thirty generations follow the expectation: off by at most " + std::to_string(worst));
    check(crossings(coupled.host) >= 8 && crossings(coupled.parasite) >= 8,
          backend + ": the frequencies in both go round in cycles: " + std::to_string(crossings(coupled.host)) + " and " +
          std::to_string(crossings(coupled.parasite)) + " crossings of one half");
    // The parasites follow the hosts: their first peak comes later.
    const auto host_peak = std::size_t(std::max_element(coupled.host.begin(), coupled.host.begin() + 30) - coupled.host.begin());
    const auto parasite_peak = std::size_t(std::max_element(coupled.parasite.begin(), coupled.parasite.begin() + 40) - coupled.parasite.begin());
    check(parasite_peak > host_peak + 3 && coupled.parasite[parasite_peak] > 0.7,
          backend + ": the parasites follow the hosts: peaks in generations " + std::to_string(host_peak) + " and " + std::to_string(parasite_peak));

    const Course apart = course(0.0, 0, 0.8);
    check(crossings(apart.host) == 0 && apart.host.back() > 0.55, backend + ": without an effect on each other there are no cycles");

    check(course(0.5, 0, 0.6).host == coupled.host, backend + ": repeatable");
    const Course threads = course(0.5, 3, 0.6);
    check(threads.host == course(0.5, 3, 0.6).host && crossings(threads.host) >= 8, backend + ": on several threads");

    // A rare host is at an advantage: it spreads while the parasites match the common one.
    {
        using Plain = Population<Storage, NoMutation, MultiBreakpoint, NeutralFitness>;
        const std::size_t N = 2000;
        int spread = 0;
        for (std::uint64_t s = 0; s < 6; ++s) {
            AlleleTable th, tp;
            const AlleleID rare = th.new_allele({});
            (void)tp.new_allele({});
            Plain hosts(N, 1, {}, {0.0}, {}, th), parasites(N, 1, {}, {0.0}, {}, tp);
            seed(hosts, 0, rare, 0.02);
            AdvancedSimulation<Plain> hs(hosts, 10 + s), ps(parasites, 20 + s);
            Interaction how;
            how.host_sites = {0};
            how.parasite_sites = {0};
            Coevolution co(hs, ps, how);
            co.run(30);
            spread += frequency(hosts, 0, rare) > 0.9;
        }
        check(spread == 6, backend + ": a rare host that no parasite matches takes over: in " + std::to_string(spread) + " of 6");
    }
}

// ── Gene for gene ───────────────────────────────────────────────────────────
template <typename Storage>
static void test_gene_for_gene(const std::string& backend) {
    using Pop = Population<Storage, BernoulliFiniteAlleles, MultiBreakpoint, MultiplicativeFitness>;
    const std::size_t N = 5000;
    auto course = [&](double cost) {
        AlleleTable th, tp;
        const AlleleID R = th.new_allele({0, -cost, 0.5, "resistant"}), V = tp.new_allele({0, -cost, 0.5, "virulent"});
        Pop hosts(N, 1, BernoulliFiniteAlleles{1e-3, 2}, {0.0}, {}, th), parasites(N, 1, BernoulliFiniteAlleles{1e-3, 2}, {0.0}, {}, tp);
        seed(hosts, 0, R, 0.05);
        seed(parasites, 0, V, 0.05);
        AdvancedSimulation<Pop> hs(hosts, 1), ps(parasites, 2);
        Interaction how;
        how.kind = Interaction::Kind::GeneForGene;
        how.host_sites = {0};
        how.parasite_sites = {0};
        Coevolution co(hs, ps, how);
        std::vector<std::array<double, 2>> f;
        co.run(400, [&](Generation, const Pop& h, const Pop& p) { f.push_back({frequency(h, 0, R), frequency(p, 0, V)}); });
        return f;
    };
    const auto f = course(0.1);
    std::size_t r_high = f.size(), v_high = f.size();
    for (std::size_t g = f.size(); g-- > 0;) {
        if (f[g][0] > 0.8) r_high = g;
        if (f[g][1] > 0.8) v_high = g;
    }
    check(r_high < 40 && v_high < 80 && v_high > r_high,
          backend + ": resistance spreads, and virulence after it: generations " + std::to_string(r_high) + " and " + std::to_string(v_high));
    double r_late = 0, v_late = 0;
    for (std::size_t g = 300; g < 400; ++g) { r_late += f[g][0] / 100; v_late += f[g][1] / 100; }
    check(r_late < 0.45 && r_late > 0.05 && v_late > 0.75,
          backend + ": resistance that no longer protects is given up for its cost, but not wholly: " + std::to_string(r_late) +
          ", with virulence at " + std::to_string(v_late));
    const auto free = course(0.0);
    check(free.back()[0] > r_late + 0.3 && free.back()[1] > 0.95, backend + ": without costs resistance is kept: " + std::to_string(free.back()[0]) + " and " + std::to_string(free.back()[1]));
}

int main() {
    test_interaction();
    test_driver<DenseHaplotypes>("Dense");
    test_driver<SparseVariants>("Sparse");
    test_cycles<DenseHaplotypes>("Dense");
    test_cycles<SparseVariants>("Sparse");
    test_gene_for_gene<DenseHaplotypes>("Dense");
    test_gene_for_gene<SparseVariants>("Sparse");

    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
