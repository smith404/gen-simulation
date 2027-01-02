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
#include <array>
#include <cmath>
#include <cstdio>
#include <set>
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

// ── Biased transmission ─────────────────────────────────────────────────────
// A driver allele at `site` that heterozygotes pass on with chance k.
struct Drive {
    AlleleID  driver = 0;
    SiteIndex site   = 0;
    double    k      = 0.5;
    std::size_t chromosome = 0;

    template <typename Storage>
    [[nodiscard]] Transmission transmission(const Storage& g, std::size_t parent, std::size_t c) const {
        if (c != chromosome) return {};
        const bool first = g.get(2 * parent, site) == driver, second = g.get(2 * parent + 1, site) == driver;
        return {first == second ? 0.5 : first ? k : 1 - k, site};
    }
};
struct DrivenCrossovers : MultiBreakpoint, Drive {};
struct FairCrossovers : MultiBreakpoint {
    template <typename Storage>
    [[nodiscard]] Transmission transmission(const Storage&, std::size_t, std::size_t) const { return {}; }
};
struct NoBreakpoints {                          // copies the first haplotype
    Transmission bias;
    template <typename Storage>
    void operator()(const Storage&, Storage& offspring, std::size_t h0, std::size_t, std::size_t ohap,
                    std::mt19937_64&) const { offspring.copy_segment(h0, ohap, 0, offspring.num_sites()); }
    template <typename Storage>
    [[nodiscard]] Transmission transmission(const Storage&, std::size_t, std::size_t) const { return bias; }
};

template <typename Storage>
static void test_drive(const std::string& backend) {
    const std::size_t L = 40, site = 17;
    const int trials = 20000;
    AlleleTable table;
    const AlleleID a = table.new_allele({}), b = table.new_allele({});

    // The share of gametes with allele b, per site, from a parent with a on its
    // first haplotype and b on its second.
    auto share = [&](auto rec, bool with_segments, bool& consistent) {
        Population<Storage, NoMutation, decltype(rec), NeutralFitness> pop(1, L, {}, rec, {}, table);
        for (std::size_t s = 0; s < L; ++s) {
            put(pop.storage(), 0, s, a);
            put(pop.storage(), 1, s, b);
        }
        std::mt19937_64 rng(7);
        std::vector<double> with_b(L, 0);
        std::vector<InheritedSegment> segments;
        consistent = true;
        for (int t = 0; t < trials; ++t) {
            pop.prepare_offspring_buffer();
            segments.clear();
            pop.recombine(0, 0, rng, with_segments ? &segments : nullptr);
            for (std::size_t s = 0; s < L; ++s) with_b[s] += pop.storage().offspring_get(0, s) == b;
            for (const InheritedSegment& seg : segments)
                for (SiteIndex s = seg.begin; s < seg.end; ++s)
                    consistent = consistent && (pop.storage().offspring_get(0, s) == b) == (seg.parent_hap == 1);
        }
        for (double& x : with_b) x /= trials;
        return with_b;
    };

    bool ok = true;
    for (const bool with_segments : {false, true}) {
        const std::string name = backend + (with_segments ? ", with segments" : "");
        const auto second = share(DrivenCrossovers{{2.0}, {b, site, 0.9, 0}}, with_segments, ok);
        check_near(second[site], 0.9, 0.01, name + ": a driver on the second haplotype is passed on");
        check(ok, name + ": segments match the gamete");
        const auto first = share(DrivenCrossovers{{2.0}, {a, site, 0.9, 0}}, with_segments, ok);
        check_near(first[site], 0.1, 0.01, name + ": a driver on the first haplotype is passed on");
        // Other sites follow unless an odd number of crossovers separates them
        // from the driver: two per gamete, in 39 gaps.
        for (const std::size_t s : {std::size_t{0}, site + 1, L - 1}) {
            const double gaps = s < site ? double(site - s) : double(s - site);
            check_near(second[s], 0.5 + 0.4 * std::exp(-2 * 2.0 * gaps / 39), 0.015,
                       name + ": linked site " + std::to_string(s) + " follows the driver");
        }
        const auto start = share(DrivenCrossovers{{2.0}, {b, 0, 1.0, 0}}, with_segments, ok);
        check(start[0] == 1.0 && start[L - 1] < 0.9, name + ": certain transmission at the first site");
    }

    // Fair transmission is what a policy without the member gets, draw for draw.
    const auto plain = share(MultiBreakpoint{2.0}, false, ok), fair = share(FairCrossovers{{2.0}}, false, ok);
    check(plain == fair, backend + ": a chance of 1/2 changes nothing");
    check_near(plain[site], 0.5, 0.02, backend + ": no drive without the member");

    auto throws = [&](Transmission bias, bool logic) {
        Population<Storage, NoMutation, NoBreakpoints, NeutralFitness> pop(1, L, {}, {bias}, {}, table);
        std::mt19937_64 rng(1);
        pop.prepare_offspring_buffer();
        try { pop.recombine(0, 0, rng); }
        catch (const std::logic_error& e) { return logic == (dynamic_cast<const std::invalid_argument*>(&e) == nullptr); }
        return false;
    };
    check(throws({0.9, 5}, true), backend + ": a site needs breakpoints()");
    check(throws({1.5, 0}, false) && throws({-0.1, 0}, false) && throws({0.9, L}, false),
          backend + ": invalid transmission is refused");
    check(!throws({0.9, 0}, true) && !throws({0.5, L + 5}, false), backend + ": bias at site 0 works without breakpoints()");

    // Several chromosomes: the driver is on the second.
    GenomeSpec genome = GenomeSpec::uniform_autosomes(2, 20);
    for (auto& c : genome.chromosomes) c.recomb_map = RecombinationMap::uniform(20, 0.05);
    const auto chromosomes = share(BasicChromosomeRecombination<Drive>{genome, {b, 25, 0.8, 1}}, true, ok);
    check_near(chromosomes[25], 0.8, 0.01, backend + ": driver on the second chromosome");
    check_near(chromosomes[5], 0.5, 0.015, backend + ": the other chromosome is passed on fairly");
    check(ok, backend + ": segments match the gamete, chromosomes");

    // In a population the driver spreads without any advantage.
    using Pop = Population<Storage, NoMutation, DrivenCrossovers, NeutralFitness>;
    for (const double k : {0.5, 0.9}) {
        const std::size_t N = 500;
        Pop pop(N, L, {}, DrivenCrossovers{{1.0}, {b, site, k, 0}}, {}, table);
        for (std::size_t h = 0; h < N / 5; ++h) put(pop.storage(), h, site, b);      // frequency 0.1
        AdvancedSimulation<Pop> sim(pop, 3);
        sim.run(25);
        double n = 0;
        for (std::size_t h = 0; h < 2 * N; ++h) n += pop.storage().get(h, site) == b;
        if (k == 0.5) check(n / double(2 * N) < 0.3, backend + ": no spread with fair transmission");
        else          check(n / double(2 * N) > 0.95, backend + ": the driver spreads");
    }
}

// ── Meiotic drive ───────────────────────────────────────────────────────────
template <typename Storage>
static void test_meiotic_drive(const std::string& backend) {
    const std::size_t L = 30, site = 12;

    // Shares of gametes
    {
        AlleleTable table;
        const AlleleID strong = table.new_allele({}), weak = table.new_allele({}), plain = table.new_allele({});
        MeioticDrive drive;
        drive.add(site, strong, 0.9).add(site, weak, 0.7).add(3, weak, 0.6);
        auto share = [&](AlleleID first, AlleleID second, AlleleID at3 = 0) {      // of gametes with `second` at the site
            using Rec = Driven<MultiBreakpoint>;
            Population<Storage, NoMutation, Rec, NeutralFitness> pop(1, L, {}, Rec{{1.0}, drive}, {}, table);
            put(pop.storage(), 0, site, first);
            put(pop.storage(), 1, site, second);
            put(pop.storage(), 1, 3, at3);
            std::mt19937_64 rng(5);
            double n = 0;
            for (int t = 0; t < 20000; ++t) {
                pop.prepare_offspring_buffer();
                pop.recombine(0, 0, rng);
                n += pop.storage().offspring_get(0, site) == second;
            }
            return n / 20000;
        };
        check_near(share(plain, strong), 0.9, 0.01, backend + ": a driver gets its share");
        check_near(share(strong, plain), 0.1, 0.01, backend + ": on either haplotype");
        check_near(share(kRefAllele, weak), 0.7, 0.01, backend + ": against the reference allele");
        {
            Population<Storage, NoMutation, NoBreakpoints, NeutralFitness> two(1, L, {}, {}, {}, table);
            put(two.storage(), 0, site, strong);
            put(two.storage(), 1, site, strong);
            check(drive.transmission(two.storage(), 0, 0).first == 0.5, backend + ": no drive with two copies");
        }
        check_near(share(plain, kRefAllele), 0.5, 0.015, backend + ": no drive without a driver");
        // Odds 9 against 7/3
        check_near(share(weak, strong), 9.0 / (9.0 + 7.0 / 3.0), 0.01, backend + ": two drivers compete by their odds");
        // The weaker driver at site 3 is on the same haplotype: the stronger one decides.
        check_near(share(plain, strong, weak), 0.9, 0.01, backend + ": the strongest driver acts");
        bool refused = false;
        try { drive.add(0, plain, 1.5); } catch (const std::invalid_argument&) { refused = true; }
        check(refused && drive.share_of(site, plain) == 0.5 && drive.share_of(3, weak) == 0.6, backend + ": shares are checked");
    }

    // In a population, against what is expected without chance.
    //   share, s, h, what should happen
    struct Case { double share, s, h; const char* what; };
    for (const Case& c : {Case{0.8, 0.0, 0.5, "without a cost the driver takes over"},
                          Case{0.8, -0.8, 0.0, "a cost with two copies holds it at a balance"},
                          Case{0.6, -0.6, 1.0, "a cost with one copy that outweighs the drive removes it"}}) {
        const std::size_t N = 4000;
        AlleleTable table;
        const AlleleID driver = table.new_allele({0, c.s, c.h, "driver"});
        using Rec = Driven<MultiBreakpoint>;
        using Pop = Population<Storage, NoMutation, Rec, MultiplicativeFitness>;
        Pop pop(N, L, {}, Rec{{1.0}, MeioticDrive{}.add(site, driver, c.share)}, {}, table);
        for (std::size_t h = 0; h < 2 * N; h += 5) put(pop.storage(), h, site, driver);       // frequency 0.2
        AdvancedSimulation<Pop> sim(pop, 11);
        double expected = 0.2, worst = 0;
        for (int g = 0; g < 60; ++g) {
            sim.run(1);
            expected = driver_frequency_after(expected, c.share, c.s, c.h);
            double n = 0;
            for (std::size_t h = 0; h < 2 * N; ++h) n += pop.storage().get(h, site) == driver;
            worst = std::max(worst, std::abs(n / double(2 * N) - expected));
        }
        check(worst < 0.04, backend + ": " + c.what + ", as expected to within " + std::to_string(worst));
        const double end = driver_equilibrium(c.share, c.s, c.h, 0.2);
        check_near(expected, end, 0.02, backend + ": " + c.what + ", settled");
    }
    check(driver_equilibrium(0.8, 0.0, 0.5) > 0.999 && driver_equilibrium(0.6, -0.6, 1.0) < 1e-6, "driver_equilibrium: the ends");
    // With a recessive cost the balance is at (2 share - 1) / -s.
    check_near(driver_equilibrium(0.8, -0.8, 0.0), 0.75, 1e-6, "driver_equilibrium: a balance in between");
    check(driver_equilibrium(0.8, -0.5, 0.0) > 0.999, "driver_equilibrium: a cost too small to stop it");
    check_near(driver_frequency_after(0.3, 0.5, 0.0, 0.5), 0.3, 1e-12, "driver_frequency_after: nothing changes without drive and cost");

    // Several chromosomes
    {
        AlleleTable table;
        const AlleleID driver = table.new_allele({});
        GenomeSpec genome = GenomeSpec::uniform_autosomes(2, 15);
        for (auto& c : genome.chromosomes) c.recomb_map = RecombinationMap::uniform(15, 0.05);
        using Rec = BasicChromosomeRecombination<MeioticDrive>;
        Population<Storage, NoMutation, Rec, NeutralFitness> pop(1, L, {}, Rec{genome, MeioticDrive{}.add(20, driver, 0.85, 1)}, {}, table);
        put(pop.storage(), 1, 20, driver);
        put(pop.storage(), 1, 5, driver);              // not a driver there
        std::mt19937_64 rng(5);
        double at20 = 0, at5 = 0;
        for (int t = 0; t < 20000; ++t) {
            pop.prepare_offspring_buffer();
            pop.recombine(0, 0, rng);
            at20 += pop.storage().offspring_get(0, 20) == driver;
            at5  += pop.storage().offspring_get(0, 5) == driver;
        }
        check_near(at20 / 20000, 0.85, 0.01, backend + ": a driver on the second chromosome");
        check_near(at5 / 20000, 0.5, 0.015, backend + ": the first chromosome is passed on fairly");
    }
}

// ── Gene drive ──────────────────────────────────────────────────────────────
template <typename Storage>
static void test_gene_drive(const std::string& backend) {
    const std::size_t L = 30, site = 12;
    using Rec = Driven<MultiBreakpoint, GeneDrive>;

    // Gametes of one parent: shares with the drive, the resistant allele and a neighbour of the second haplotype.
    {
        AlleleTable table;
        const AlleleID drive = table.new_allele({}), resistant = table.new_allele({}), wild = table.new_allele({}),
                       mark = table.new_allele({});
        struct Shares { double drive, resistant, neighbour; };
        auto gametes = [&](AlleleID first, AlleleID second, double cleavage, double resistance) {
            Population<Storage, NoMutation, Rec, NeutralFitness> pop(1, L, {}, Rec{{0.0}, GeneDrive{}.add(site, drive, resistant, cleavage, resistance)}, {}, table);
            put(pop.storage(), 0, site, first);
            put(pop.storage(), 1, site, second);
            put(pop.storage(), 1, site + 1, mark);
            std::mt19937_64 rng(5);
            Shares n{0, 0, 0};
            const int trials = 40000;
            for (int t = 0; t < trials; ++t) {
                pop.prepare_offspring_buffer();
                pop.recombine(0, 0, rng);
                const AlleleID got = pop.storage().offspring_get(0, site);
                n.drive += got == drive;
                n.resistant += got == resistant;
                n.neighbour += pop.storage().offspring_get(0, site + 1) == mark;
            }
            return Shares{n.drive / trials, n.resistant / trials, n.neighbour / trials};
        };
        const Shares homing = gametes(drive, wild, 0.8, 0.25);
        check_near(homing.drive, 0.5 + 0.5 * 0.8 * 0.75, 0.01, backend + ": the drive converts the wild type");
        check_near(homing.resistant, 0.5 * 0.8 * 0.25, 0.01, backend + ": some cuts end as resistance");
        check_near(homing.neighbour, 0.5, 0.01, backend + ": neighbours are not converted");
        const Shares other = gametes(kRefAllele, drive, 1.0, 0.0);
        check(other.drive == 1.0 && other.resistant == 0.0, backend + ": full conversion of the reference allele, drive on the second haplotype");
        const Shares immune = gametes(drive, resistant, 1.0, 0.5);
        check_near(immune.drive, 0.5, 0.01, backend + ": the resistant allele is not cut");
        check_near(immune.resistant, 0.5, 0.01, backend + ": and is passed on as it is");
        check(gametes(drive, drive, 1.0, 0.5).drive == 1.0 && gametes(wild, resistant, 1.0, 0.5).drive == 0.0,
              backend + ": nothing happens without one copy of the drive");
        check_near(gametes(drive, wild, 0.0, 0.5).drive, 0.5, 0.01, backend + ": no cleavage, no drive");
        int refused = 0;
        for (const auto& bad : {std::array<double, 2>{1.5, 0.0}, std::array<double, 2>{0.5, -0.1}})
            try { GeneDrive{}.add(0, drive, resistant, bad[0], bad[1]); } catch (const std::invalid_argument&) { ++refused; }
        try { GeneDrive{}.add(0, drive, drive); } catch (const std::invalid_argument&) { ++refused; }
        try { GeneDrive{}.add(0, kRefAllele, drive); } catch (const std::invalid_argument&) { ++refused; }
        check(refused == 4, backend + ": invalid drives are refused");
    }

    // In a population, against what is expected without chance.
    struct Case { double cleavage, resistance; DriveCost drive, resistant; const char* what; };
    for (const Case& c : {Case{0.95, 0.0, {}, {}, "a drive without resistance takes over"},
                          Case{0.9, 0.2, {-0.4, 0.5}, {}, "resistance stops a costly drive"},
                          Case{0.9, 0.05, {-0.9, 0.0}, {-0.9, 0.0}, "a suppression drive with costly resistance"}}) {
        const std::size_t N = 5000;
        AlleleTable table;
        const AlleleID drive = table.new_allele({0, c.drive.s, c.drive.h, "drive"});
        const AlleleID resistant = table.new_allele({0, c.resistant.s, c.resistant.h, "resistant"});
        using Pop = Population<Storage, NoMutation, Rec, MultiplicativeFitness>;
        Pop pop(N, L, {}, Rec{{1.0}, GeneDrive{}.add(site, drive, resistant, c.cleavage, c.resistance)}, {}, table);
        for (std::size_t h = 0; h < 2 * N; h += 20) put(pop.storage(), h, site, drive);       // frequency 0.05
        AdvancedSimulation<Pop> sim(pop, 11);
        DriveFrequencies expected{0.05, 0.0};
        double worst = 0, peak = 0, last = 0, last_resistant = 0;
        for (int g = 0; g < 60; ++g) {
            sim.run(1);
            expected = gene_drive_after(expected, c.cleavage, c.resistance, c.drive, c.resistant);
            double d = 0, r = 0;
            for (std::size_t h = 0; h < 2 * N; ++h) {
                d += pop.storage().get(h, site) == drive;
                r += pop.storage().get(h, site) == resistant;
            }
            last = d / double(2 * N);
            last_resistant = r / double(2 * N);
            peak = std::max(peak, last);
            worst = std::max({worst, std::abs(last - expected.drive), std::abs(last_resistant - expected.resistant)});
        }
        check(worst < 0.05, backend + ": " + c.what + ", as expected to within " + std::to_string(worst));
        if (c.resistance == 0) check(last > 0.999, backend + ": " + c.what + ": fixed");
        else if (c.resistant.s == 0)
            check(peak > 0.5 && last < peak - 0.2 && last_resistant > 0.5,
                  backend + ": " + c.what + ": the drive rises to " + std::to_string(peak) + " and falls back to " + std::to_string(last));
        else check(peak > 0.5 && last_resistant > 0.02 && last_resistant < 0.5, backend + ": " + c.what + ": the drive stays");
    }
    const DriveFrequencies same = gene_drive_after({0.2, 0.3}, 0.0, 0.5);
    check_near(same.drive, 0.2, 1e-12, "gene_drive_after: nothing changes without cleavage and cost");
    check_near(same.resistant, 0.3, 1e-12, "gene_drive_after: nor for the resistant allele");
    // Without resistance it is meiotic drive with share (1 + cleavage) / 2.
    check_near(gene_drive_after({0.3, 0.0}, 0.6, 0.0, {-0.2, 0.3}).drive, driver_frequency_after(0.3, 0.8, -0.2, 0.3), 1e-12,
               "gene_drive_after: agrees with driver_frequency_after");

    // Several chromosomes, and together with meiotic drive
    {
        AlleleTable table;
        const AlleleID drive = table.new_allele({}), resistant = table.new_allele({}), driver = table.new_allele({});
        struct Both : MeioticDrive, GeneDrive {};
        GenomeSpec genome = GenomeSpec::uniform_autosomes(2, 15);
        for (auto& c : genome.chromosomes) c.recomb_map = RecombinationMap::uniform(15, 0.05);
        using Chromosomes = BasicChromosomeRecombination<Both>;
        Both both;
        both.MeioticDrive::add(3, driver, 0.8);
        both.GeneDrive::add(20, drive, resistant, 1.0, 0.0);
        Population<Storage, NoMutation, Chromosomes, NeutralFitness> pop(1, L, {}, Chromosomes{genome, both}, {}, table);
        put(pop.storage(), 1, 20, drive);
        put(pop.storage(), 0, 3, driver);
        std::mt19937_64 rng(5);
        double at20 = 0, at3 = 0;
        for (int t = 0; t < 20000; ++t) {
            pop.prepare_offspring_buffer();
            pop.recombine(0, 1, rng);
            at20 += pop.storage().offspring_get(1, 20) == drive;
            at3  += pop.storage().offspring_get(1, 3) == driver;
        }
        check(at20 == 20000, backend + ": a gene drive on the second chromosome");
        check_near(at3 / 20000, 0.8, 0.01, backend + ": with meiotic drive on the first");
    }
}

// ── Inversions ──────────────────────────────────────────────────────────────
template <typename Storage>
static void test_inversions(const std::string& backend) {
    const std::size_t L = 40;
    AlleleTable table;
    const AlleleID inv = table.new_allele({}), tag = table.new_allele({});

    // Gametes of one parent whose second haplotype carries `tag` everywhere but at the marker.
    // copies: of the inversion, 0, 1 (on the second haplotype) or 2.
    struct Seen { int within = 0, before = 0, at_begin = 0, at_end = 0, second = 0, bad_segments = 0; };
    const int trials = 5000;
    auto gametes = [&](auto rec, int copies, std::size_t offset, bool with_segments, std::size_t sites = 0, std::size_t also = 0) {
        Population<Storage, NoMutation, decltype(rec), NeutralFitness> pop(1, sites ? sites : L, {}, rec, {}, table);
        for (std::size_t s = 0; s < L; ++s) put(pop.storage(), 1, offset + s, tag);
        if (also) put(pop.storage(), 1, also, inv);
        if (copies >= 1) put(pop.storage(), 1, offset + 20, inv);
        if (copies == 2) put(pop.storage(), 0, offset + 20, inv);
        std::mt19937_64 rng(9);
        Seen seen;
        std::vector<InheritedSegment> segments;
        for (int t = 0; t < trials; ++t) {
            pop.prepare_offspring_buffer();
            segments.clear();
            pop.recombine(0, 0, rng, with_segments ? &segments : nullptr);
            // From the second haplotype?  At the marker of a parent with two copies one cannot tell: skip it.
            auto from_second = [&](std::size_t s) { return pop.storage().offspring_get(0, offset + s) == (s == 20 ? inv : tag); };
            auto switches = [&](std::size_t from, std::size_t to) {        // between the sites from .. to
                int n = 0;
                for (std::size_t s = from + 1; s <= to; ++s) {
                    if (copies == 2 && (s == 20 || s == 21)) continue;
                    n += from_second(s) != from_second(s - 1);
                }
                return n;
            };
            seen.within   += switches(10, 29) > 0;
            seen.before   += switches(0, 9) > 0;
            seen.at_begin += switches(9, 10) > 0;
            seen.at_end   += switches(29, 30) > 0;
            seen.second   += copies == 1 && from_second(20);
            for (const InheritedSegment& seg : segments) {
                seen.bad_segments += seg.begin > offset + 10 && seg.begin < offset + 30;
                for (SiteIndex s = seg.begin; s < seg.end; ++s)
                    if (s >= offset && s < offset + L && !(copies == 2 && s == offset + 20))
                        seen.bad_segments += from_second(s - offset) != (seg.parent_hap == 1);
            }
        }
        return seen;
    };
    using Rec = WithRules<MultiBreakpoint, Inversions>;
    const Rec rec{{4.0}, Inversions{}.add(10, 30, 20, inv)};
    for (const bool with_segments : {false, true}) {
        const std::string name = backend + (with_segments ? ", with segments" : "");
        const Seen one = gametes(rec, 1, 0, with_segments);
        check(one.within == 0, name + ": no crossover within an inversion in a parent with one copy");
        check(one.before > trials / 2 && one.at_begin > trials / 20 && one.at_end > trials / 20,
              name + ": but outside and at its ends");
        check_near(one.second / double(trials), 0.5, 0.03, name + ": either arrangement is passed on half the time");
        check(one.bad_segments == 0, name + ": segments match the gamete");
        check(gametes(rec, 2, 0, with_segments).within > trials / 2 && gametes(rec, 0, 0, with_segments).within > trials / 2,
              name + ": with two copies or none, crossovers fall within");
    }

    // Several chromosomes: the inversion is on the second.
    GenomeSpec genome = GenomeSpec::uniform_autosomes(2, L);
    for (auto& c : genome.chromosomes) c.recomb_map = RecombinationMap::uniform(L, 0.1);
    const BasicChromosomeRecombination<Inversions> chromosomes{genome, Inversions{}.add(L + 10, L + 30, L + 20, inv, 1)};
    const Seen second = gametes(chromosomes, 1, L, true, 2 * L), first = gametes(chromosomes, 1, 0, false, 2 * L, L + 20);
    check(second.within == 0 && second.before > trials / 3 && second.bad_segments == 0, backend + ": an inversion on the second chromosome");
    check(first.within > trials / 2, backend + ": does not act on the first");

    // Without an inversion to act on, the results are those of the policy alone, draw for draw.
    auto run = [&](auto rec2) {
        AlleleTable t2;
        using Pop = Population<Storage, BernoulliInfiniteAlleles, decltype(rec2), NeutralFitness>;
        Pop pop(50, L, {0.01}, rec2, {}, t2);
        AdvancedSimulation<Pop> sim(pop, 4);
        sim.run(20);
        std::string out;
        for (std::size_t h = 0; h < 100; ++h)
            for (std::size_t s = 0; s < L; ++s) out += std::to_string(pop.storage().get(h, s)) + ' ';
        return out;
    };
    check(run(MultiBreakpoint{2.0}) == run(Rec{{2.0}, Inversions{}.add(10, 30, 20, 1000000)}), backend + ": no inversion, no change");

    // In a population the alleles within the inversion stay with it, those outside do not.
    auto association = [&](bool inverted) {        // r² of the marker with a site within and one outside
        const std::size_t N = 1000;
        AlleleTable t2;
        const AlleleID i2 = t2.new_allele({}), g2 = t2.new_allele({});
        Inversions rules;
        if (inverted) rules.add(10, 30, 20, i2);
        using Pop = Population<Storage, NoMutation, Rec, NeutralFitness>;
        Pop pop(N, L, {}, Rec{{3.0}, rules}, {}, t2);
        for (std::size_t h = 0; h < 2 * N; h += 2)
            for (const std::size_t s : {std::size_t{12}, std::size_t{20}, std::size_t{38}}) put(pop.storage(), h, s, s == 20 ? i2 : g2);
        AdvancedSimulation<Pop> sim(pop, 8);
        sim.run(30);
        auto r2 = [&](std::size_t s) {
            double a = 0, b = 0, ab = 0;
            for (std::size_t h = 0; h < 2 * N; ++h) {
                const bool x = pop.storage().get(h, 20) == i2, y = pop.storage().get(h, s) == g2;
                a += x; b += y; ab += x && y;
            }
            a /= 2 * N; b /= 2 * N; ab /= 2 * N;
            return (ab - a * b) * (ab - a * b) / (a * (1 - a) * b * (1 - b));
        };
        return std::pair{r2(12), r2(38)};
    };
    const auto with = association(true), without = association(false);
    check(with.first > 1.0 - 1e-9, backend + ": alleles within the inversion stay with it: " + std::to_string(with.first));
    check(with.second < 0.1 && without.first < 0.1, backend + ": those outside, or without an inversion, do not: " +
          std::to_string(with.second) + ", " + std::to_string(without.first));

    int refused = 0;
    try { Inversions{}.add(10, 30, 30, inv); } catch (const std::invalid_argument&) { ++refused; }
    try { Inversions{}.add(10, 30, 9, inv); } catch (const std::invalid_argument&) { ++refused; }
    try { Inversions{}.add(10, 30, 20, kRefAllele); } catch (const std::invalid_argument&) { ++refused; }
    struct Blind : NoBreakpoints, Inversions {};
    try {
        Population<Storage, NoMutation, Blind, NeutralFitness> pop(1, L, {}, {}, {}, table);
        std::mt19937_64 rng(1);
        pop.prepare_offspring_buffer();
        pop.recombine(0, 0, rng);
    } catch (const std::logic_error&) { ++refused; }
    check(refused == 4, backend + ": invalid inversions and policies without breakpoints() are refused");
}

// ── What is passed on outside the genome ────────────────────────────────────
// Offspring record who their parents were, and live where their mother did.
struct Upbringing {
    void inherit(Individual& child, const Individual& mother, const Individual& father, std::mt19937_64&) const {
        child.info_fields = {mother.info_fields[2], father.info_fields[2], child.info_fields[2], mother.info_fields[3]};
        child.deme = mother.deme;
    }
};
struct RaisedCrossovers : MultiBreakpoint, Upbringing {};

template <typename Pop, typename Mating>
static void check_upbringing(const std::string& name, Pop& pop, const AlleleTable& table, Generation generations,
                             std::size_t new_N, bool clonal, Mating mating) {
    // Every founder has an allele of its own at site 0, with its number in
    // `origin_gen`; info field 2 is the number of the slot, 3 the maternal line.
    const std::size_t N = pop.size();
    for (std::size_t i = 0; i < N; ++i) {
        pop.individuals()[i].info_fields = {-1, -1, double(i), double(i)};
        pop.individuals()[i].deme = static_cast<DemeID>(i % 7);
    }
    std::vector<Individual> parents = pop.individuals();
    AdvancedSimulation<Pop, FitnessProportionate, Mating> sim(pop, 11, {}, mating);
    if (new_N != N) {
        DemographicSchedule sizes;
        sizes.add_size_change(0, new_N);
        sim.set_demographics(sizes);
    }
    bool parents_right = true, demes_right = true, slots_kept = true;
    for (Generation g = 0; g < generations; ++g) {
        sim.run(1);
        for (std::size_t i = 0; i < pop.size(); ++i) {
            const Individual& child = pop.individuals()[i];
            const auto mother = std::size_t(child.info_fields[0]), father = std::size_t(child.info_fields[1]);
            // The haplotypes say who the parents were, in the first generation.
            if (g == 0) {
                const auto from = [&](std::size_t h) { return std::size_t(table[pop.storage().get(h, 0)].origin_gen); };
                parents_right = parents_right && from(2 * i) == mother && from(2 * i + 1) == father;
            }
            parents_right = parents_right && mother < parents.size() && father < parents.size() &&
                            (!clonal || mother == father) && child.info_fields[3] == parents[mother].info_fields[3];
            demes_right = demes_right && child.deme == parents[mother].deme;
            slots_kept = slots_kept && child.index == i && child.info_fields[2] < double(parents.size());
        }
        parents = pop.individuals();
        for (std::size_t i = 0; i < pop.size(); ++i) pop.individuals()[i].info_fields[2] = double(i);
        parents = pop.individuals();
    }
    check(pop.size() == new_N, name + ": population size");
    check(parents_right, name + ": offspring know their parents");
    check(demes_right, name + ": offspring live where their mothers did");
    check(slots_kept, name + ": records start as those of their slots");
    std::set<double> lines;
    for (const Individual& x : pop.individuals()) lines.insert(x.info_fields[3]);
    check(generations < 20 || lines.size() < N / 4, name + ": maternal lines die out");
}

template <typename Storage>
static void test_inherit(const std::string& backend) {
    using Pop = Population<Storage, NoMutation, RaisedCrossovers, NeutralFitness>;
    static_assert(Pop::kInherits);
    static_assert(!(Population<Storage, NoMutation, MultiBreakpoint, NeutralFitness>::kInherits));
    static_assert(!(Population<Storage, NoMutation, ChromosomeRecombination, NeutralFitness>::kInherits));
    static_assert(Population<Storage, NoMutation, BasicChromosomeRecombination<Upbringing>, NeutralFitness>::kInherits);

    const std::size_t N = 120, L = 6;
    AlleleTable table;
    std::vector<AlleleID> own(N);
    for (std::size_t i = 0; i < N; ++i) own[i] = table.new_allele({Generation(i), 0.0, 0.5, {}});
    auto founders = [&](auto& pop) {
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t h : {2 * i, 2 * i + 1}) put(pop.storage(), h, 0, own[i]);
    };
    struct Case { const char* name; std::size_t new_N; Generation generations; };
    for (const Case& c : {Case{"same size", N, 1}, Case{"shrinking", 50, 1}, Case{"growing", 300, 1}, Case{"many generations", N, 40}}) {
        Pop pop(N, L, {}, RaisedCrossovers{{1.0}, {}}, {}, table);
        founders(pop);
        check_upbringing(backend + ", " + c.name, pop, table, c.generations, c.new_N, false, RandomMating{});
    }
    {
        Pop pop(N, L, {}, RaisedCrossovers{{1.0}, {}}, {}, table);
        founders(pop);
        check_upbringing(backend + ", clones", pop, table, 1, N, true, ClonalMating{});
    }
    {
        using Chromosomes = Population<Storage, NoMutation, BasicChromosomeRecombination<Upbringing>, NeutralFitness>;
        Chromosomes pop(N, L, {}, BasicChromosomeRecombination<Upbringing>{GenomeSpec::uniform_autosomes(2, 3)}, {}, table);
        founders(pop);
        check_upbringing(backend + ", chromosomes", pop, table, 1, N, false, RandomMating{});
    }

    // The basic driver does it too.
    Pop pop(N, L, {}, RaisedCrossovers{{1.0}, {}}, {}, table);
    founders(pop);
    for (std::size_t i = 0; i < N; ++i) pop.individuals()[i].info_fields = {-1, -1, double(i), double(i)};
    Simulation<Pop> sim(pop, 5);
    sim.run(1);
    bool right = true;
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t k = 0; k < 2; ++k)
            right = right && double(table[pop.storage().get(2 * i + k, 0)].origin_gen) == pop.individuals()[i].info_fields[k];
    check(right, backend + ", basic driver: offspring know their parents");
}

// ── Cultural transmission ───────────────────────────────────────────────────
template <typename Storage>
static void test_culture(const std::string& backend) {
    using Rec = WithRules<MultiBreakpoint, Learning>;
    using Pop = Population<Storage, NoMutation, Rec, NeutralFitness>;
    const std::size_t N = 400, L = 10;

    // Founder i has an allele of its own, whose `origin_gen` is i, and the trait i.
    auto founders = [&](Pop& pop, AlleleTable& table) {
        for (std::size_t i = 0; i < N; ++i) {
            const AlleleID a = table.new_allele({Generation(i), 0.0, 0.5, ""});
            put(pop.storage(), 2 * i, 0, a);
            put(pop.storage(), 2 * i + 1, 0, a);
            pop.individuals()[i].position = {double(i), 0.0};
            pop.individuals()[i].deme = static_cast<DemeID>(i % 4);
        }
        teach(pop.individuals(), 1, [](std::size_t i) { return double(i); });
    };
    auto one_generation = [&](Learning how, auto&& each) {
        AlleleTable table;
        Pop pop(N, L, {}, Rec{{1.0}, how}, {}, table);
        founders(pop, table);
        AdvancedSimulation<Pop> sim(pop, 5);
        sim.run(1);
        for (std::size_t i = 0; i < N; ++i) {
            const auto mother = std::size_t(table[pop.storage().get(2 * i, 0)].origin_gen);
            const auto father = std::size_t(table[pop.storage().get(2 * i + 1, 0)].origin_gen);
            each(pop.individuals()[i], mother, father);
        }
    };

    Learning how;
    how.field = 1;
    {
        std::size_t from_mother = 0, from_father = 0, other = 0;
        one_generation(how, [&](const Individual& c, std::size_t m, std::size_t f) {
            const double v = c.info_fields.at(1);
            if (v == double(m)) ++from_mother; else if (v == double(f)) ++from_father; else ++other;
        });
        check(other == 0, backend + ": the trait is learned from a parent");
        check_near(double(from_mother) / N, 0.5, 0.1, backend + ": from either parent");
        (void)from_father;
    }
    {
        Learning maternal = how;
        maternal.from_mother = 1.0;
        bool ok = true;
        one_generation(maternal, [&](const Individual& c, std::size_t m, std::size_t) { ok = ok && c.info_fields[1] == double(m); });
        check(ok, backend + ": from the mother only");
        maternal.from_mother = 0.0;
        ok = true;
        one_generation(maternal, [&](const Individual& c, std::size_t, std::size_t f) { ok = ok && c.info_fields[1] == double(f); });
        check(ok, backend + ": from the father only");
    }
    {
        Learning oblique = how;
        oblique.from_parent = 0.0;
        std::size_t parents = 0;
        bool ok = true;
        std::set<double> models;
        one_generation(oblique, [&](const Individual& c, std::size_t m, std::size_t f) {
            const double v = c.info_fields[1];
            ok = ok && v >= 0 && v < double(N) && v == std::floor(v);
            parents += v == double(m) || v == double(f);
            models.insert(v);
        });
        check(ok && parents < 10 && models.size() > N / 2, backend + ": from any adult");

        oblique.radius = 3.0;
        ok = true;
        models.clear();
        one_generation(oblique, [&](const Individual& c, std::size_t m, std::size_t) {
            ok = ok && std::abs(c.info_fields[1] - double(m)) <= 3.0;
            models.insert(c.info_fields[1] - double(m));
        });
        check(ok && models.size() == 7, backend + ": from an adult near the mother");

        oblique.same_deme = true;             // every fourth individual: none but herself within the radius
        ok = true;
        one_generation(oblique, [&](const Individual& c, std::size_t m, std::size_t) { ok = ok && c.info_fields[1] == double(m); });
        check(ok, backend + ": from the mother if nobody else is near");
        oblique.radius = 0.0;
        ok = true;
        models.clear();
        one_generation(oblique, [&](const Individual& c, std::size_t m, std::size_t) {
            ok = ok && std::size_t(c.info_fields[1]) % 4 == m % 4;
            models.insert(c.info_fields[1]);
        });
        check(ok && models.size() > N / 2, backend + ": from an adult of the mother's deme");

        Learning half = how;
        half.from_parent = 0.5;
        parents = 0;
        one_generation(half, [&](const Individual& c, std::size_t m, std::size_t f) {
            parents += c.info_fields[1] == double(m) || c.info_fields[1] == double(f);
        });
        check_near(double(parents) / N, 0.5, 0.1, backend + ": from a parent half of the time");
    }
    {
        Learning noisy = how;
        noisy.from_mother = 1.0;
        noisy.error_sd = 2.0;
        double sum = 0, squares = 0;
        one_generation(noisy, [&](const Individual& c, std::size_t m, std::size_t) {
            const double d = c.info_fields[1] - double(m);
            sum += d; squares += d * d;
        });
        check_near(sum / N, 0.0, 0.4, backend + ": copying errors have no direction");
        check_near(std::sqrt(squares / N), 2.0, 0.3, backend + ": size of copying errors");
    }

    // A trait that some fail to learn, and one that is good to have
    auto share_after = [&](double success, double benefit, Generation generations, std::size_t n, double start) {
        using Fit = CulturalFitness<>;
        using P = Population<Storage, NoMutation, Rec, Fit>;
        Learning l;
        l.success = success;
        AlleleTable table;
        Fit fit;
        fit.benefit = benefit;
        P pop(n, L, {}, Rec{{1.0}, l}, fit, table);
        teach(pop.individuals(), 0, [&](std::size_t i) { return double(i) < start * double(n) ? 1.0 : 0.0; });
        AdvancedSimulation<P> sim(pop, 8);
        sim.run(generations);
        bool binary = true;
        for (const Individual& ind : pop.individuals()) binary = binary && (ind.info_fields[0] == 0.0 || ind.info_fields[0] == 1.0);
        check(binary, backend + ": a trait of 0 or 1 stays so");
        return mean_learned(pop.individuals(), 0);
    };
    check_near(share_after(0.8, 0.0, 1, 5000, 1.0), 0.8, 0.03, backend + ": some fail to learn");
    check_near(share_after(0.8, 0.0, 5, 5000, 1.0), std::pow(0.8, 5), 0.04, backend + ": and the trait is lost");
    check_near(share_after(1.0, 0.5, 1, 20000, 0.3), learned_share_after(0.3, 0.5), 0.015, backend + ": a useful trait spreads as expected");
    check_near(learned_share_after(0.3, 0.5), 0.45 / 1.15, 1e-12, backend + ": expectation");
    {
        double p = 0.3;
        for (int g = 0; g < 6; ++g) p = learned_share_after(p, 0.5, 0.95);
        check_near(share_after(0.95, 0.5, 6, 20000, 0.3), p, 0.03, backend + ": also if some fail to learn");
    }

    // Genes and culture together
    auto coevolve = [&](double benefit, double carrier_success, double gene_benefit, double taught, std::uint64_t seed) {
        using Fit = CulturalFitness<>;
        using P = Population<Storage, NoMutation, Rec, Fit>;
        const std::size_t n = 8000;
        AlleleTable table;
        const AlleleID apt = table.new_allele({});
        Learning l;
        l.success = 0.7;
        if (carrier_success >= 0) l.predisposition = Learning::Predisposition{4, apt, carrier_success};
        Fit fit;
        fit.benefit = benefit;
        if (gene_benefit != 0) fit.gene = Fit::Gene{4, apt, gene_benefit};
        P pop(n, L, {}, Rec{{1.0}, l}, fit, table);
        for (std::size_t h = 0; h < 2 * n; h += 5) put(pop.storage(), h, 4, apt);          // 20%
        teach(pop.individuals(), 0, [&](std::size_t i) { return double(i) < taught * double(n) ? 1.0 : 0.0; });
        AdvancedSimulation<P> sim(pop, seed);
        sim.run(40);
        std::size_t copies = 0;
        for (std::size_t h = 0; h < 2 * n; ++h) copies += pop.storage().get(h, 4) == apt;
        return std::array<double, 2>{double(copies) / double(2 * n), mean_learned(pop.individuals(), 0)};
    };
    {
        // Carriers always learn; others fail three times in ten.
        const auto useful = coevolve(0.5, 1.0, 0.0, 1.0, 3), useless = coevolve(0.0, 1.0, 0.0, 1.0, 3), nobody = coevolve(0.5, -1, 0.0, 1.0, 3);
        check(useful[0] > 0.6, backend + ": an allele that helps to learn a useful trait spreads: " + std::to_string(useful[0]));
        check_near(useless[0], 0.2, 0.05, backend + ": but not if the trait is of no use");
        // Without the allele the trait settles where 0.7 × 1.5 / (1 + 0.5 p) = 1.
        check(useful[1] > 0.8, backend + ": and the trait is kept with the allele: " + std::to_string(useful[1]));
        check_near(nobody[1], 0.1, 0.04, backend + ": while without it few have the trait");
    }
    {
        // An allele that pays only for those with the trait, which all learn.
        Learning sure;
        const auto with = coevolve(0.0, 1.0, 0.2, 1.0, 4), without = coevolve(0.0, 1.0, 0.2, 0.0, 4);
        check(with[0] > 0.65, backend + ": an allele that pays with the trait spreads where the trait is: " + std::to_string(with[0]));
        check_near(without[0], 0.2, 0.05, backend + ": and not where it is not");
        (void)sure;
    }

    // With several chromosomes, and repeatable on several threads
    {
        const GenomeSpec genome = GenomeSpec::uniform_autosomes(2, 5);
        using CRec = BasicChromosomeRecombination<Learning>;
        using P = Population<Storage, NoMutation, CRec, CulturalFitness<>>;
        auto run = [&](std::size_t threads) {
            AlleleTable table;
            Learning l;
            l.from_parent = 0.5;
            l.error_sd = 0.1;
            CulturalFitness<> fit;
            fit.benefit = 0.1;
            P pop(200, genome.total_sites(), {}, CRec{genome, l}, fit, table);
            teach(pop.individuals(), 0, [](std::size_t i) { return double(i % 3); });
            AdvancedSimulation<P> sim(pop, 6);
            if (threads) sim.set_threads(threads);
            sim.run(10);
            std::vector<double> traits;
            for (const Individual& ind : pop.individuals()) traits.push_back(ind.info_fields.at(0));
            return traits;
        };
        const auto once = run(0);
        check(once == run(0) && detail::variance_of(once) > 0, backend + ": learning with several chromosomes, repeatable");
        check(run(3) == run(3), backend + ": repeatable on several threads");
    }
}

int main() {
    test_drive<DenseHaplotypes>("Dense drive");
    test_drive<SparseVariants>("Sparse drive");
    test_meiotic_drive<DenseHaplotypes>("Dense meiotic drive");
    test_meiotic_drive<SparseVariants>("Sparse meiotic drive");
    test_gene_drive<DenseHaplotypes>("Dense gene drive");
    test_gene_drive<SparseVariants>("Sparse gene drive");
    test_inversions<DenseHaplotypes>("Dense inversions");
    test_inversions<SparseVariants>("Sparse inversions");
    test_inherit<DenseHaplotypes>("Dense inherit");
    test_inherit<SparseVariants>("Sparse inherit");
    test_culture<DenseHaplotypes>("Dense culture");
    test_culture<SparseVariants>("Sparse culture");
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
