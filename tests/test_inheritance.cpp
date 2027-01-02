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

int main() {
    test_drive<DenseHaplotypes>("Dense drive");
    test_drive<SparseVariants>("Sparse drive");
    test_meiotic_drive<DenseHaplotypes>("Dense meiotic drive");
    test_meiotic_drive<SparseVariants>("Sparse meiotic drive");
    test_inherit<DenseHaplotypes>("Dense inherit");
    test_inherit<SparseVariants>("Sparse inherit");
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
