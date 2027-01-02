// =============================================================================
// test_chromosome.cpp — Checks on the inheritance of autosomes, sex chromosomes
// and mitochondrial DNA, by hand and in the simulation drivers.  Exits non-zero
// on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -o test_chromosome tests/test_chromosome.cpp
//   ./test_chromosome
// =============================================================================
#include "genetics/gensim.hpp"

#include <cmath>
#include <cstdio>
#include <map>
#include <set>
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

template <typename F>
static bool rejected(F f) {
    try { f(); } catch (const std::invalid_argument&) { return true; }
    return false;
}

enum : std::size_t { kAuto, kX, kY, kMito };
constexpr std::size_t kSites = 20;

static GenomeSpec genome() {
    auto g = GenomeSpec::uniform_autosomes(1, kSites, 0.05);
    g.add_sex_chromosomes(kSites, kSites, 0.05).add_mitochondrial(kSites);
    return g;
}

// Alleles name the founder haplotype they come from: h + 1.
static void label_founders(MultiChromGenome& g, const std::vector<Sex>& sex) {
    auto fill = [&](std::size_t h, std::size_t c) {
        for (std::size_t s = 0; s < kSites; ++s)
            g.offspring_set(h, c, s, static_cast<AlleleID>(h + 1));
    };
    for (std::size_t i = 0; i < sex.size(); ++i) {
        fill(2 * i, kAuto); fill(2 * i + 1, kAuto);
        fill(2 * i, kX);
        fill(sex[i] == Sex::Female ? 2 * i + 1 : 2 * i, kX);
        if (sex[i] == Sex::Male) fill(2 * i + 1, kY);
        fill(2 * i, kMito);
    }
    g.swap_buffers();
}

// Follow every chromosome for many generations against an independent record of
// the paternal and maternal lines.
static void test_lineages() {
    const std::size_t N = 40;
    std::mt19937_64 rng(5);
    std::vector<Sex> sex(N);
    for (std::size_t i = 0; i < N; ++i) sex[i] = i % 2 ? Sex::Male : Sex::Female;

    MultiChromGenome g(N, genome());
    label_founders(g, sex);
    std::vector<AlleleID> y(N), mito(N);      // expected, by line of descent
    for (std::size_t i = 0; i < N; ++i) {
        y[i]    = sex[i] == Sex::Male ? static_cast<AlleleID>(2 * i + 2) : kRefAllele;
        mito[i] = static_cast<AlleleID>(2 * i + 1);
    }

    bool y_ok = true, mito_ok = true, x_ok = true, auto_ok = true, empty_ok = true;
    for (int gen = 0; gen < 30; ++gen) {
        std::vector<std::size_t> mothers, fathers;
        for (std::size_t i = 0; i < N; ++i)
            (sex[i] == Sex::Male ? fathers : mothers).push_back(i);
        const auto parents = g;               // a copy, to compare with
        std::vector<Sex> child(N);
        std::vector<AlleleID> y2(N), mito2(N);
        std::vector<std::size_t> ma(N), pa(N);
        for (std::size_t i = 0; i < N; ++i) {
            ma[i] = mothers[rng() % mothers.size()];
            pa[i] = fathers[rng() % fathers.size()];
            child[i] = i < 2 ? (i ? Sex::Male : Sex::Female)
                             : (rng() % 2 ? Sex::Male : Sex::Female);
            g.reproduce(ma[i], pa[i], i, child[i], rng);
            y2[i]    = child[i] == Sex::Male ? y[pa[i]] : kRefAllele;
            mito2[i] = mito[ma[i]];
        }
        g.swap_buffers();
        sex = child; y = y2; mito = mito2;

        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t s = 0; s < kSites; ++s) {
                const bool male = sex[i] == Sex::Male;
                auto from = [&](std::size_t c, std::size_t hap, std::size_t p) {
                    const AlleleID a = g.get(hap, c, s);
                    return a == parents.get(2 * p, c, s) || a == parents.get(2 * p + 1, c, s);
                };
                y_ok     &= g.get(2 * i + 1, kY, s) == y[i];
                mito_ok  &= g.get(2 * i, kMito, s) == mito[i];
                x_ok     &= from(kX, 2 * i, ma[i]) && g.get(2 * i, kX, s) != kRefAllele;
                if (!male) x_ok &= g.get(2 * i + 1, kX, s) == parents.get(2 * pa[i], kX, s);
                auto_ok  &= from(kAuto, 2 * i, ma[i]) && from(kAuto, 2 * i + 1, pa[i]);
                empty_ok &= g.get(2 * i, kY, s) == kRefAllele &&
                            g.get(2 * i + 1, kMito, s) == kRefAllele &&
                            (!male || g.get(2 * i + 1, kX, s) == kRefAllele);
            }
    }
    check(y_ok,     "Y follows the paternal line to sons only");
    check(mito_ok,  "mtDNA follows the maternal line");
    check(x_ok,     "X comes from the mother, and to daughters also from the father");
    check(auto_ok,  "autosomes come from both parents");
    check(empty_ok, "slots without a copy hold the reference");
}

// Both copies are transmitted equally often, chromosomes independently.
static void test_segregation() {
    auto spec = GenomeSpec::uniform_autosomes(2, 2, 0.0);
    spec.add_sex_chromosomes(2, 2);
    const int n = 20000;
    MultiChromGenome g(2, spec);              // 0 is the mother, 1 the father
    for (std::size_t c = 0; c < 3; ++c)
        for (std::size_t s = 0; s < 2; ++s) g.offspring_set(1, c, s, 1);
    g.swap_buffers();
    std::mt19937_64 rng(8);
    int a = 0, b = 0, x = 0, same = 0;
    for (int k = 0; k < n; ++k) {
        g.meiosis(0, 0, Sex::Female, Sex::Male, true, rng);
        const auto& st = g.storage();
        const bool ga = st.offspring_get(0, 0), gb = st.offspring_get(0, 2),
                   gx = st.offspring_get(0, 4);
        a += ga; b += gb; x += gx; same += ga == gb;
    }
    auto half = [&](int k) { return std::abs(k - n / 2) < 5 * std::sqrt(n / 4.0); };
    check(half(a) && half(b), "autosomal copies segregate 1:1");
    check(half(x),            "a mother's X copies segregate 1:1");
    check(half(same),         "chromosomes assort independently");
}

static void test_errors() {
    std::mt19937_64 rng(1);
    MultiChromGenome g(2, genome());
    check(rejected([&] { g.meiosis(0, 1, Sex::Female, Sex::Male, true, rng); }),  "maternal gamete in the paternal slot");
    check(rejected([&] { g.meiosis(0, 0, Sex::Male, Sex::Male, true, rng); }),    "a male mother");
    check(rejected([&] { g.meiosis(0, 0, Sex::Hermaphrodite, Sex::Male, true, rng); }), "a hermaphrodite parent with sex chromosomes");
    check(rejected([&] { g.reproduce(0, 1, 0, Sex::Hermaphrodite, rng); }),       "hermaphrodite offspring with sex chromosomes");

    MultiChromGenome h(2, GenomeSpec::uniform_autosomes(2, 5).add_mitochondrial(3));
    check(!rejected([&] { h.meiosis(0, 0, Sex::Hermaphrodite, Sex::Hermaphrodite, true, rng);
                          h.meiosis(0, 1, Sex::Hermaphrodite, Sex::Hermaphrodite, false, rng); }),
          "hermaphrodites without sex chromosomes are fine");
}

// ── In the simulation drivers ───────────────────────────────────────────────
struct NoMutation {
    template <typename Storage>
    void operator()(Storage&, AlleleTable&, Generation, std::mt19937_64&) const {}
};

template <typename Storage>
static void set_founder(Storage& s, std::size_t h, SiteIndex site, AlleleID a) {
    if constexpr (PointerAccessStorage<Storage>) s.hap_ptr(h)[site] = a;
    else                                         s.set(h, site, a);
}

// Label every founder copy with its haplotype + 1.
template <typename Pop>
static void label_founders(Pop& pop, const GenomeSpec& g) {
    for (std::size_t h = 0; h < 2 * pop.size(); ++h)
        for (std::size_t c = 0, s = 0; c < g.num_chromosomes(); ++c)
            for (std::size_t k = 0; k < g.chromosomes[c].num_sites; ++k, ++s)
                if (has_copy(g.chromosomes[c].type, h, pop.individuals()[h / 2].sex))
                    set_founder(pop.storage(), h, s, AlleleID(h + 1));
}

// Every copy comes from the right parent and the right slot, also while the
// population size changes.
template <typename Storage>
static void test_driver(const std::string& name) {
    const std::size_t N = 30;
    const auto spec = genome();
    AlleleTable table;
    using Pop = Population<Storage, NoMutation, ChromosomeRecombination, NeutralFitness>;
    Pop pop(N, spec.total_sites(), {}, ChromosomeRecombination{spec}, {}, table);
    std::mt19937_64 rng(3);
    pop.assign_sex(0.4, rng);
    label_founders(pop, spec);

    AdvancedSimulation<Pop, FitnessProportionate, SexualMating> sim(pop, 11);
    DemographicSchedule sizes;
    sizes.add_size_change(8, 50);
    sizes.add_size_change(16, 12);
    sim.set_demographics(sizes).enable_ancestry();

    bool ok = true;
    std::size_t switches = 0;
    for (Generation g = 1; g <= 24; ++g) {
        const Storage parents = pop.storage();
        sim.run(1);
        for (const BirthRecord* r : sim.ancestry()->offspring_of_generation(g)) {
            const std::size_t i = r->offspring.index, ma = 2 * r->parent0.index, pa = 2 * r->parent1.index;
            const Sex sex = pop.individuals()[i].sex;
            for (std::size_t c = 0, s = 0; c < 4; ++c) {
                std::set<std::size_t> used;
                for (std::size_t k = 0; k < kSites; ++k, ++s)
                    for (std::size_t slot = 0; slot < 2; ++slot) {
                        const AlleleID a = pop.storage().get(2 * i + slot, s);
                        if (!has_copy(spec.chromosomes[c].type, slot, sex)) { ok = ok && a == kRefAllele; continue; }
                        const std::size_t p = slot ? pa : ma;
                        const bool any = c == kAuto || (c == kX && slot == 0);
                        const bool from0 = a == parents.get(p, s), from1 = a == parents.get(p + 1, s);
                        ok = ok && a != kRefAllele && (any ? from0 || from1 : c == kY ? from1 : from0);
                        if (any && from0 != from1) used.insert(2 * slot + from1);
                    }
                switches += used.size() > 1;
            }
        }
    }
    check(pop.size() == 12, name + ": the size changed");
    check(ok, name + ": every copy comes from the right parent");
    check(switches > 100, name + ": chromosomes recombine");
}

// Mutations only happen to copies that exist, in proportion to their number.
template <typename Storage>
static void test_mutations(const std::string& name) {
    const std::size_t N = 200;
    const auto spec = genome();
    AlleleTable table;
    using Pop = Population<Storage, BernoulliInfiniteAlleles, ChromosomeRecombination, NeutralFitness>;
    Pop pop(N, spec.total_sites(), {0.05}, ChromosomeRecombination{spec}, {}, table);
    for (std::size_t i = 0; i < N; ++i) pop.individuals()[i].sex = i % 4 ? Sex::Female : Sex::Male;
    AdvancedSimulation<Pop, FitnessProportionate, SexualMating> sim(pop, 4);
    sim.run(1);
    bool none = true;
    std::vector<double> rate;
    for (std::size_t c = 0; c < 4; ++c) {
        std::size_t total = 0, in_copies = 0;
        for (std::size_t h = 0; h < 2 * N; ++h)
            for (std::size_t k = 0; k < kSites; ++k)
                total += pop.storage().get(h, c * kSites + k) != kRefAllele;
        const ChromosomeCopies copies(pop.storage(), spec, c, pop.individuals());
        for (std::size_t h = 0; h < copies.num_haplotypes(); ++h)
            for (std::size_t k = 0; k < kSites; ++k) in_copies += copies.get(h, k) != kRefAllele;
        none = none && total == in_copies;
        const double n = double(copies.num_haplotypes() * kSites), p = 1 - std::exp(-0.05);
        rate.push_back((double(in_copies) / n - p) / std::sqrt(p * (1 - p) / n));
    }
    check(none, name + ": no mutations without a copy");
    bool near = true;
    for (const double z : rate) near = near && std::abs(z) < 4.5;
    check(near, name + ": the mutation rate is the same on all chromosomes");
}

// Loss of diversity by drift against exact expectations.  With Nf mothers and
// Nm fathers, A, B and C are the chances that two X copies drawn with
// replacement are alike: both from females, one from each sex, both from males.
static void test_drift() {
    constexpr int T = 8, R = 3000;
    constexpr std::size_t Nf = 8, Nm = 4;
    const double f = Nf, m = Nm;
    double A = 1 / (2 * f), B = 0, C = 1 / m, Y = 1 / m, M = 1 / f;
    for (int t = 0; t < T; ++t) {
        const double same = f * (f - 1) / (4 * f * f);
        const double a = 1 / (2 * f) + same * (A + C) + B / 2;
        const double b = (A + B) / 2, c = 1 / m + (1 - 1 / m) * A;
        A = a; B = b; C = c;
        Y = 1 / m + (1 - 1 / m) * Y;
        M = 1 / f + (1 - 1 / f) * M;
    }
    GenomeSpec spec;
    spec.add_sex_chromosomes(1, 1).add_mitochondrial(1);
    using Pop = Population<DenseHaplotypes, NoMutation, ChromosomeRecombination, NeutralFitness>;
    std::vector<std::vector<double>> seen(4);
    for (int r = 0; r < R; ++r) {
        AlleleTable table;
        Pop pop(Nf + Nm, 3, {}, ChromosomeRecombination{spec}, {}, table);
        for (std::size_t i = 0; i < Nf + Nm; ++i) pop.individuals()[i].sex = i < Nf ? Sex::Female : Sex::Male;
        label_founders(pop, spec);
        AdvancedSimulation<Pop, FitnessProportionate, SexualMating> sim(pop, std::uint64_t(r));
        sim.run(T);
        auto alike = [&](SiteIndex site, std::size_t from, std::size_t to) {     // copies in these haplotypes
            std::map<AlleleID, double> n;
            double total = 0, sum = 0;
            for (std::size_t h = from; h < to; ++h)
                if (const AlleleID a = pop.storage().get(h, site); a != kRefAllele) { ++n[a]; ++total; }
            for (auto& [a, k] : n) sum += k * k / (total * total);
            return sum;
        };
        seen[0].push_back(alike(0, 0, 2 * Nf));
        seen[1].push_back(alike(0, 2 * Nf, 2 * (Nf + Nm)));
        seen[2].push_back(alike(1, 0, 2 * (Nf + Nm)));
        seen[3].push_back(alike(2, 0, 2 * (Nf + Nm)));
    }
    const double expected[] = {A, C, Y, M};
    const char* names[] = {"X in females", "X in males", "Y", "mtDNA"};
    for (std::size_t k = 0; k < 4; ++k) {
        double mean = 0, var = 0;
        for (double x : seen[k]) mean += x / R;
        for (double x : seen[k]) var += (x - mean) * (x - mean) / (R - 1);
        const double se = std::sqrt(var / R);
        check(std::abs(mean - expected[k]) < 4 * se && se < 0.01,
              std::string("drift of ") + names[k] + ": " + std::to_string(mean) + " for " + std::to_string(expected[k]));
    }
}

template <typename Storage>
static void test_fitness(const std::string& name) {
    const auto spec = genome();
    AlleleTable t;
    const AlleleID a = t.new_allele({0, -0.5, 0.1, ""}), b = t.new_allele({0, 0.2, 0.5, ""});
    Storage g(2, spec.total_sites());             // 0 is a daughter, 1 a son
    const SiteIndex X = kSites, Y = 2 * kSites, M = 3 * kSites;
    std::vector<Individual> who(2);
    who[0].sex = Sex::Female;
    who[1].sex = Sex::Male;
    auto near = [](double x, double y) { return std::abs(x - y) < 1e-12; };
    const ChromosomeFitness mult{spec}, add{spec, true};
    auto expect = [&](double w0, double w1, double a0, double a1, const std::string& what) {
        check(near(mult(g, 0, t, who[0]), w0) && near(mult(g, 1, t, who[1]), w1) &&
              near(add(g, 0, t, who[0]), a0) && near(add(g, 1, t, who[1]), a1), name + ": fitness, " + what);
    };
    expect(1, 1, 1, 1, "reference");
    set_founder(g, 0, X + 3, a); set_founder(g, 2, X + 3, a);
    expect(0.95, 0.5, 0.95, 0.5, "recessive allele on the X");
    set_founder(g, 1, X + 3, a);
    expect(0.5, 0.5, 0.5, 0.5, "homozygous daughter");
    set_founder(g, 3, Y, b); set_founder(g, 0, M, b); set_founder(g, 2, M + 1, b);
    expect(0.6, 0.72, 0.7, 0.9, "Y and mtDNA");
    set_founder(g, 0, 0, a); set_founder(g, 2, 0, a); set_founder(g, 3, 0, b);
    expect(0.57, 0.72 * 0.95 * 1.1, 0.65, 0.95, "autosomes");

    // For autosomes alone, the same as the standard policies.
    const auto autosomes = GenomeSpec::uniform_autosomes(4, kSites);
    std::mt19937_64 rng(1);
    for (std::size_t h = 0; h < 4; ++h)
        for (SiteIndex s = 0; s < 4 * kSites; ++s) set_founder(g, h, s, AlleleID(rng() % 3));
    check(near(ChromosomeFitness{autosomes}(g, 1, t, who[1]), MultiplicativeFitness{}(g, 1, t)) &&
          near(ChromosomeFitness({autosomes, true})(g, 1, t, who[1]), AdditiveFitness{}(g, 1, t)),
          name + ": fitness with autosomes only");

    // Population passes on the sexes.
    using Pop = Population<Storage, NoMutation, ChromosomeRecombination, ChromosomeFitness>;
    Pop pop(2, spec.total_sites(), {}, ChromosomeRecombination{spec}, mult, t);
    pop.individuals() = who;
    set_founder(pop.storage(), 0, X, a); set_founder(pop.storage(), 2, X, a);
    pop.compute_fitness();
    check(near(pop.fitness()[0], 0.95) && near(pop.fitness()[1], 0.5), name + ": fitness in a population");
}

// Asking for the segments changes nothing, and they explain the result.
template <typename Storage, typename Recombination>
static void test_segments(const std::string& name, const Recombination& rec) {
    const std::size_t L = 4 * kSites;
    AlleleTable table;
    Population<Storage, NoMutation, Recombination, NeutralFitness> plain(2, L, {}, rec, {}, table);
    plain.individuals()[0].sex = Sex::Female;
    plain.individuals()[1].sex = Sex::Male;
    for (std::size_t h = 0; h < 4; ++h)
        for (SiteIndex s = 0; s < L; ++s) set_founder(plain.storage(), h, s, AlleleID(h + 1));
    auto traced = plain;
    std::mt19937_64 rng1(6), rng2(6);
    bool same = true, explained = true;
    for (int k = 0; k < 200; ++k) {
        plain.prepare_offspring_buffer();
        traced.prepare_offspring_buffer();
        for (std::size_t h = 0; h < 4; ++h) {
            std::vector<InheritedSegment> segments;
            plain.recombine(h % 2, h, rng1);
            traced.recombine(h % 2, h, rng2, &segments);
            std::vector<AlleleID> row(L, kRefAllele);
            SiteIndex last = 0;
            for (const auto& x : segments) {
                explained = explained && x.begin >= last && x.begin < x.end && x.end <= L;
                last = x.end;
                for (SiteIndex s = x.begin; s < x.end; ++s) row[s] = AlleleID(x.parent_hap + 1);
            }
            for (SiteIndex s = 0; s < L; ++s) {
                explained = explained && traced.storage().offspring_get(h, s) == row[s];
                same = same && plain.storage().offspring_get(h, s) == row[s];
            }
        }
    }
    check(same && rng1 == rng2, name + ": reporting segments changes nothing");
    check(explained, name + ": segments explain the gamete");
}

// Crossovers follow a chromosome's own map.
static void test_maps() {
    auto spec = GenomeSpec::uniform_autosomes(2, 10, 0.0);
    spec.chromosomes[1].recomb_map = {{0, 4, 6, 10}, {0.0, 0.2, 0.0}};
    const ChromosomeRecombination rec{spec};
    std::mt19937_64 rng(2);
    std::map<SiteIndex, int> n;
    const int R = 40000;
    for (int k = 0; k < R; ++k) {
        for (auto bp : rec.breakpoints(0, rng)) n[bp] += 1000000;
        for (auto bp : rec.breakpoints(1, rng)) ++n[bp];
    }
    const double p = 1 - std::exp(-0.2);               // Poisson(0.4) over two gaps
    bool ok = n.size() == 2;
    for (auto [bp, k] : n) ok = ok && std::abs(k - R * p) < 5 * std::sqrt(R * p * (1 - p));
    check(ok && n.count(14) && n.count(15), "crossovers only in the hotspot of the second chromosome");
    spec.chromosomes[1].recomb_map.endpoints.back() = 9;
    check(rejected([&] { ChromosomeRecombination{spec}; }), "a map that does not fit");
}

static void test_driver_errors() {
    const auto spec = genome();
    AlleleTable table;
    using Pop = Population<DenseHaplotypes, NoMutation, ChromosomeRecombination, NeutralFitness>;
    Pop pop(6, spec.total_sites(), {}, ChromosomeRecombination{spec}, {}, table);
    check(rejected([&] { Simulation<Pop>(pop, 1).run(1); }), "sex chromosomes without sexes");
    for (std::size_t i = 0; i < 6; ++i) pop.individuals()[i].sex = i % 2 ? Sex::Male : Sex::Female;
    check(rejected([&] { Simulation<Pop>(pop, 1).run(5); }), "sex chromosomes with random mating");
    check(rejected([&] { pop.clone(0, 1); }) && !rejected([&] { pop.clone(0, 2); }), "clones keep their sex");
    Pop wrong(6, 10, {}, ChromosomeRecombination{spec}, {}, table);
    check(rejected([&] { Simulation<Pop>(wrong, 1).run(1); }), "wrong number of sites");

    const auto autosomes = GenomeSpec::uniform_autosomes(3, 5);
    Pop simple(6, 15, {}, ChromosomeRecombination{autosomes}, {}, table);
    check(!rejected([&] { Simulation<Pop>(simple, 1).run(3); }), "autosomes need no sexes");
}

static void test_copies() {
    const auto spec = genome();
    AlleleTable table;
    Population<DenseHaplotypes, NoMutation, ChromosomeRecombination, NeutralFitness>
        pop(3, spec.total_sites(), {}, ChromosomeRecombination{spec}, {}, table);
    for (std::size_t i = 0; i < 3; ++i) pop.individuals()[i].sex = i ? Sex::Male : Sex::Female;
    label_founders(pop, spec);
    std::vector<std::size_t> n;
    for (std::size_t c = 0; c < 4; ++c)
        n.push_back(ChromosomeCopies(pop.storage(), spec, c, pop.individuals()).num_haplotypes());
    check(n == std::vector<std::size_t>{6, 4, 2, 3}, "number of copies");
    const ChromosomeCopies y(pop.storage(), spec, kY, pop.individuals());
    check(y.source_haplotype(0) == 3 && y.source_haplotype(1) == 5 && y.get(1, 7) == 6, "copies of the Y");
    const SummaryStats s = compute_summary(y);
    check(s.num_haplotypes == 2 && s.num_sites == kSites && s.segregating_sites == kSites &&
          std::abs(s.pi - double(kSites)) < 1e-9, "statistics of the Y");
    check(compute_ld_decay(y, 5).size() == 4, "LD on the Y");
}

static void test_exports() {
    auto spec = GenomeSpec::uniform_autosomes(2, 2);
    spec.add_sex_chromosomes(2, 1).add_mitochondrial(1);      // 8 sites
    AlleleTable t;
    const AlleleID a = t.new_allele({0, 0.0, 0.5, ""});
    DenseHaplotypes g(2, 8);
    std::vector<Individual> who(2);
    who[0].sex = Sex::Female;
    who[1].sex = Sex::Male;
    for (auto [h, s] : std::vector<std::pair<std::size_t, SiteIndex>>{{1, 3}, {1, 5}, {2, 5}, {3, 6}, {0, 7}})
        g.hap_ptr(h)[s] = a;
    std::ostringstream vcf, ped, map;
    VCFOptions options;
    options.genome = spec;
    options.individuals = who;
    write_vcf(vcf, g, t, options);
    std::vector<std::string> found;
    std::istringstream lines(vcf.str());
    for (std::string line; std::getline(lines, line);) {
        if (line[0] == '#') continue;
        std::vector<std::string> f;
        std::istringstream is(line);
        for (std::string x; is >> x;) f.push_back(x);
        found.push_back(f[0] + ":" + f[1] + " " + f[9] + " " + f[10]);
    }
    check(found == std::vector<std::string>{"chr2:2 0|1 0|0", "chrX:2 0|1 1", "chrY:1 . 1", "chrM:1 1 0"},
          "VCF with haploid genotypes");
    check(vcf.str().find("##contig=<ID=chrX,length=2>") != std::string::npos, "VCF contigs");

    write_ped(ped, g, who, "F", spec);
    check(ped.str() == "F ind0 0 0 2 -9 1 1 1 1 1 1 1 2 1 1 1 2 0 0 2 2\n"
                       "F ind1 0 0 1 -9 1 1 1 1 1 1 1 1 1 1 2 2 2 2 1 1\n", "PED with single copies");
    write_map(map, spec);
    check(map.str() == "1\tsnp0\t0\t1\n1\tsnp1\t0\t2\n2\tsnp2\t0\t1\n2\tsnp3\t0\t2\n"
                       "X\tsnp4\t0\t1\nX\tsnp5\t0\t2\nY\tsnp6\t0\t1\nMT\tsnp7\t0\t1\n", "MAP with chromosomes");
    options.genome = GenomeSpec::uniform_autosomes(2, 3);
    check(rejected([&] { write_vcf(vcf, g, t, options); }), "export with the wrong number of sites");
}

int main() {
    test_driver<DenseHaplotypes>("dense");
    test_driver<SparseVariants>("sparse");
    test_mutations<DenseHaplotypes>("dense");
    test_mutations<SparseVariants>("sparse");
    test_drift();
    test_fitness<DenseHaplotypes>("dense");
    test_fitness<SparseVariants>("sparse");
    test_segments<DenseHaplotypes>("dense, chromosomes", ChromosomeRecombination{genome()});
    test_segments<SparseVariants>("sparse, chromosomes", ChromosomeRecombination{genome()});
    test_segments<DenseHaplotypes>("dense, multi-breakpoint", MultiBreakpoint{3.0});
    test_segments<SparseVariants>("sparse, multi-breakpoint", MultiBreakpoint{3.0});
    test_segments<DenseHaplotypes>("dense, single crossover", SingleCrossover{});
    test_segments<SparseVariants>("sparse, map", MappedCrossover{RecombinationMap::uniform(4 * kSites, 0.05)});
    test_maps();
    test_driver_errors();
    test_copies();
    test_exports();
    test_lineages();
    test_segregation();
    test_errors();
    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
