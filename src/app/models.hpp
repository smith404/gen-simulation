// =============================================================================
// models.hpp — Ready-made models for the gensim app, beyond what the settings
// of Engine can express: selfish genes, interactions between genes, learning,
// space, environments that the population changes, marks, gene networks, and
// a second species.
//
// Each model is a small simulation built from the library, with a handful of
// parameters, the numbers it reports in every sampled generation (its columns),
// the charts to draw from them and, where one is known, the course to expect in
// a large population.  Engine runs a model in place of its own simulation when
// the settings name one:
//
//   {"settings": {"model": "gene_drive", "N": 2000, "cost": 0.4, ...}}
//
// The page and the command line learn about the models from describe_models(),
// so a model added here appears in both.
//
// As with Engine, everything follows from the settings: repeating them gives
// the same results, whatever is sampled along the way.
// =============================================================================
#pragma once

#include "json.hpp"

#include "genetics/gensim.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>

namespace gensim::app {

struct ModelParam {
    std::string key, label;
    double value, min, max;
    bool whole = false;
};
struct ModelColumn {
    std::string key, label;      // the key names the column in exported tables
    std::string meaning;         // for those who read the table elsewhere
};
struct ModelChart {
    std::string title, text;
    std::vector<std::string> columns;
    double floor = std::numeric_limits<double>::quiet_NaN();     // of the axis, if fixed
    double ceiling = std::numeric_limits<double>::quiet_NaN();
};
struct ModelInfo {
    std::string id, theme, question, watch;
    double stop = 200;                       // generations that show the answer
    std::vector<ModelParam> params;          // after those of every model: N, replicates, seed
    std::vector<ModelColumn> columns;
    std::vector<ModelChart> charts;
    std::string genotypes;                   // what the exported genotypes hold
};

using Values = std::map<std::string, double>;

/// A model that is running: all its replicates.
class Model {
public:
    virtual ~Model() = default;
    /// One generation in every replicate.
    virtual void step() = 0;
    /// The columns, for one replicate.
    [[nodiscard]] virtual std::vector<double> measure(std::size_t replicate, Generation gen) const = 0;
    /// What to expect for each column in a large population; NaN where unknown.
    [[nodiscard]] virtual std::vector<double> expected() const = 0;
    [[nodiscard]] virtual const DenseHaplotypes& genotypes(std::size_t replicate) const = 0;
    [[nodiscard]] virtual const AlleleTable& alleles(std::size_t replicate) const = 0;
};

namespace model_detail {

inline constexpr double kNone = std::numeric_limits<double>::quiet_NaN();

/// Call f(0) … f(n − 1) on up to four threads.  The replicates share nothing,
/// so the results do not depend on the number of threads.
template <typename F>
void parallel(std::size_t n, F f) {
    const std::size_t threads = std::min<std::size_t>({n, 4, std::max(1u, std::thread::hardware_concurrency())});
    std::atomic<std::size_t> next{0};
    std::vector<std::exception_ptr> errors(std::max<std::size_t>(threads, 1));
    auto work = [&](std::size_t t) {
        try {
            for (std::size_t k; (k = next++) < n;) f(k);
        } catch (...) { errors[t] = std::current_exception(); }
    };
    std::vector<std::thread> pool;
    try {
        for (std::size_t t = 1; t < threads; ++t) pool.emplace_back(work, t);
    } catch (const std::system_error&) {}          // do with fewer threads
    work(0);
    for (auto& t : pool) t.join();
    for (auto& e : errors) if (e) std::rethrow_exception(e);
}

/// Give `allele` to a share of the copies at `site`, chosen at random.
inline void seed_allele(DenseHaplotypes& g, SiteIndex site, AlleleID allele, double share, std::mt19937_64& rng) {
    std::vector<std::size_t> order(g.num_haplotypes());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::shuffle(order.begin(), order.end(), rng);
    const auto copies = std::size_t(std::llround(std::clamp(share, 0.0, 1.0) * double(order.size())));
    for (std::size_t k = 0; k < copies; ++k) g.hap_ptr(order[k])[site] = allele;
}

[[nodiscard]] inline double frequency(const DenseHaplotypes& g, SiteIndex site, AlleleID allele) {
    std::size_t copies = 0;
    for (std::size_t h = 0; h < g.num_haplotypes(); ++h) copies += g.get(h, site) == allele;
    return g.num_haplotypes() ? double(copies) / double(g.num_haplotypes()) : 0.0;
}

template <typename Pop>
[[nodiscard]] double mean_fitness(const Pop& pop) {
    double sum = 0;
    for (std::size_t i = 0; i < pop.size(); ++i) sum += pop.fitness_policy()(pop.storage(), i, pop.alleles());
    return pop.size() ? sum / double(pop.size()) : 0.0;
}

/// Random numbers for measuring: apart from those of the simulation, so that
/// what is sampled does not change what happens.
[[nodiscard]] inline std::mt19937_64 measuring_rng(std::uint64_t seed, Generation gen) {
    return std::mt19937_64((seed + (std::uint64_t{1} << 44)) * 1000003 + gen);
}

/// The site that the models put their allele at, in a genome of kSites.
inline constexpr std::size_t kSites = 100;
inline constexpr SiteIndex kSite = 50;

// ── A gene that cheats in meiosis ───────────────────────────────────────────
struct MeioticDriveRep {
    using Rec = Driven<MultiBreakpoint>;
    using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, Rec, MultiplicativeFitness>;
    AlleleTable table;
    AlleleID driver;
    Pop pop;
    AdvancedSimulation<Pop> sim;

    static Rec rules(AlleleID driver, double share) {
        MeioticDrive drive;
        drive.add(kSite, driver, share);
        return Rec{{1.0}, drive};
    }
    MeioticDriveRep(const Values& v, std::uint64_t seed)
        : driver(table.new_allele({0, -v.at("cost"), v.at("dominance"), "driver"}))
        , pop(std::size_t(v.at("N")), kSites, BernoulliInfiniteAlleles{0.0}, rules(driver, v.at("share")),
              MultiplicativeFitness{}, table)
        , sim(pop, seed) {
        std::mt19937_64 rng(seed + 7);
        seed_allele(pop.storage(), kSite, driver, v.at("start"), rng);
    }
    void step() { sim.run(1); }
    [[nodiscard]] std::vector<double> measure(Generation) const {
        return {frequency(pop.storage(), kSite, driver), mean_fitness(pop)};
    }

    struct Theory {
        double p, share, s, h;
        explicit Theory(const Values& v) : p(v.at("start")), share(v.at("share")), s(-v.at("cost")), h(v.at("dominance")) {}
        void step() { p = driver_frequency_after(p, share, s, h); }
        [[nodiscard]] std::vector<double> values() const {
            const double q = 1 - p;
            return {p, p * p * std::max(1 + s, 0.0) + 2 * p * q * std::max(1 + h * s, 0.0) + q * q};
        }
    };
};

// ── A gene drive, and resistance to it ──────────────────────────────────────
struct GeneDriveRep {
    using Rec = Driven<MultiBreakpoint, GeneDrive>;
    using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, Rec, MultiplicativeFitness>;
    AlleleTable table;
    AlleleID drive, resistant;
    Pop pop;
    AdvancedSimulation<Pop> sim;

    static Rec rules(AlleleID drive, AlleleID resistant, const Values& v) {
        GeneDrive homing;
        homing.add(kSite, drive, resistant, v.at("cleavage"), v.at("resistance"));
        return Rec{{1.0}, homing};
    }
    GeneDriveRep(const Values& v, std::uint64_t seed)
        : drive(table.new_allele({0, -v.at("cost"), 0.5, "drive"}))
        , resistant(table.new_allele({0, 0.0, 0.5, "resistant"}))
        , pop(std::size_t(v.at("N")), kSites, BernoulliInfiniteAlleles{0.0}, rules(drive, resistant, v),
              MultiplicativeFitness{}, table)
        , sim(pop, seed) {
        std::mt19937_64 rng(seed + 7);
        seed_allele(pop.storage(), kSite, drive, v.at("start"), rng);
    }
    void step() { sim.run(1); }
    [[nodiscard]] std::vector<double> measure(Generation) const {
        return {frequency(pop.storage(), kSite, drive), frequency(pop.storage(), kSite, resistant), mean_fitness(pop)};
    }

    struct Theory {
        DriveFrequencies now;
        double cleavage, resistance, cost;
        explicit Theory(const Values& v)
            : now{v.at("start"), 0.0}, cleavage(v.at("cleavage")), resistance(v.at("resistance")), cost(v.at("cost")) {}
        void step() { now = gene_drive_after(now, cleavage, resistance, {-cost, 0.5}); }
        [[nodiscard]] std::vector<double> values() const { return {now.drive, now.resistant, kNone}; }
    };
};

// ── Two alleles that only pay together ──────────────────────────────────────
struct EpistasisRep {
    static constexpr SiteIndex kA = 25, kB = 75;
    using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, MultiBreakpoint, EpistaticFitness<>>;
    AlleleTable table;
    AlleleID a, b;
    Pop pop;
    AdvancedSimulation<Pop> sim;

    /// Crossovers per chromosome that make the two sites, half of it apart,
    /// recombine with probability r.
    static double crossovers(double r) { return r >= 0.499 ? 40.0 : -std::log(1 - 2 * r); }
    static EpistaticFitness<> fitness(AlleleID a, AlleleID b, double effect) {
        EpistaticFitness<> f;
        f.add(kA, a, kB, b, effect);
        return f;
    }
    EpistasisRep(const Values& v, std::uint64_t seed)
        : a(table.new_allele({0, -v.at("cost"), 0.5, "first"}))
        , b(table.new_allele({0, -v.at("cost"), 0.5, "second"}))
        , pop(std::size_t(v.at("N")), kSites, BernoulliInfiniteAlleles{0.0}, MultiBreakpoint{crossovers(v.at("recombination"))},
              fitness(a, b, v.at("effect")), table)
        , sim(pop, seed) {
        std::mt19937_64 rng(seed + 7);
        seed_allele(pop.storage(), kA, a, v.at("start"), rng);
        seed_allele(pop.storage(), kB, b, v.at("start"), rng);
    }
    void step() { sim.run(1); }
    [[nodiscard]] std::vector<double> measure(Generation) const {
        const TwoLocus x = two_locus_frequencies(pop.storage(), kA, a, kB, b);
        return {x.frequency_a(), x.frequency_b(), x.both, mean_fitness(pop)};
    }
    struct Theory {
        TwoLocus now;
        TwoLocusFitness w;
        double r;
        explicit Theory(const Values& v)
            : now(TwoLocus::independent(v.at("start"), v.at("start")))
            , w(two_locus_fitness(-v.at("cost"), 0.5, -v.at("cost"), 0.5, v.at("effect"))), r(v.at("recombination")) {}
        void step() { now = two_locus_after(now, w, r); }
        [[nodiscard]] std::vector<double> values() const { return {now.frequency_a(), now.frequency_b(), now.both, kNone}; }
    };
};

// ── An inversion ────────────────────────────────────────────────────────────
// Carriers of one inverted and one standard chromosome are the fittest, which
// keeps both.  Within the inversion the two do not recombine.
struct Heterokaryotype {
    SiteIndex site = 0;
    AlleleID allele = 0;
    double advantage = 0;
    [[nodiscard]] Fitness operator()(const DenseHaplotypes& g, std::size_t i, const AlleleTable&) const {
        return (g.get(2 * i, site) == allele) != (g.get(2 * i + 1, site) == allele) ? 1.0 + advantage : 1.0;
    }
};
struct InversionRep {
    static constexpr std::size_t kLength = 300;
    using Rec = WithRules<MultiBreakpoint, Inversions>;
    using Pop = Population<DenseHaplotypes, MappedMutation, Rec, Heterokaryotype>;
    AlleleTable table;
    AlleleID inverted;
    SiteIndex begin, end, marker;
    std::uint64_t seed;
    Pop pop;
    AdvancedSimulation<Pop> sim;

    static MappedMutation mutation(SiteIndex marker, double mu) {     // none at the marker: it says which arrangement
        MutationRateMap map;
        map.endpoints = {0, marker, marker + 1, kLength};
        map.rates = {mu, 0.0, mu};
        return MappedMutation{map};
    }
    static Rec rules(SiteIndex begin, SiteIndex end, SiteIndex marker, AlleleID inverted, double crossovers) {
        Inversions inversions;
        inversions.add(begin, end, marker, inverted);
        return Rec{{crossovers}, inversions};
    }
    InversionRep(const Values& v, std::uint64_t seed_)
        : inverted(table.new_allele({0, 0.0, 0.5, "inverted"}))
        , begin(SiteIndex(std::llround((1 - v.at("span")) / 2 * kLength)))
        , end(std::max<SiteIndex>(begin + 2, SiteIndex(std::llround((1 + v.at("span")) / 2 * kLength))))
        , marker((begin + end) / 2)
        , seed(seed_)
        , pop(std::size_t(v.at("N")), kLength, mutation(marker, v.at("mu")),
              rules(begin, end, marker, inverted, v.at("crossovers")), Heterokaryotype{marker, inverted, v.at("advantage")}, table)
        , sim(pop, seed_) {
        std::mt19937_64 rng(seed + 7);
        seed_allele(pop.storage(), marker, inverted, v.at("start"), rng);
    }
    void step() { sim.run(1); }
    /// Differences per site between an inverted and a standard chromosome,
    /// within the inversion and outside it, from random pairs.
    [[nodiscard]] std::vector<double> measure(Generation gen) const {
        const DenseHaplotypes& g = pop.storage();
        std::vector<std::size_t> inv, std_;
        for (std::size_t h = 0; h < g.num_haplotypes(); ++h) (g.get(h, marker) == inverted ? inv : std_).push_back(h);
        const double share = double(inv.size()) / double(g.num_haplotypes());
        if (inv.empty() || std_.empty()) return {share, kNone, kNone};
        std::mt19937_64 rng = measuring_rng(seed, gen);
        constexpr std::size_t kPairs = 200;
        double inside = 0, outside = 0;
        for (std::size_t k = 0; k < kPairs; ++k) {
            const AlleleID* a = g.hap_ptr(inv[rng() % inv.size()]);
            const AlleleID* b = g.hap_ptr(std_[rng() % std_.size()]);
            for (SiteIndex s = 0; s < kLength; ++s)
                if (s != marker && a[s] != b[s]) ++(s >= begin && s < end ? inside : outside);
        }
        const double in_sites = double(end - begin - 1), out_sites = double(kLength - (end - begin));
        return {share, inside / kPairs / in_sites, out_sites > 0 ? outside / kPairs / out_sites : kNone};
    }

    struct Theory {
        double p, a;
        explicit Theory(const Values& v) : p(v.at("start")), a(v.at("advantage")) {}
        void step() {
            const double q = 1 - p, mean = 1 + 2 * p * q * a;
            p = p * (p + q * (1 + a)) / mean;
        }
        [[nodiscard]] std::vector<double> values() const { return {p, kNone, kNone}; }
    };
};

// ── A learned habit and an allele that helps to learn it ────────────────────
struct CultureRep {
    using Rec = WithRules<MultiBreakpoint, Learning>;
    using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, Rec, CulturalFitness<>>;
    AlleleTable table;
    AlleleID apt;
    Pop pop;
    AdvancedSimulation<Pop> sim;

    static Rec rules(AlleleID apt, const Values& v) {
        Learning learning;
        learning.success = v.at("success");
        learning.predisposition = Learning::Predisposition{kSite, apt, 1.0};
        return Rec{{1.0}, learning};
    }
    static CulturalFitness<> fitness(const Values& v) {
        CulturalFitness<> f;
        f.benefit = v.at("benefit");
        return f;
    }
    CultureRep(const Values& v, std::uint64_t seed)
        : apt(table.new_allele({0, 0.0, 0.5, "apt"}))
        , pop(std::size_t(v.at("N")), kSites, BernoulliInfiniteAlleles{0.0}, rules(apt, v), fitness(v), table)
        , sim(pop, seed) {
        std::mt19937_64 rng(seed + 7);
        seed_allele(pop.storage(), kSite, apt, v.at("start"), rng);
        teach(pop.individuals(), 0, [](std::size_t) { return 1.0; });
    }
    void step() { sim.run(1); }
    [[nodiscard]] std::vector<double> measure(Generation) const {
        return {frequency(pop.storage(), kSite, apt), mean_learned(pop.individuals(), 0)};
    }
    struct Theory {
        explicit Theory(const Values&) {}
        void step() {}
        [[nodiscard]] std::vector<double> values() const { return {kNone, kNone}; }
    };
};

// ── A landscape without barriers ────────────────────────────────────────────
struct SpaceRep {
    using Rec = WithRules<MultiBreakpoint, Dispersal>;
    using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, Rec, NeutralFitness>;
    using Sim = AdvancedSimulation<Pop, FitnessProportionate, NearbyMating>;
    Landscape land;
    AlleleTable table;
    std::uint64_t seed;
    Pop pop;
    Sim sim;

    static Rec rules(const Landscape& land, double sigma) {
        Dispersal dispersal;
        dispersal.land = land;
        dispersal.sigma = sigma;
        return Rec{{1.0}, dispersal};
    }
    SpaceRep(const Values& v, std::uint64_t seed_)
        : land{v.at("length"), 1.0}
        , seed(seed_)
        , pop(std::size_t(v.at("N")), kSites, BernoulliInfiniteAlleles{v.at("mu")}, rules(land, v.at("sigma")), NeutralFitness{}, table)
        , sim(pop, seed_, {}, NearbyMating{land, v.at("radius")}) {
        std::mt19937_64 rng(seed + 7);
        scatter(pop.individuals(), land, rng);
        // Crowded individuals have fewer offspring, which keeps the population spread out.
        const LocalCompetition competition{land, 1.0, std::max(1.0, v.at("N") / v.at("length") * 2 / 3)};
        sim.events().on_pre_selection_mut = [competition](Generation, Pop& p) { compete(p, competition); };
    }
    void step() { sim.run(1); }
    [[nodiscard]] std::vector<double> measure(Generation gen) const {
        std::mt19937_64 rng = measuring_rng(seed, gen);
        const double far = std::max(land.width, 10.0) + 1;
        std::vector<double> out;
        for (const DistanceClass& c : differences_by_distance(pop.storage(), pop.individuals(), land, {2.0, 10.0, far}, 3000, rng))
            out.push_back(c.pairs ? c.differences : kNone);
        out.resize(3, kNone);
        return out;
    }
    struct Theory {
        explicit Theory(const Values&) {}
        void step() {}
        [[nodiscard]] std::vector<double> values() const { return {kNone, kNone, kNone}; }
    };
};

// ── An allele that uses up what makes it worth having ───────────────────────
struct NicheRep {
    using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, MultiBreakpoint, NicheFitness<>>;
    AlleleTable table;
    AlleleID user;
    std::shared_ptr<Environment> resource;
    Pop pop;
    AdvancedSimulation<Pop> sim;

    static NicheFitness<> fitness(std::shared_ptr<Environment> resource, AlleleID user, const Values& v) {
        NicheFitness<> f;
        f.environment = std::move(resource);
        f.site = kSite;
        f.allele = user;
        f.slope = v.at("slope");
        f.threshold = v.at("threshold");
        return f;
    }
    NicheRep(const Values& v, std::uint64_t seed)
        : user(table.new_allele({0, 0.0, 0.5, "user"}))
        , resource(std::make_shared<Environment>(Environment::demes(1, 1.0, 1.0, v.at("recovery"))))
        , pop(std::size_t(v.at("N")), kSites, BernoulliInfiniteAlleles{0.0}, MultiBreakpoint{1.0}, fitness(resource, user, v), table)
        , sim(pop, seed) {
        std::mt19937_64 rng(seed + 7);
        seed_allele(pop.storage(), kSite, user, v.at("start"), rng);
        construct_niche(sim, resource, copies_of(kSite, user), -v.at("use"));
    }
    void step() { sim.run(1); }
    [[nodiscard]] std::vector<double> measure(Generation) const {
        return {frequency(pop.storage(), kSite, user), resource->state[0]};
    }
    struct Theory {
        NicheState now;
        double slope, threshold, use, recovery;
        explicit Theory(const Values& v)
            : now{v.at("start"), 1.0}, slope(v.at("slope")), threshold(v.at("threshold")), use(v.at("use")), recovery(v.at("recovery")) {}
        void step() { now = niche_after(now, slope, threshold, 0.5, -use, 1.0, recovery); }
        [[nodiscard]] std::vector<double> values() const { return {now.frequency, now.environment}; }
    };
};

// ── Marks that are inherited for a few generations ──────────────────────────
struct MarksRep {
    static constexpr std::size_t kLength = 60, kMarked = 10;
    using Mut = Epimutation<DFEMutation>;
    using Pop = Population<DenseHaplotypes, Mut, MultiBreakpoint, NeutralFitness>;
    AlleleTable table;
    double optimum;
    Pop pop;
    AdvancedSimulation<Pop> sim;

    static Mut mutation(const Values& v) {
        Mut mut;
        mut.base = DFEMutation{v.at("mu"), FixedDFE{0.5}, 0.5};
        for (SiteIndex s = 0; s < kMarked; ++s) mut.sites.push_back(s);
        mut.rate = v.at("rate");
        mut.lifetime = std::size_t(v.at("lifetime"));
        mut.effect = 0.5;
        return mut;
    }
    MarksRep(const Values& v, std::uint64_t seed)
        : optimum(v.at("optimum"))
        , pop(std::size_t(v.at("N")), kLength, mutation(v), MultiBreakpoint{2.0}, NeutralFitness{}, table)
        , sim(pop, seed) {
        sim.set_trait_selection(AdditiveTraitModel{}, StabilizingTraitFitness{0, optimum, 1.0});
    }
    void step() { sim.run(1); }
    [[nodiscard]] std::vector<double> measure(Generation) const {
        const DenseHaplotypes& g = pop.storage();
        double marks = 0, mutations = 0;
        for (std::size_t h = 0; h < g.num_haplotypes(); ++h) {
            const AlleleID* row = g.hap_ptr(h);
            for (SiteIndex s = 0; s < kLength; ++s)
                if (row[s] != kRefAllele) (pop.mutation_policy().is_mark(row[s]) ? marks : mutations) += table[row[s]].sel_coeff;
        }
        const double n = double(g.num_individuals());
        return {(marks + mutations) / n, marks / n, mutations / n};
    }
    struct Theory {
        double optimum;
        explicit Theory(const Values& v) : optimum(v.at("optimum")) {}
        void step() {}
        [[nodiscard]] std::vector<double> values() const { return {optimum, kNone, kNone}; }
    };
};

// ── Genes that switch each other on and off ─────────────────────────────────
struct NetworkRep {
    using Pop = Population<DenseHaplotypes, DFEMutation, MultiBreakpoint, NeutralFitness>;
    RegulatoryNetwork network;
    AlleleTable table;
    std::uint64_t seed;
    Pop pop;
    AdvancedSimulation<Pop> sim;

    static RegulatoryNetwork of(const Values& v) {
        RegulatoryNetwork n;
        n.genes = std::size_t(v.at("genes"));
        return n;
    }
    NetworkRep(const Values& v, std::uint64_t seed_)
        : network(of(v))
        , seed(seed_)
        , pop(std::size_t(v.at("N")), network.num_sites(),
              DFEMutation{v.at("mutations") / double(network.num_sites()), NormalDFE{0.0, 1.0}, 0.5}, MultiBreakpoint{1.0},
              NeutralFitness{}, table)
        , sim(pop, seed_) {
        std::mt19937_64 rng(seed + 7);
        NetworkFitness fitness;
        fitness.optimum = found_network(pop, network, v.at("density"), rng);
        fitness.strength = v.at("strength");
        sim.set_trait_selection(network, fitness);
    }
    void step() { sim.run(1); }
    /// From up to 60 individuals, with 15 random changes each.
    [[nodiscard]] std::vector<double> measure(Generation gen) const {
        std::mt19937_64 rng = measuring_rng(seed, gen);
        const std::size_t n = std::min<std::size_t>(pop.size(), 60);
        double robust = 0, settled = 0;
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t i = n == pop.size() ? k : rng() % pop.size();
            const auto w = network.matrix(pop.storage(), pop.alleles(), i);
            if (!network.develop(w)) continue;
            settled += 1;
            robust += robustness(network, w, 15, rng);
        }
        return {settled > 0 ? robust / settled : kNone, n ? settled / double(n) : kNone};
    }
    struct Theory {
        explicit Theory(const Values&) {}
        void step() {}
        [[nodiscard]] std::vector<double> values() const { return {kNone, kNone}; }
    };
};

// ── A host and its parasite ─────────────────────────────────────────────────
struct HostParasiteRep {
    using Pop = Population<DenseHaplotypes, BernoulliFiniteAlleles, MultiBreakpoint, NeutralFitness>;
    using Sim = AdvancedSimulation<Pop>;
    AlleleTable host_table, parasite_table;
    Pop hosts, parasites;
    Sim host_sim, parasite_sim;
    std::unique_ptr<Coevolution<Sim, Sim>> both;

    static AlleleTable& two(AlleleTable& t) { t.ensure_permanent(2); return t; }
    static Interaction interaction(const Values& v) {
        Interaction how;
        how.host_sites = {0};
        how.parasite_sites = {0};
        how.virulence = v.at("virulence");
        how.benefit = v.at("benefit");
        return how;
    }
    HostParasiteRep(const Values& v, std::uint64_t seed)
        : hosts(std::size_t(v.at("N")), 1, BernoulliFiniteAlleles{v.at("mu"), 2}, MultiBreakpoint{0.0}, NeutralFitness{}, two(host_table))
        , parasites(std::size_t(v.at("N")), 1, BernoulliFiniteAlleles{v.at("mu"), 2}, MultiBreakpoint{0.0}, NeutralFitness{},
                    two(parasite_table))
        , host_sim(hosts, seed)
        , parasite_sim(parasites, seed + (std::uint64_t{1} << 43)) {
        std::mt19937_64 rng(seed + 7);
        seed_allele(hosts.storage(), 0, 1, v.at("host_start"), rng);
        seed_allele(parasites.storage(), 0, 1, v.at("parasite_start"), rng);
        both = std::make_unique<Coevolution<Sim, Sim>>(host_sim, parasite_sim, interaction(v));
        both->parasite_generations = Generation(v.at("parasite_generations"));
    }
    void step() { both->step(); }
    [[nodiscard]] std::vector<double> measure(Generation) const {
        const double h = frequency(hosts.storage(), 0, 1), p = frequency(parasites.storage(), 0, 1);
        return {h, p, both->infection_rate()};
    }
    struct Theory {
        CoevolutionState now;
        double virulence, benefit;
        bool known;                       // only with one generation of the parasites for each of the hosts
        explicit Theory(const Values& v)
            : now{v.at("host_start"), v.at("parasite_start")}, virulence(v.at("virulence")), benefit(v.at("benefit"))
            , known(v.at("parasite_generations") == 1) {}
        void step() { now = matching_allele_after(now, virulence, benefit); }
        [[nodiscard]] std::vector<double> values() const {
            return {known ? now.host : kNone, known ? now.parasite : kNone, kNone};
        }
    };
};

template <typename Rep>
[[nodiscard]] const DenseHaplotypes& genotypes_of(const Rep& r) { return r.pop.storage(); }
[[nodiscard]] inline const DenseHaplotypes& genotypes_of(const HostParasiteRep& r) { return r.hosts.storage(); }
template <typename Rep>
[[nodiscard]] const AlleleTable& alleles_of(const Rep& r) { return r.table; }
[[nodiscard]] inline const AlleleTable& alleles_of(const HostParasiteRep& r) { return r.host_table; }

/// The replicates of one kind of model.
template <typename Rep>
class ModelOf final : public Model {
public:
    ModelOf(const Values& v, std::size_t replicates, std::uint64_t seed) : theory_(v) {
        reps_.resize(replicates);
        // As in Engine: a sequence of random numbers for every replicate.
        parallel(replicates, [&](std::size_t r) { reps_[r] = std::make_unique<Rep>(v, seed * 1000 + r); });
    }
    void step() override {
        parallel(reps_.size(), [&](std::size_t r) { reps_[r]->step(); });
        theory_.step();
    }
    [[nodiscard]] std::vector<double> measure(std::size_t r, Generation gen) const override { return reps_.at(r)->measure(gen); }
    [[nodiscard]] std::vector<double> expected() const override { return theory_.values(); }
    [[nodiscard]] const DenseHaplotypes& genotypes(std::size_t r) const override { return genotypes_of(*reps_.at(r)); }
    [[nodiscard]] const AlleleTable& alleles(std::size_t r) const override { return alleles_of(*reps_.at(r)); }

private:
    std::vector<std::unique_ptr<Rep>> reps_;
    typename Rep::Theory theory_;
};

}  // namespace model_detail

struct ModelEntry {
    ModelInfo info;
    std::function<std::unique_ptr<Model>(const Values&, std::size_t, std::uint64_t)> make;
};

/// All models, in the order in which the page lists them.
inline const std::vector<ModelEntry>& models() {
    using namespace model_detail;
    const double none = kNone;
    auto entry = [](ModelInfo info, auto tag) {
        using Rep = typename decltype(tag)::type;
        return ModelEntry{std::move(info), [](const Values& v, std::size_t replicates, std::uint64_t seed) -> std::unique_ptr<Model> {
            return std::make_unique<ModelOf<Rep>>(v, replicates, seed);
        }};
    };
    static const std::vector<ModelEntry> all = {
        entry({"meiotic_drive", "Selfish genes", "Can a gene spread although it harms its carriers?",
               "A driver ends up in four fifths of the gametes of a carrier of one copy, instead of half. It spreads although "
               "two copies cost most of the fitness, and settles where its advantage in meiosis and its cost balance: the "
               "dashed line. Mean fitness falls as it spreads.",
               150,
               {{"share", "Driver’s share of a carrier’s gametes (0.5–1)", 0.8, 0.5, 1},
                {"cost", "Fitness lost with two copies (0–1)", 0.8, 0, 1},
                {"dominance", "Share of that cost with one copy (0–1)", 0, 0, 1},
                {"start", "Starting frequency (0–1)", 0.01, 0, 1}},
               {{"driver", "Driver", "Frequency of the driving allele"},
                {"mean_fitness", "Mean fitness", "Mean fitness of the individuals, relative to those without the driver"}},
               {{"Driver frequency", "Share of all copies of the gene that are the driver.", {"driver"}, 0, 1},
                {"Mean fitness", "What the driver costs the population.", {"mean_fitness"}, none, none}},
               "One chromosome of 100 sites; the driver is the variant at site 51."},
              std::type_identity<MeioticDriveRep>{}),
        entry({"gene_drive", "Selfish genes", "How does a gene drive spread, and what stops it?",
               "In carriers of one copy the drive cuts the other chromosome and copies itself onto it, as a CRISPR homing "
               "drive does. It spreads fast although it is costly. A fifth of the cuts are repaired wrongly and leave an "
               "allele that the drive cannot cut: this resistance takes over once the drive is common.",
               80,
               {{"cleavage", "Share of the other copies that are cut (0–1)", 0.9, 0, 1},
                {"resistance", "Share of the cuts that end as resistance (0–1)", 0.2, 0, 1},
                {"cost", "Fitness lost with two copies of the drive (0–1)", 0.4, 0, 1},
                {"start", "Starting frequency of the drive (0–1)", 0.05, 0, 1}},
               {{"drive", "Drive", "Frequency of the drive allele"},
                {"resistant", "Resistant", "Frequency of the allele that the drive cannot cut"},
                {"mean_fitness", "Mean fitness", "Mean fitness of the individuals, relative to those without the drive"}},
               {{"Drive and resistance", "Shares of all copies of the gene. The rest is the original allele.", {"drive", "resistant"}, 0, 1},
                {"Mean fitness", "What the drive costs the population while it is common.", {"mean_fitness"}, none, none}},
               "One chromosome of 100 sites; the drive and the resistant allele are variants at site 51."},
              std::type_identity<GeneDriveRep>{}),
        entry({"inversion", "Selfish genes", "How does an inversion keep a block of genes together?",
               "A third of the chromosome is inverted in some copies. Carriers of one inverted and one standard copy are the "
               "fittest, so both stay, and within the inversion the two never recombine. There they collect different "
               "mutations and drift apart without limit, while outside it they stay as alike as any two chromosomes.",
               3000,
               {{"span", "Share of the chromosome inverted (0–1)", 0.33, 0.02, 1},
                {"advantage", "Advantage of one copy of each (0–1)", 0.1, 0, 1},
                {"mu", "Mutation rate per site", 2e-5, 0, 0.01},
                {"crossovers", "Crossovers per chromosome", 2, 0, 50},
                {"start", "Starting frequency of the inversion (0–1)", 0.5, 0, 1}},
               {{"inverted", "Inverted", "Frequency of the inverted arrangement"},
                {"differences_inside", "Within the inversion", "Differences per site between an inverted and a standard chromosome, within the inverted stretch"},
                {"differences_outside", "Outside it", "Differences per site between an inverted and a standard chromosome, outside the inverted stretch"}},
               {{"Differences between the two arrangements", "Per site, between an inverted and a standard chromosome.",
                 {"differences_inside", "differences_outside"}, 0, none},
                {"Inverted chromosomes", "Share of all chromosomes that carry the inversion.", {"inverted"}, 0, 1}},
               "One chromosome of 300 sites. Inverted copies carry a marker variant in the middle of the inverted stretch."},
              std::type_identity<InversionRep>{}),
        entry({"epistasis", "Selection", "Can two mutations spread that only pay together?",
               "Each of two alleles costs fitness alone, and carriers of both are twice as fit. While the alleles are rare, "
               "hardly anybody carries both, so selection removes them: the dashed line. Chance can still take a replicate "
               "across. Start them at 0.15 and both spread; let them recombine less and they stay together more easily.",
               150,
               {{"cost", "Fitness lost with two copies of one alone (0–1)", 0.3, 0, 1},
                {"effect", "Advantage of carrying both", 1, -1, 10},
                {"start", "Starting frequency of each (0–1)", 0.05, 0, 1},
                {"recombination", "Chance that the two recombine (0–0.5)", 0.5, 0, 0.5}},
               {{"first", "First allele", "Frequency of the first allele"},
                {"second", "Second allele", "Frequency of the second allele"},
                {"together", "Chromosomes with both", "Share of the chromosomes that carry both alleles"},
                {"mean_fitness", "Mean fitness", "Mean fitness of the individuals, relative to those with neither allele"}},
               {{"The two alleles", "Share of all copies. Dashed: what to expect in a large population.", {"first", "second"}, 0, 1},
                {"Chromosomes with both", "Share of the chromosomes that carry the two together.", {"together"}, 0, 1},
                {"Mean fitness", "Relative to individuals with neither allele.", {"mean_fitness"}, none, none}},
               "One chromosome of 100 sites; the two alleles are the variants at sites 26 and 76."},
              std::type_identity<EpistasisRep>{}),
        entry({"culture", "Beyond the genes", "Can a learned habit change which genes spread?",
               "Everybody starts with a useful habit, which children learn from a parent. Three in ten fail to learn it, "
               "unless they carry an allele that makes learning certain. The allele does nothing else, but it spreads "
               "because the habit pays, and the habit stays because of the allele. Lower the advantage to 0: both fade.",
               60,
               {{"success", "Share who learn it without the allele (0–1)", 0.7, 0, 1},
                {"benefit", "Advantage of having the habit", 0.5, 0, 10},
                {"start", "Starting frequency of the allele (0–1)", 0.2, 0, 1}},
               {{"allele", "Allele that helps to learn", "Frequency of the allele whose carriers always learn the habit"},
                {"habit", "Individuals with the habit", "Share of the individuals that have the learned habit"}},
               {{"The allele and the habit", "The allele as a share of all copies, the habit as a share of all individuals.", {"allele", "habit"}, 0, 1}},
               "One chromosome of 100 sites; the allele that helps to learn is the variant at site 51. The habit is not in the genotypes."},
              std::type_identity<CultureRep>{}),
        entry({"marks", "Beyond the genes", "Can inherited marks help when the environment changes?",
               "The best value of a trait is 3, and everybody starts at 0. Marks on the DNA arise two hundred times as often "
               "as mutations and have the same effect, but are removed after eight generations. They bring the trait most "
               "of the way within a few generations; over hundreds, mutations take their place.",
               400,
               {{"rate", "Marks per site and generation", 0.01, 0, 0.5},
                {"lifetime", "Generations until a mark is removed", 8, 1, 200, true},
                {"mu", "Mutation rate per site", 5e-5, 0, 0.01},
                {"optimum", "Best trait value", 3, -10, 10}},
               {{"trait", "Trait", "Mean trait value: the sum of the effects of marks and mutations"},
                {"trait_by_marks", "By marks", "Part of the mean trait value that is due to marks"},
                {"trait_by_mutations", "By mutations", "Part of the mean trait value that is due to mutations"}},
               {{"The trait, and what it is made of", "Mean over the individuals. The dashed line is the best value.",
                 {"trait", "trait_by_marks", "trait_by_mutations"}, none, none}},
               "One chromosome of 60 sites, of which the first ten can be marked. Marks are exported as variants like mutations."},
              std::type_identity<MarksRep>{}),
        entry({"niche", "Populations that shape their world", "What if a gene uses up what makes it useful?",
               "Carriers of an allele do well while a resource is plentiful, and every copy uses some of it up. The resource "
               "comes back slowly. So the allele spreads past the frequency it can sustain, the resource collapses, the "
               "allele falls back, and both swing around their balance before they settle.",
               150,
               {{"use", "Resource used by each copy, per individual", 0.05, 0, 1},
                {"recovery", "Share of the missing resource that returns per generation (0–1)", 0.1, 0, 1},
                {"slope", "Advantage per unit of resource above the threshold", 1, 0, 10},
                {"threshold", "Resource at which the allele neither helps nor harms", 0.5, 0, 1},
                {"start", "Starting frequency (0–1)", 0.05, 0, 1}},
               {{"allele", "Allele", "Frequency of the allele that uses the resource"},
                {"resource", "Resource", "Amount of the resource; it is 1 where nobody uses it"}},
               {{"The allele and its resource", "The allele as a share of all copies; the resource is 1 when unused.", {"allele", "resource"}, 0, none}},
               "One chromosome of 100 sites; the allele is the variant at site 51."},
              std::type_identity<NicheRep>{}),
        entry({"space", "Populations that shape their world", "Do neighbours become alike without any barrier?",
               "The individuals live along a strip of land, 40 long. Offspring settle close to their mother, and mates live "
               "within 1 of each other. Nothing divides the population, and still those who live close together come to "
               "differ at fewer sites than those far apart.",
               1500,
               {{"length", "Length of the strip", 40, 5, 200},
                {"sigma", "How far offspring settle from their mother (SD)", 0.3, 0.01, 20},
                {"radius", "How far apart mates live at most", 1, 0.1, 20},
                {"mu", "Mutation rate per site", 2e-5, 0, 0.01}},
               {{"differences_near", "Up to 2 apart", "Mean number of sites, of 100, at which two chromosomes differ that are from individuals up to 2 apart"},
                {"differences_mid", "2 to 10 apart", "The same for individuals 2 to 10 apart"},
                {"differences_far", "Further apart", "The same for individuals more than 10 apart"}},
               {{"Genetic differences by distance", "Sites, of 100, at which two chromosomes differ, by how far apart their carriers live.",
                 {"differences_near", "differences_mid", "differences_far"}, 0, none}},
               "One chromosome of 100 sites. The places of the individuals are not in the genotypes."},
              std::type_identity<SpaceRep>{}),
        entry({"networks", "Development", "Do gene networks become robust to mutation?",
               "Eight genes switch each other on and off; what their levels settle at is the phenotype. Selection keeps that "
               "phenotype as it is. Nothing selects for robustness itself, yet the share of random changes to the network "
               "that leave the phenotype untouched rises: networks that break easily have fewer surviving offspring.",
               400,
               {{"genes", "Genes in the network", 8, 3, 12, true},
                {"mutations", "Mutations per gamete", 0.1, 0, 2},
                {"density", "Share of the possible connections at the start (0–1)", 0.75, 0.1, 1},
                {"strength", "Width of selection on the phenotype", 0.1, 0.001, 10}},
               {{"robustness", "Robustness", "Share of random changes of one connection that leave the phenotype as it is, in up to 60 individuals"},
                {"settled", "Networks that settle", "Share of the individuals whose network reaches stable levels"}},
               {{"Robustness to mutation", "Share of random changes of one connection that leave the phenotype as it is.", {"robustness"}, 0, 1},
                {"Networks that settle", "Share of the individuals whose gene levels come to rest. The others do not survive.", {"settled"}, 0, 1}},
               "One site for every connection of the network; a variant is a changed connection."},
              std::type_identity<NetworkRep>{}),
        entry({"host_parasite", "Other species", "Why do a host and its parasite never settle?",
               "A parasite infects a host whose allele it matches. The commonest host type is then the worst off and becomes "
               "rare, the parasites follow it down, and the other type has its turn. Both go round in cycles, the parasite "
               "a quarter of a turn behind. In populations of this size the swings grow until a type is lost.",
               300,
               {{"virulence", "Fitness an infected host loses (0–1)", 0.5, 0, 1},
                {"benefit", "Fitness a parasite loses on a host it cannot infect (0–1)", 0.5, 0, 1},
                {"parasite_generations", "Parasite generations per host generation", 1, 1, 20, true},
                {"mu", "Mutation rate between the two types", 1e-3, 0, 0.1},
                {"host_start", "Starting share of the second host type (0–1)", 0.6, 0, 1},
                {"parasite_start", "Starting share of the matching parasite (0–1)", 0.3, 0, 1}},
               {{"host", "Host type", "Frequency of the second allele among the hosts"},
                {"parasite", "Matching parasite", "Frequency of the allele that matches it among the parasites"},
                {"infected", "Infections", "Chance that a random parasite infects a random host"}},
               {{"Host type", "Share of the hosts that are of the second type. The dashed line leaves out chance and mutation.", {"host"}, 0, 1},
                {"Matching parasite", "Share of the parasites that can infect that type.", {"parasite"}, 0, 1},
                {"Infections", "Chance that a random parasite can infect a random host.", {"infected"}, 0, 1}},
               "The hosts: one site with two alleles. The parasites are not exported."},
              std::type_identity<HostParasiteRep>{}),
    };
    return all;
}

[[nodiscard]] inline const ModelEntry* find_model(const std::string& id) {
    for (const ModelEntry& m : models()) if (m.info.id == id) return &m;
    return nullptr;
}

/// The parameters of every model, before its own.
inline const std::vector<ModelParam>& common_model_params() {
    static const std::vector<ModelParam> p = {
        {"N", "Individuals", 2000, 10, 20000, true},
        {"replicates", "Replicates", 5, 1, 50, true},
        {"seed", "Random seed", 1, 0, 1e9, true},
    };
    return p;
}
/// Where a model starts with another number of individuals than most.
[[nodiscard]] inline double default_size(const std::string& id) {
    static const std::map<std::string, double> sizes = {{"inversion", 500}, {"marks", 400}, {"niche", 5000},
                                                        {"space", 600}, {"networks", 300}};
    const auto it = sizes.find(id);
    return it == sizes.end() ? 2000 : it->second;
}

/// The values of a model's parameters from settings, with the defaults for
/// those left out.  Throws std::invalid_argument, starting with the name of the
/// setting, for one that is unknown or out of range.
[[nodiscard]] inline Values model_values(const ModelEntry& model, const Json& settings) {
    std::vector<ModelParam> params = common_model_params();
    params[0].value = default_size(model.info.id);
    params.insert(params.end(), model.info.params.begin(), model.info.params.end());
    Values v;
    for (const ModelParam& p : params) v[p.key] = p.value;
    for (const auto& [key, value] : settings.object("settings")) {
        if (key == "model") continue;
        const auto p = std::find_if(params.begin(), params.end(), [&](const ModelParam& x) { return x.key == key; });
        if (p == params.end()) throw std::invalid_argument(key + " is not a setting of this model");
        const double x = value.number(key.c_str());
        if (!(x >= p->min && x <= p->max) || (p->whole && x != std::floor(x))) {
            std::ostringstream range;
            range << key << " must be " << (p->whole ? "a whole number " : "") << "from " << p->min << " to " << p->max;
            throw std::invalid_argument(range.str());
        }
        v[key] = x;
    }
    if (v.at("N") * v.at("replicates") > 200000)
        throw std::invalid_argument("N times the number of replicates must not exceed 200,000");
    return v;
}

/// For the page and the command line: what the models are, what they take and
/// what they report.
[[nodiscard]] inline Json describe_models() {
    auto number = [](double x) { return std::isnan(x) ? Json{} : Json(x); };
    Json::Array out;
    for (const ModelEntry& m : models()) {
        const ModelInfo& i = m.info;
        Json::Array params, columns, charts;
        std::vector<ModelParam> all = common_model_params();
        all[0].value = default_size(i.id);
        all.insert(all.end(), i.params.begin(), i.params.end());
        for (const ModelParam& p : all)
            params.push_back(Json::Object{{"key", p.key}, {"label", p.label}, {"value", p.value}, {"min", p.min},
                                          {"max", p.max}, {"whole", p.whole}});
        for (const ModelColumn& c : i.columns)
            columns.push_back(Json::Object{{"key", c.key}, {"label", c.label}, {"meaning", c.meaning}});
        for (const ModelChart& c : i.charts) {
            Json::Array keys;
            for (const std::string& k : c.columns) keys.emplace_back(k);
            charts.push_back(Json::Object{{"title", c.title}, {"text", c.text}, {"columns", keys},
                                          {"floor", number(c.floor)}, {"ceiling", number(c.ceiling)}});
        }
        out.push_back(Json::Object{{"id", i.id}, {"theme", i.theme}, {"question", i.question}, {"watch", i.watch},
                                   {"stop", i.stop}, {"params", params}, {"columns", columns}, {"charts", charts},
                                   {"genotypes", i.genotypes}});
    }
    return out;
}

}  // namespace gensim::app
