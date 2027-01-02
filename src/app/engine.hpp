// =============================================================================
// engine.hpp — Simulations configured at run time, for the gensim app.
//
// The library fixes its models at compile time.  Engine picks a set of policies
// that can be adjusted while running, and adds replicates, demes with
// migration, events, statistics for display, and theoretical expectations.
//
// Everything follows from the settings and the events with their generations:
// repeating them gives the same results, whatever is sampled along the way.
// =============================================================================
#pragma once

#include "json.hpp"
#include "models.hpp"
#include "zip.hpp"

#include "genetics/gensim.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace gensim::app {

// ── Settings ────────────────────────────────────────────────────────────────
struct Settings {
    // Fixed once the simulation has started
    double sites      = 1000;
    double chromosomes = 1;      // of equal length, sharing the sites
    double replicates = 5;
    double demes      = 1;
    double seed       = 1;
    double init_sites = 0;       // sites that start with two neutral alleles
    double init_freq  = 0.5;
    double large      = 0;       // 1: ten times the size, on several processor cores
    double sex_chromosomes = 0;  // 1: the last two chromosomes are an X and a Y
    double hotspots   = 0;       // evenly spaced places where crossovers gather
    double sex_locus  = 0;       // 1: the last chromosome has a site that makes its carriers male

    // Adjustable while running
    double arrest           = 0;      // with sex_locus: share of that chromosome, around the site, without crossovers in males
    double N                = 200;    // total individuals, over all demes
    double mu               = 1e-5;   // per site and generation
    double crossovers       = 1;      // per genome and generation
    double frac_deleterious = 0;      // share of new mutations
    double mean_deleterious = 0.02;   // mean |s|, exponentially distributed
    double frac_beneficial  = 0;
    double mean_beneficial  = 0.02;
    double dominance        = 0.5;    // of new mutations
    double selfing_rate     = 0.5;    // with mating == "selfing"
    double migration        = 0.01;   // chance that an offspring is an immigrant
    double effect_sd        = 0.5;    // of new mutations on the trait, with fitness == "trait"
    double optimum          = 0;      // of the trait
    double width            = 5;      // how far from it fitness falls to 61%
    double env_sd           = 0;      // of the environment's effect on the trait
    double hotspot_share    = 0.9;    // of the crossovers, with hotspots
    double breeding_share   = 0.2;    // the best, with selection == "truncation"
    double tournament_size  = 3;      // with selection == "tournament"
    double survival         = 0;      // chance to live on into the next generation: see life_history.hpp
    std::string mating    = "random";
    std::string fitness   = "multiplicative";
    std::string selection = "proportional";       // how fitness decides who breeds
    std::string migration_pattern = "island";     // where migrants come from

    /// Settings with a fixed set of values.  All can change while running.
    struct Choice {
        const char* name;
        std::string Settings::* member;
        std::vector<const char*> options;
    };
    static const std::vector<Choice>& choices() {
        static const std::vector<Choice> c = {
            {"mating",  &Settings::mating,  {"random", "sexual", "selfing", "monogamous", "clonal"}},
            // A trait is the sum of allele effects: fitness is highest at the optimum,
            // rises with the trait, or rises with the distance from the optimum.
            {"fitness", &Settings::fitness, {"multiplicative", "additive", "trait", "trait_directional",
                                             "trait_disruptive"}},
            {"selection", &Settings::selection, {"proportional", "truncation", "tournament"}},
            // Migrants come from any other deme, or from a neighbour in a row of demes.
            {"migration_pattern", &Settings::migration_pattern, {"island", "stepping"}},
        };
        return c;
    }

    struct Field {
        const char* name;
        double Settings::* member;
        double min, max;
        bool whole, live;
    };
    static const std::vector<Field>& fields() {
        static const std::vector<Field> f = {
            {"sites",            &Settings::sites,            1, 20000, true,  false},
            {"chromosomes",      &Settings::chromosomes,      1, 50,    true,  false},
            {"replicates",       &Settings::replicates,       1, 50,    true,  false},
            {"demes",            &Settings::demes,            1, 10,    true,  false},
            {"seed",             &Settings::seed,             0, 1e9,   true,  false},
            {"init_sites",       &Settings::init_sites,       0, 20000, true,  false},
            {"init_freq",        &Settings::init_freq,        0, 1,     false, false},
            {"large",            &Settings::large,            0, 1,     true,  false},
            {"sex_chromosomes",  &Settings::sex_chromosomes,  0, 1,     true,  false},
            {"hotspots",         &Settings::hotspots,         0, 50,    true,  false},
            {"sex_locus",        &Settings::sex_locus,        0, 1,     true,  false},
            {"arrest",           &Settings::arrest,           0, 1,     false, true},
            {"N",                &Settings::N,                2, 10000, true,  true},
            {"mu",               &Settings::mu,               0, 0.01,  false, true},
            {"crossovers",       &Settings::crossovers,       0, 50,    false, true},
            {"frac_deleterious", &Settings::frac_deleterious, 0, 1,     false, true},
            {"mean_deleterious", &Settings::mean_deleterious, 0, 1,     false, true},
            {"frac_beneficial",  &Settings::frac_beneficial,  0, 1,     false, true},
            {"mean_beneficial",  &Settings::mean_beneficial,  0, 1,     false, true},
            {"dominance",        &Settings::dominance,        0, 1,     false, true},
            {"selfing_rate",     &Settings::selfing_rate,     0, 1,     false, true},
            {"migration",        &Settings::migration,        0, 1,     false, true},
            {"effect_sd",        &Settings::effect_sd,        0, 10,    false, true},
            {"optimum",          &Settings::optimum,      -1000, 1000,  false, true},
            {"width",            &Settings::width,         0.01, 1000,  false, true},
            {"env_sd",           &Settings::env_sd,           0, 100,   false, true},
            {"hotspot_share",    &Settings::hotspot_share,    0, 1,     false, true},
            {"breeding_share",   &Settings::breeding_share,   0.01, 1,  false, true},
            {"tournament_size",  &Settings::tournament_size,  2, 50,    true,  true},
            {"survival",         &Settings::survival,         0, 0.95,  false, true},
        };
        return f;
    }

    // Limits that keep memory use in bounds
    static constexpr double kMaxCells      = 1e7;   // N × sites × replicates; 16 bytes each
    static constexpr double kMaxCellsLarge = 1e8;   // with `large`: 1.6 GB
    static constexpr double kMaxMutations = 20000;  // new ones per generation, all replicates

    /// Apply the given values.  `live`: only those adjustable while running.
    void assign(const Json& values, bool live) {
        Settings next = *this;
        for (const auto& [key, value] : values.object("settings")) {
            const Choice* choice = nullptr;
            for (const auto& c : choices()) if (key == c.name) choice = &c;
            if (choice) {
                next.*(choice->member) = value.string(key);
                continue;
            }
            const Field* field = nullptr;
            for (const auto& f : fields()) if (key == f.name) field = &f;
            if (!field) throw std::invalid_argument("Unknown setting: " + key);
            if (live && !field->live)
                throw std::invalid_argument(key + " can only be changed by restarting");
            next.*(field->member) = value.number(key);
        }
        // sel_coeff means something else for a trait.
        if (live && next.on_trait() != on_trait())
            throw std::invalid_argument("fitness can only be changed to or from a trait by restarting");
        next.check();
        *this = next;
    }

    void check() const {
        for (const auto& f : fields()) {
            const double x = this->*(f.member);
            if (!(x >= f.min && x <= f.max) || (f.whole && x != std::floor(x))) {
                char range[80];
                std::snprintf(range, sizeof range, " must be %s from %g to %g",
                              f.whole ? "a whole number" : "a number", f.min, f.max);
                throw std::invalid_argument(std::string(f.name) + range);
            }
        }
        for (const auto& c : choices()) {
            const std::string& v = this->*(c.member);
            if (std::none_of(c.options.begin(), c.options.end(), [&](auto o) { return v == o; }))
                throw std::invalid_argument(std::string("Unknown ") + c.name + ": " + v);
        }
        if (init_sites > sites) throw std::invalid_argument("init_sites cannot exceed sites");
        if (chromosomes > sites) throw std::invalid_argument("chromosomes cannot exceed sites");
        if (hotspots >= sites) throw std::invalid_argument("hotspots must be fewer than sites");
        if (sex_chromosomes && chromosomes < 3)
            throw std::invalid_argument("sex_chromosomes needs at least 3 chromosomes: the last two are the X and the Y");
        if (sex_chromosomes && mating != "sexual" && mating != "monogamous")
            throw std::invalid_argument("sex_chromosomes needs two sexes: mating must be sexual or monogamous");
        if (sex_locus && sex_chromosomes)
            throw std::invalid_argument("sex_locus cannot be combined with an X and a Y: choose one kind of sex chromosomes");
        if (sex_locus && mating != "sexual" && mating != "monogamous")
            throw std::invalid_argument("sex_locus needs two sexes: mating must be sexual or monogamous");
        if (sex_locus && survival > 0)
            throw std::invalid_argument("survival cannot be combined with sex_locus: sex is there decided at birth");
        if (sex_locus && sites < 3 * chromosomes)
            throw std::invalid_argument("sex_locus needs at least 3 sites per chromosome");
        if (frac_deleterious + frac_beneficial > 1 + 1e-12)
            throw std::invalid_argument("frac_deleterious and frac_beneficial cannot add up to more than 1");
        check_size(N);
    }

    /// Is this a possible population size?  Also used for size-changing events.
    void check_size(double size) const {
        if (!(size >= 2 * demes))
            throw std::invalid_argument("The population needs at least 2 individuals per deme");
        if (size * sites * replicates > (large ? kMaxCellsLarge : kMaxCells))
            throw std::invalid_argument(large
                ? "Too large: individuals × sites × replicates must not exceed 100 million"
                : "Too large: individuals × sites × replicates must not exceed 10 million, "
                  "or 100 million with the setting for large populations");
        if (2 * size * sites * replicates * mu > kMaxMutations)
            throw std::invalid_argument("Too many mutations: 2 × individuals × sites × replicates × mu "
                                        "must not exceed 20,000 per generation");
    }

    [[nodiscard]] Json json() const {
        Json::Object o;
        for (const auto& f : fields()) o[f.name] = this->*(f.member);
        for (const auto& c : choices()) o[c.name] = this->*(c.member);
        return o;
    }

    /// Is fitness determined by a quantitative trait, the sum of allele effects?
    [[nodiscard]] bool on_trait() const { return fitness.rfind("trait", 0) == 0; }

    [[nodiscard]] DFEMutation mutation() const {
        if (on_trait()) {
            if (effect_sd == 0) return DFEMutation{mu, FixedDFE{0.0}, 0.5};
            return DFEMutation{mu, NormalDFE{0.0, effect_sd}, 0.5};
        }
        MixtureDFE mix;
        auto add = [&](double weight, double mean_s) {
            if (weight <= 0) return;
            if (mean_s == 0) mix.components.push_back({weight, FixedDFE{0.0}});
            else             mix.components.push_back({weight, ExponentialDFE{mean_s}});
        };
        add(std::max(0.0, 1 - frac_deleterious - frac_beneficial), 0);
        add(frac_deleterious, -mean_deleterious);
        add(frac_beneficial, mean_beneficial);
        return DFEMutation{mu, mix, dominance};
    }
    [[nodiscard]] bool selects() const {
        return on_trait() || (frac_deleterious > 0 && mean_deleterious > 0) ||
               (frac_beneficial > 0 && mean_beneficial > 0);
    }
};

/// First site of chromosome c, of K, in a genome of L sites.
inline std::size_t chromosome_begin(std::size_t c, std::size_t L, std::size_t K) { return c * L / K; }

// ── Policies that can change while running ──────────────────────────────────

/// Hotspot h of H: the gap before this site.  They divide the genome evenly.
inline std::size_t hotspot_site(std::size_t h, std::size_t L, std::size_t H) {
    return std::clamp<std::size_t>((h + 1) * L / (H + 1), 1, L - 1);
}

/// Which copies of the chromosomes exist.  With sex chromosomes, the last two
/// chromosomes are the X and the Y, and individual i is male if i is odd: he has
/// his X in haplotype 2i and his Y in 2i + 1.  Females have two X.  Copies that
/// do not exist hold the reference allele everywhere.
///
/// Or, with sex_locus, the last chromosome is a pair that is only becoming an
/// X and a Y: everybody has two copies of it, and one site, in its middle,
/// decides the sex.  Males carry the allele `male` there on the haplotype from
/// their father, which makes that copy a Y; all other copies are X.  Fathers
/// pass it to half of their offspring: sex is inherited.
struct Karyotype {
    std::size_t sites = 0, x = 0, y = 0;       // X: sites [x, y), Y: [y, sites)
    std::size_t pair = 0, sdr = 0;             // with sex_locus: the pair is [pair, sites), the deciding site is sdr
    AlleleID male = kRefAllele;                // the allele there that makes a male

    Karyotype() = default;
    explicit Karyotype(const Settings& s)
        : sites(std::size_t(s.sites)), x(sites), y(sites), pair(sites), sdr(sites)
    {
        if (s.sex_locus) {
            pair = chromosome_begin(std::size_t(s.chromosomes) - 1, sites, std::size_t(s.chromosomes));
            sdr  = (pair + sites) / 2;
        }
        if (!s.sex_chromosomes) return;
        const auto K = std::size_t(s.chromosomes);
        x = chromosome_begin(K - 2, sites, K);
        y = chromosome_begin(K - 1, sites, K);
    }
    [[nodiscard]] bool sexed() const { return x < sites; }
    [[nodiscard]] bool young() const { return sdr < sites; }
    /// Is haplotype `hap` a Y of the young pair?
    [[nodiscard]] bool is_y(const DenseHaplotypes& g, std::size_t hap) const {
        return hap % 2 == 1 && g.hap_ptr(hap)[sdr] == male;
    }
    /// The sites [first, second) around the deciding site without crossovers
    /// in males, for a share `arrest` of the pair.
    [[nodiscard]] std::pair<std::size_t, std::size_t> arrested(double arrest) const {
        const auto half = std::size_t(std::ceil(arrest * double(sites - pair) / 2));
        return {sdr - std::min(half, sdr - pair), std::min(sites, sdr + 1 + half)};
    }
    /// 0: autosomes, 1: X, 2: Y.
    [[nodiscard]] std::size_t region(std::size_t site) const { return site < x ? 0 : site < y ? 1 : 2; }
    [[nodiscard]] std::size_t length(std::size_t region) const {
        return region == 0 ? x : region == 1 ? y - x : sites - y;
    }
    /// Does haplotype `hap` hold a copy of such a chromosome?
    [[nodiscard]] static bool has(std::size_t region, std::size_t hap) {
        const bool from_father_in_son = hap % 2 == 1 && (hap / 2) % 2 == 1;
        return region == 0 || (region == 2) == from_father_in_son;
    }
    /// The copies in individuals [begin, end).
    [[nodiscard]] static std::size_t copies(std::size_t region, std::size_t begin, std::size_t end) {
        const std::size_t males = end / 2 - begin / 2;
        return region == 0 ? 2 * (end - begin) : region == 1 ? 2 * (end - begin) - males : males;
    }
};

/// Crossovers anywhere in the genome, with chromosomes inherited independently.
struct LiveRecombination {
    MultiBreakpoint crossovers;
    std::size_t chromosomes = 1;
    std::size_t hotspots = 0;
    double hotspot_share = 0;              // of the crossovers
    Karyotype karyotype;
    double arrest = 0;                     // see Karyotype::arrested()
    std::vector<std::uint8_t>* sons = nullptr;   // with a young pair: which offspring got a Y

    /// Crossovers of which a share falls into the hotspots.
    [[nodiscard]] std::vector<SiteIndex> gathered(std::size_t L, std::mt19937_64& rng) const {
        if (crossovers.expected_breakpoints <= 0.0 || L < 2) return {};
        std::vector<SiteIndex> all(std::poisson_distribution<std::size_t>(crossovers.expected_breakpoints)(rng));
        for (SiteIndex& bp : all)
            bp = std::bernoulli_distribution(hotspot_share)(rng)
               ? hotspot_site(std::uniform_int_distribution<std::size_t>(0, hotspots - 1)(rng), L, hotspots)
               : std::uniform_int_distribution<SiteIndex>(1, L - 1)(rng);
        std::sort(all.begin(), all.end());
        std::vector<SiteIndex> bps;                // two in one place undo each other
        for (std::size_t i = 0, j; i < all.size(); i = j) {
            for (j = i; j < all.size() && all[j] == all[i];) ++j;
            if ((j - i) % 2) bps.push_back(all[i]);
        }
        return bps;
    }

    [[nodiscard]] std::vector<SiteIndex> breakpoints(std::size_t L, std::mt19937_64& rng) const {
        auto bps = hotspots > 0 && hotspot_share > 0 ? gathered(L, rng) : crossovers.breakpoints(L, rng);
        if (chromosomes == 1) return bps;
        // Between chromosomes, switch copies with probability ½ and not otherwise.
        std::vector<SiteIndex> all;
        auto it = bps.begin();
        for (std::size_t c = 1; c <= chromosomes; ++c) {
            const SiteIndex end = chromosome_begin(c, L, chromosomes);
            while (it != bps.end() && *it < end) all.push_back(*it++);
            if (it != bps.end() && *it == end) ++it;
            if (c < chromosomes && std::bernoulli_distribution(0.5)(rng)) all.push_back(end);
        }
        return all;
    }
    void operator()(const DenseHaplotypes& parents, DenseHaplotypes& offspring, std::size_t hap0,
                    std::size_t hap1, std::size_t offspring_hap, std::mt19937_64& rng) const {
        detail::copy_alternating(parents, offspring, hap0, hap1, offspring_hap,
                                 breakpoints(parents.num_sites(), rng));
    }

    /// Write offspring haplotype 2i from the mother or 2i + 1 from the father of
    /// offspring i.  A mother passes on a recombined X; a father his X to
    /// daughters and his Y to sons.
    void gamete(DenseHaplotypes& g, std::size_t parent, Sex, std::size_t offspring_hap, Sex,
                std::mt19937_64& rng, std::vector<InheritedSegment>* segments = nullptr) const {
        const std::size_t L = g.num_sites();
        std::size_t h0 = 2 * parent, h1 = h0 + 1;
        if (std::bernoulli_distribution(0.5)(rng)) std::swap(h0, h1);
        std::vector<SiteIndex> bps = breakpoints(L, rng);
        if (karyotype.young()) {
            // A father's X and Y do not cross over near the site that sets them apart.
            if (arrest > 0 && karyotype.is_y(g, 2 * parent + 1)) {
                const auto [from, to] = karyotype.arrested(arrest);
                std::erase_if(bps, [&](SiteIndex bp) { return bp > from && bp < to; });
            }
            if (segments) {
                detail::for_each_segment(bps, 0, L, h0, h1, [&](SiteIndex begin, SiteIndex end, std::size_t hap) {
                    g.copy_segment(hap, offspring_hap, begin, end);
                    if (begin < end) segments->push_back({begin, end, hap});
                });
            } else {
                detail::copy_alternating(g, g, h0, h1, offspring_hap, bps);
            }
            // The sperm decides: with the male allele it makes a son.
            if (offspring_hap % 2 == 1)
                (*sons)[offspring_hap / 2] = g.offspring_hap_ptr(offspring_hap)[karyotype.sdr] == karyotype.male;
            return;
        }
        if (!segments && !karyotype.sexed()) return detail::copy_alternating(g, g, h0, h1, offspring_hap, bps);

        auto copy = [&](SiteIndex begin, SiteIndex end, std::size_t hap) {
            g.copy_segment(hap, offspring_hap, begin, end);
            if (segments && begin < end) segments->push_back({begin, end, hap});
        };
        if (!karyotype.sexed()) return detail::for_each_segment(bps, 0, L, h0, h1, copy);

        const SiteIndex x = karyotype.x, y = karyotype.y;
        const bool maternal = offspring_hap % 2 == 0;
        const SiteIndex end = maternal ? y : x;            // up to here, both copies recombine
        std::erase_if(bps, [&](SiteIndex bp) { return bp >= end; });
        detail::for_each_segment(bps, 0, end, h0, h1, copy);
        AlleleID* out = g.offspring_hap_ptr(offspring_hap);
        if (maternal) {
            std::fill(out + y, out + L, kRefAllele);
        } else if (Karyotype::has(2, offspring_hap)) {     // a son
            std::fill(out + x, out + y, kRefAllele);
            copy(y, L, 2 * parent + 1);
        } else {
            copy(x, y, 2 * parent);
            std::fill(out + y, out + L, kRefAllele);
        }
    }

    /// Undo mutations in copies that do not exist.
    void clear_missing_copies(DenseHaplotypes& g, const std::vector<Individual>& offspring) const {
        if (karyotype.young()) {
            // The site that decides the sex does not mutate.
            for (std::size_t i = 0; i < offspring.size(); ++i) {
                g.offspring_hap_ptr(2 * i)[karyotype.sdr] = kRefAllele;
                g.offspring_hap_ptr(2 * i + 1)[karyotype.sdr] = (*sons)[i] ? karyotype.male : kRefAllele;
            }
        }
        if (!karyotype.sexed()) return;
        for (std::size_t h = 0; h < 2 * offspring.size(); ++h) {
            AlleleID* out = g.offspring_hap_ptr(h);
            if (!Karyotype::has(1, h)) std::fill(out + karyotype.x, out + karyotype.y, kRefAllele);
            if (!Karyotype::has(2, h)) std::fill(out + karyotype.y, out + g.num_sites(), kRefAllele);
        }
    }
};

struct LiveFitness {
    enum Trait { None, Optimum, Larger, Away };
    bool neutral  = true;    // no selected allele exists: skip the work
    bool additive = false;
    Trait trait   = None;    // selection on the sum of allele effects, and not the other two
    double optimum = 0, width = 1;
    double env_sd = 0;                          // of the environment's effect on the trait
    const std::vector<double>* env = nullptr;   // that effect for each individual, in SD
    std::optional<ChromosomeFitness> sexed;     // with sex chromosomes
    /// Introduced mutations that are good for males and as bad for females:
    /// fitness is 1 + s with two copies and 1 + hs with one in males, and the
    /// same with -s in females.  In the AlleleTable they are neutral.
    struct Antagonistic { SiteIndex site; AlleleID id; double s, h; };
    std::vector<Antagonistic> antagonistic;

    Fitness operator()(const DenseHaplotypes& s, std::size_t i, const AlleleTable& t,
                       const Individual& who) const {
        Fitness w = without_antagonism(s, i, t, who);
        for (const Antagonistic& a : antagonistic) {
            const int copies = (s.hap_ptr(2 * i)[a.site] == a.id) + (s.hap_ptr(2 * i + 1)[a.site] == a.id);
            if (copies == 0) continue;
            const double effect = who.sex == Sex::Male ? a.s : -a.s;
            w *= std::max(0.0, 1 + (copies == 2 ? 1 : a.h) * effect);
        }
        return w;
    }

    Fitness without_antagonism(const DenseHaplotypes& s, std::size_t i, const AlleleTable& t,
                               const Individual& who) const {
        if (trait == Optimum && env_sd == 0) return StabilizingSelectionFitness{optimum, width * width}(s, i, t);
        if (trait != None) return of_trait(phenotype(s, i, t));
        if (neutral) return 1.0;
        if (sexed) return (*sexed)(s, i, t, who);
        return additive ? AdditiveFitness{}(s, i, t) : MultiplicativeFitness{}(s, i, t);
    }

    /// The trait as selection sees it: the sum of allele effects and the environment's.
    [[nodiscard]] double phenotype(const DenseHaplotypes& s, std::size_t i, const AlleleTable& t) const {
        const AlleleID* h0 = s.hap_ptr(2 * i);
        const AlleleID* h1 = s.hap_ptr(2 * i + 1);
        double z = 0;
        for (std::size_t k = 0; k < s.num_sites(); ++k) {
            if (h0[k] != kRefAllele) z += t[h0[k]].sel_coeff;
            if (h1[k] != kRefAllele) z += t[h1[k]].sel_coeff;
        }
        return env_sd > 0 && env && i < env->size() ? z + env_sd * (*env)[i] : z;
    }
    [[nodiscard]] Fitness of_trait(double z) const {
        const double d = z - optimum;
        if (trait == Larger) return std::exp(std::clamp(d / width, -300.0, 300.0));
        const double bell = std::exp(-(d * d) / (2.0 * width * width));
        return trait == Away ? 2 - bell : bell;
    }
};

/// Who breeds, given fitness: in proportion to it, only the best share, or the
/// fittest of a few chosen at random.  Nobody breeds with fitness 0.
struct LiveSelection {
    enum Kind { Proportional, Truncation, Tournament };
    Kind kind = Proportional;
    double share = 0.2;
    std::size_t size = 3;

    using Pick = std::function<std::size_t(std::mt19937_64&)>;

    [[nodiscard]] Pick prepare(const std::vector<Fitness>& fit) const {
        if (kind == Proportional) return FitnessProportionate{}.prepare(fit);
        std::vector<std::size_t> viable;
        for (std::size_t i = 0; i < fit.size(); ++i) if (fit[i] > 0) viable.push_back(i);
        if (viable.empty()) throw ExtinctionError("No individual has positive fitness");
        if (kind == Truncation) {
            const auto keep = std::clamp<std::size_t>(std::size_t(std::ceil(share * double(fit.size()))),
                                                      1, viable.size());
            std::partial_sort(viable.begin(), viable.begin() + std::ptrdiff_t(keep), viable.end(),
                              [&](std::size_t a, std::size_t b) { return fit[a] != fit[b] ? fit[a] > fit[b] : a < b; });
            viable.resize(keep);
            return [viable = std::move(viable)](std::mt19937_64& rng) {
                return viable[std::uniform_int_distribution<std::size_t>(0, viable.size() - 1)(rng)];
            };
        }
        return [viable = std::move(viable), fit, k = size](std::mt19937_64& rng) {
            std::uniform_int_distribution<std::size_t> any(0, viable.size() - 1);
            std::size_t best = viable[any(rng)];
            for (std::size_t t = 1; t < k; ++t)
                if (const std::size_t other = viable[any(rng)]; fit[other] > fit[best]) best = other;
            return best;
        };
    }
    [[nodiscard]] std::size_t operator()(const std::vector<Fitness>& fit, std::mt19937_64& rng) const {
        return prepare(fit)(rng);
    }
};

/// Demes are consecutive, equal blocks: individual i of n is in deme i*D/n.
inline std::size_t deme_begin(std::size_t d, std::size_t n, std::size_t D) {
    return (d * n + D - 1) / D;
}

/// Mating within demes.  With probability `migration` an offspring comes from
/// another deme, where both its parents live: any other, or with the pattern
/// "stepping" one of the two next to it in a row.
struct LiveMating {
    const Settings* settings = nullptr;
    std::size_t offspring = 0;            // size of the next generation

    using Draw = std::function<ParentPair(std::mt19937_64&)>;

    template <SelectionPolicyConcept Selection>
    Draw prepare(const std::vector<Individual>& inds, const std::vector<Fitness>& fit,
                 const Selection& selection, std::mt19937_64& rng) const
    {
        const auto D = static_cast<std::size_t>(settings->demes);
        if (D == 1) return within(inds, fit, selection, rng);

        struct Deme { std::size_t begin; std::vector<Individual> inds; std::vector<Fitness> fit; Draw draw; };
        auto demes = std::make_shared<std::vector<Deme>>(D);
        for (std::size_t d = 0; d < D; ++d) {
            Deme& deme = (*demes)[d];
            const auto b = static_cast<std::ptrdiff_t>(deme_begin(d, inds.size(), D));
            const auto e = static_cast<std::ptrdiff_t>(deme_begin(d + 1, inds.size(), D));
            deme.begin = static_cast<std::size_t>(b);
            deme.inds.assign(inds.begin() + b, inds.begin() + e);
            deme.fit.assign(fit.begin() + b, fit.begin() + e);
            deme.draw = within(deme.inds, deme.fit, selection, rng);
        }
        return [demes, D, m = settings->migration, n = offspring, i = std::size_t{0},
                row = settings->migration_pattern == "stepping"]
               (std::mt19937_64& rng) mutable -> ParentPair {
            std::size_t d = i++ * D / n;             // offspring are made in order
            if (std::bernoulli_distribution(m)(rng)) {
                if (row) {
                    d = d == 0 ? 1 : d == D - 1 ? D - 2 : std::bernoulli_distribution(0.5)(rng) ? d + 1 : d - 1;
                } else {
                    const std::size_t other = std::uniform_int_distribution<std::size_t>(0, D - 2)(rng);
                    d = other < d ? other : other + 1;
                }
            }
            Deme& deme = (*demes)[d];
            ParentPair p = deme.draw(rng);
            p.parent0 += deme.begin;
            p.parent1 += deme.begin;
            return p;
        };
    }

private:
    template <typename Selection>
    Draw within(const std::vector<Individual>& inds, const std::vector<Fitness>& fit,
                const Selection& selection, std::mt19937_64& rng) const
    {
        const auto& m = settings->mating;
        if (m == "sexual")     return SexualMating{}.prepare(inds, fit, selection, rng);
        if (m == "selfing")    return SelfingMating{settings->selfing_rate}.prepare(inds, fit, selection, rng);
        if (m == "monogamous") return MonogamousMating{}.prepare(inds, fit, selection, rng);
        if (m == "clonal")     return ClonalMating{}.prepare(inds, fit, selection, rng);
        return RandomMating{}.prepare(inds, fit, selection, rng);
    }
};

// ── Theory ──────────────────────────────────────────────────────────────────

/// Chance that an allele at frequency p fixes (Kimura 1962), for fitnesses
/// 1, 1 + hs, 1 + s and N diploid individuals.
inline double fixation_probability(double N, double s, double h, double p) {
    // u(p) = ∫0..p G / ∫0..1 G,  G(x) = exp(-4Ns (hx + (1-2h)x²/2)).
    // Scaled by the largest exponent, to avoid overflow for s < 0.
    auto exponent = [&](double x) { return -4 * N * s * (h * x + (1 - 2 * h) * x * x / 2); };
    double top = 0;
    for (int k = 0; k <= 1000; ++k) top = std::max(top, exponent(k / 1000.0));
    auto integral = [&](double b) {
        const int n = 2000;                        // midpoints, denser near 0
        double sum = 0;
        for (int k = 0; k < n; ++k) {
            const double u0 = double(k) / n, u1 = double(k + 1) / n;
            const double x0 = b * u0 * u0, x1 = b * u1 * u1;
            sum += std::exp(exponent((x0 + x1) / 2) - top) * (x1 - x0);
        }
        return sum;
    };
    return integral(p) / integral(1);
}

// ── Statistics of one population ────────────────────────────────────────────
// Same definitions as statistics.hpp and fst.hpp, but all in one pass along
// the rows, which is many times faster.  Relies on every allele occurring at
// one site only, which holds for the mutation model used here.
struct Census {
    double pi = 0;            // nucleotide diversity per site
    std::size_t segregating = 0;
    double fis = 0;
    double fst = 0;           // Hudson, over all pairs of demes
    std::vector<std::uint32_t> count;   // haplotypes carrying each allele
    std::vector<std::uint32_t> site;    // where it occurs
    // By kind of chromosome (autosomes, X, Y): diversity, variable sites, copies.
    // Fis and Fst are for the autosomes.
    std::array<double, 3> pi_of{};
    std::array<std::size_t, 3> segregating_of{};
    std::array<std::size_t, 3> copies_of{};
    std::vector<double> pair_fst;       // Hudson, for demes x and y at x * D + y

    [[nodiscard]] std::size_t copies(std::size_t at_site) const { return copies_of[karyotype_.region(at_site)]; }

    Census(const DenseHaplotypes& g, std::size_t alleles, std::size_t D, const Karyotype& karyotype)
        : count(alleles, 0), site(alleles, 0), karyotype_(karyotype)
    {
        const std::size_t N = g.num_individuals(), L = g.num_sites();
        const std::size_t autosomal = karyotype.x;         // sites before the sex chromosomes
        std::vector<std::uint32_t> in_deme(alleles * D, 0), derived(L * D, 0);
        std::size_t het = 0;
        constexpr std::size_t kBlock = 32;
        for (std::size_t i = 0; i < N; ++i) {
            const std::size_t d = i * D / N;
            const AlleleID* a = g.hap_ptr(2 * i);
            const AlleleID* b = g.hap_ptr(2 * i + 1);
            for (std::size_t begin = 0; begin < L; begin += kBlock) {
                // Most of the genome is usually unmutated; skip it quickly.
                const std::size_t end = std::min(L, begin + kBlock);
                AlleleID any = 0;
                for (std::size_t s = begin; s < end; ++s) any |= a[s] | b[s];
                if (any == kRefAllele) continue;
                for (std::size_t s = begin; s < end; ++s) {
                    if (s == karyotype.sdr) continue;          // not a site like the others
                    het += a[s] != b[s] && s < autosomal;
                    for (AlleleID x : {a[s], b[s]})
                        if (x != kRefAllele) {
                            ++in_deme[x * D + d];
                            ++derived[s * D + d];
                            site[x] = static_cast<std::uint32_t>(s);
                        }
                }
            }
        }

        // Sums over sites and alleles of products of counts.
        std::vector<double> product(D * D, 0);
        std::array<double, 3> squares{};
        std::vector<std::uint8_t> kinds(L, 0);
        auto add = [&](const std::uint32_t* c, std::size_t s) {
            const std::size_t region = karyotype.region(s);
            std::size_t total = 0;
            for (std::size_t x = 0; x < D; ++x) {
                total += c[x];
                if (c[x] && D > 1 && region == 0)
                    for (std::size_t y = x; y < D; ++y) product[x * D + y] += double(c[x]) * c[y];
            }
            if (total) { squares[region] += double(total) * double(total); kinds[s] = std::uint8_t(std::min(kinds[s] + 1, 2)); }
            return static_cast<std::uint32_t>(total);
        };
        auto in = [&](std::size_t region, std::size_t d) {       // copies in deme d
            return Karyotype::copies(region, deme_begin(d, N, D), deme_begin(d + 1, N, D));
        };
        std::vector<std::uint32_t> ref(D);
        for (std::size_t s = 0; s < L; ++s) {
            for (std::size_t d = 0; d < D; ++d)
                ref[d] = static_cast<std::uint32_t>(in(karyotype.region(s), d)) - derived[s * D + d];
            add(ref.data(), s);
        }
        for (std::size_t a = 1; a < alleles; ++a) count[a] = add(&in_deme[a * D], site[a]);

        for (std::size_t s = 0; s < L; ++s) segregating_of[karyotype.region(s)] += kinds[s] == 2;
        segregating = segregating_of[0] + segregating_of[1] + segregating_of[2];
        for (std::size_t r = 0; r < 3; ++r) {
            copies_of[r] = Karyotype::copies(r, 0, N);
            const double l = double(karyotype.length(r)), dn = double(copies_of[r]);
            if (segregating_of[r] == 0 || dn < 2) continue;      // no rounding residue
            pi_of[r] = (1 - squares[r] / (dn * dn * l)) * dn / (dn - 1);
        }
        pi = pi_of[0];
        if (karyotype.sexed()) {
            pi = 0;
            for (std::size_t r = 0; r < 3; ++r) pi += pi_of[r] * double(karyotype.length(r)) / double(L);
        }
        const double l = double(autosomal);
        fis = pi_of[0] > 0 ? 1 - double(het) / double(N) / l / pi_of[0] : 0;

        if (D > 1) {
            double within = 0, between = 0;
            std::vector<double> size(D), inside(D);
            pair_fst.assign(D * D, 0);
            for (std::size_t d = 0; d < D; ++d) {
                size[d] = 2.0 * double(deme_begin(d + 1, N, D) - deme_begin(d, N, D));
                inside[d] = (1 - product[d * D + d] / (size[d] * size[d] * l)) * size[d] / (size[d] - 1);
            }
            for (std::size_t x = 0; x < D; ++x) {
                within += (1 - product[x * D + x] / (size[x] * size[x] * l)) * size[x] / (size[x] - 1) / double(D);
                for (std::size_t y = x + 1; y < D; ++y) {
                    const double apart = 1 - product[x * D + y] / (size[x] * size[y] * l);
                    between += apart / (double(D) * double(D - 1) / 2);
                    pair_fst[x * D + y] = pair_fst[y * D + x] =
                        apart > 1e-12 ? 1 - (inside[x] + inside[y]) / 2 / apart : 0;
                }
            }
            fst = between > 1e-12 ? 1 - within / between : 0;
        }
    }

private:
    Karyotype karyotype_;
};

// ── The course of a run ─────────────────────────────────────────────────────
/// The settings and the population size from some generation on, as the events
/// up to then leave them.  The engine follows one; copies of it look ahead.
///
/// Events:
///   set         values: {setting: value, ...}
///   bottleneck  size, duration
///   growth      rate, max
///   split       demes: every subpopulation splits evenly, or they merge
///   sweep       s, h, copies, reintroduce [, site]: a mutation with fitness 1 + hs in
///               heterozygotes and 1 + s in homozygotes
struct Course {
    Settings settings;                     // N: the size once `sizes` has run its course
    DemographicSchedule sizes;             // latest size-changing event, if any
    std::size_t base = 0;                  // size before it
    Generation from = 0, until = 0;        // when it changes the size, first and last
    bool growing = false;                  // and in every generation between

    /// Offspring produced in generation step g.
    [[nodiscard]] std::size_t size_at(Generation g) const {
        return sizes.empty() ? std::size_t(settings.N) : sizes.size_at(g, base);
    }

    /// Throws std::invalid_argument unless the event can happen in generation `when`.
    void check(const Json& e, Generation when) const {
        auto within = [&](const char* key, double min, double max, bool whole, bool optional = false) {
            if (optional && e[key].is_null()) return;
            const double x = e[key].number(key);
            if (!(x >= min && x <= max) || (whole && x != std::floor(x))) {
                char range[80];
                std::snprintf(range, sizeof range, " must be %s from %g to %g",
                              whole ? "a whole number" : "a number", min, max);
                throw std::invalid_argument(std::string(key) + range);
            }
        };
        const auto& type = e["type"].string("event type");
        const std::size_t now = size_at(when);
        if (type == "set") {
            Settings copy = settings;
            copy.assign(e["values"], true);
            if (e["values"]["N"].is_null()) copy.check_size(double(std::max(now, std::size_t(settings.N))));
        } else if (type == "bottleneck") {
            within("size", 2, 10000, true);
            within("duration", 1, 1e6, true);
            settings.check_size(e["size"].number("size"));
        } else if (type == "growth") {
            within("rate", 1e-4, 1, false);
            within("max", 2, 10000, true);
            settings.check_size(e["max"].number("max"));
            if (e["max"].number("max") <= double(now))
                throw std::invalid_argument("The size to grow to must be larger than the current size");
        } else if (type == "split") {
            within("demes", 1, 10, true);
            const auto to = std::size_t(e["demes"].number("demes")), have = std::size_t(settings.demes);
            if (to == have)
                throw std::invalid_argument(have == 1 ? "There is one subpopulation already"
                                                      : "There are " + std::to_string(have) + " subpopulations already");
            if (to % have != 0 && have % to != 0)
                throw std::invalid_argument("Subpopulations split or merge evenly: their number must be a multiple "
                                            "or a divisor of the current " + std::to_string(have));
            Settings copy = settings;
            copy.demes = double(to);
            copy.check_size(double(std::min(now, std::size_t(settings.N))));
        } else if (type == "sweep") {
            within("s", -1, 1, false);
            within("h", -10, 10, false, true);      // outside 0 to 1: heterozygotes beyond both
            within("copies", 1, 20000, true, true);
            within("site", 0, settings.sites - 1, true, true);
            within("near_sex", 0, 1, false, true);
            if (!e["reintroduce"].is_null()) (void)e["reintroduce"].boolean("reintroduce");
            if (!e["near_sex"].is_null() && !settings.sex_locus)
                throw std::invalid_argument("near_sex needs a sex-determining site (sex_locus)");
            if (!e["antagonistic"].is_null() && e["antagonistic"].boolean("antagonistic")) {
                if (settings.mating != "sexual" && settings.mating != "monogamous")
                    throw std::invalid_argument("A mutation can differ between the sexes only with two sexes: "
                                                "mating must be sexual or monogamous");
                if (settings.on_trait())
                    throw std::invalid_argument("A mutation that differs between the sexes acts on fitness, not on a trait");
            }
        } else {
            throw std::invalid_argument("Unknown event type: " + type);
        }
    }

    /// What an event that passed check() does to the settings and the size.
    void carry_out(const Json& e, Generation when) {
        const auto& type = e["type"].string("event type");
        auto restart = [&](Generation last, bool gradual) {
            sizes = {};                                 // also ends a bottleneck or growth
            from = when;
            until = last;
            growing = gradual;
        };
        if (type == "set") {
            settings.assign(e["values"], true);
            if (e["values"]["N"].is_null()) return;
            base = std::size_t(settings.N);
            restart(when, false);
            sizes.add_size_change(when, base);
        } else if (type == "bottleneck") {
            base = size_at(when);
            const auto duration = Generation(e["duration"].number("duration"));
            restart(when + duration, false);
            sizes.add_bottleneck(when, std::size_t(e["size"].number("size")), duration, base);
            settings.N = double(base);
        } else if (type == "growth") {
            const double rate = e["rate"].number("rate"), max = e["max"].number("max");
            base = size_at(when);
            restart(when + Generation(std::ceil(std::log(max / double(base)) / rate)), true);
            sizes.add_exponential_growth(when, rate, base);
            sizes.add_size_change(until, std::size_t(max));
            settings.N = max;
        } else if (type == "split") {
            settings.demes = e["demes"].number("demes");
        }
    }
};

// ── Engine ──────────────────────────────────────────────────────────────────
class Engine {
public:
    static constexpr std::size_t kSfsBins = 20;

    /// `setup`: {"settings": {...}, "events": [{"gen": 100, "type": ...}, ...]}
    /// `record_trees`: needed to save .trees files.  Does not change the results.
    ///
    /// Settings with a "model" run one of models.hpp in place of the simulation
    /// that the other settings describe: see start_model().
    explicit Engine(const Json& setup, bool record_trees = false) {
        if (!setup["settings"].is_null() && !setup["settings"]["model"].is_null()) {
            start_model(setup, record_trees);
            return;
        }
        if (!setup["settings"].is_null()) settings_.assign(setup["settings"], false);
        settings_.check();
        initial_ = settings_.json();
        record_trees_ = record_trees;
        last_size_ = std::size_t(settings_.N);
        history_.push_back({0, last_size_, std::size_t(settings_.demes), false});
        if (!setup["events"].is_null())
            for (const auto& e : setup["events"].array("events"))
                pending_.push_back({generation_of(e["gen"]), e});
        if (pending_.size() > kMaxPlanned) throw std::invalid_argument("Too many events");
        std::stable_sort(pending_.begin(), pending_.end(),
                         [](auto& a, auto& b) { return a.first < b.first; });
        Course ahead = course_;                         // each must be possible when its time comes
        for (const auto& [when, e] : pending_) {
            ahead.check(e, when);
            ahead.carry_out(e, when);
        }

        for (std::size_t r = 0; r < std::size_t(settings_.replicates); ++r)
            reps_.push_back(std::make_unique<Replicate>(*this, r));
        if (record_trees)
            for (auto& r : reps_) r->sim.enable_tree_sequence();
        double pi = 0;
        for (auto& r : reps_) pi += r->census(*this).pi;
        expected_pi_ = pi / double(reps_.size());
    }
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    [[nodiscard]] Generation generation() const { return gen_; }
    [[nodiscard]] const Settings& settings() const { return settings_; }
    /// The settings at the start.  With the events of state(), they repeat the run.
    [[nodiscard]] const Json& initial() const { return initial_; }
    [[nodiscard]] std::size_t size() const { return size_at(gen_); }
    /// The model of models.hpp that is running, or null.
    [[nodiscard]] const ModelInfo* model() const { return model_ ? &entry_->info : nullptr; }
    [[nodiscard]] bool extinct() const {
        if (model_) return false;
        return std::all_of(reps_.begin(), reps_.end(), [](auto& r) { return r->extinct; });
    }
    [[nodiscard]] bool extinct(std::size_t replicate) const { return !model_ && reps_.at(replicate)->extinct; }
    [[nodiscard]] const DenseHaplotypes& genotypes(std::size_t replicate) const {
        return model_ ? model_->genotypes(replicate) : reps_.at(replicate)->pop.storage();
    }
    [[nodiscard]] const AlleleTable& alleles(std::size_t replicate) const {
        return model_ ? model_->alleles(replicate) : reps_.at(replicate)->table;
    }

    /// Records to go with genotypes(): sexes if they matter, and demes.
    [[nodiscard]] std::vector<Individual> individuals(std::size_t replicate) const {
        const std::size_t N = genotypes(replicate).num_individuals(), D = std::size_t(settings_.demes);
        std::vector<Individual> out(N);
        for (std::size_t i = 0; i < N; ++i) {
            out[i].index = i;
            if (settings_.mating == "sexual" || settings_.mating == "monogamous")
                out[i].sex = i % 2 ? Sex::Male : Sex::Female;    // as in Replicate and Karyotype
            if (D > 1) out[i].deme = static_cast<DemeID>(i * D / N);
        }
        return out;
    }

    /// The chromosomes, for exporting genotypes.
    [[nodiscard]] GenomeSpec genome() const {
        const std::size_t L = std::size_t(settings_.sites), K = std::size_t(settings_.chromosomes);
        GenomeSpec g = GenomeSpec::uniform_autosomes(K, 0);
        for (std::size_t c = 0; c < K; ++c) {
            g.chromosomes[c].name = std::to_string(c + 1);
            g.chromosomes[c].num_sites = chromosome_begin(c + 1, L, K) - chromosome_begin(c, L, K);
        }
        if (settings_.sex_chromosomes) {
            g.chromosomes[K - 2].name = "X";
            g.chromosomes[K - 2].type = ChromosomeType::X;
            g.chromosomes[K - 1].name = "Y";
            g.chromosomes[K - 1].type = ChromosomeType::Y;
        }
        return g;
    }

    /// Genotypes in one of the formats vcf, ms, plink, eigenstrat and trees, as
    /// the files to save: `name` with the extensions of the format.
    ///
    /// `sample` takes that many random individuals, in equal numbers from every
    /// deme, or all if 0 or more than there are.  Samples are called ind0, ind1, …
    /// or, in VCF files with several demes, pop1_ind0, ….
    [[nodiscard]] std::vector<File> export_genotypes(const std::string& format, const std::string& name,
                                                     std::size_t replicate, std::size_t sample = 0) {
        check_alive(replicate);
        const std::vector<std::size_t> chosen = draw_sample(replicate, sample);
        std::vector<Individual> who;
        for (const auto all = individuals(replicate); const std::size_t i : chosen) {
            who.push_back(all[i]);
            who.back().index = who.size() - 1;
        }
        std::vector<File> files;
        auto add = [&](const char* extension, auto&& write) {
            std::ostringstream os;
            write(os);
            files.push_back({name + extension, std::move(os).str()});
        };
        if (format == "trees") {
            if (model_) throw std::invalid_argument("This model does not record family trees: choose another format");
            TreeSequence trees = reps_[replicate]->sim.tree_sequence();
            if (chosen.size() < trees.sexes.size()) trees.select(chosen);
            for (std::size_t i = 0; i < who.size(); ++i) trees.sexes[i] = who[i].sex;
            add(".trees", [&](auto& os) { write_trees(os, trees); });
            return files;
        }
        const DenseHaplotypes g = genotypes(replicate).select(chosen);
        if (format == "vcf") {
            std::vector<std::string> names;
            for (const auto& ind : who)
                names.push_back((ind.deme == kNoDeme ? "" : "pop" + std::to_string(ind.deme + 1) + "_") +
                                "ind" + std::to_string(ind.index));
            VCFOptions options;
            options.genome = genome();
            options.individuals = who;
            add(".vcf", [&](auto& os) { write_vcf(os, g, alleles(replicate), options, names); });
        } else if (format == "ms") {
            add(".ms", [&](auto& os) { write_ms(os, g); });
        } else if (format == "plink") {
            add(".ped", [&](auto& os) { write_ped(os, g, who, "FAM1", genome()); });
            add(".map", [&](auto& os) { write_map(os, genome()); });
        } else if (format == "eigenstrat") {
            add(".geno", [&](auto& os) { write_eigenstrat_geno(os, g, who, genome()); });
            add(".snp",  [&](auto& os) { write_eigenstrat_snp(os, g.num_sites(), genome()); });
            add(".ind",  [&](auto& os) { write_eigenstrat_ind(os, g.num_individuals(), who); });
        } else {
            throw std::invalid_argument("Unknown genotype format: " + format);
        }
        return files;
    }

    /// Write genotypes to a file in the format of its extension: .vcf, .ms,
    /// .ped (PLINK, with .map), .geno (EIGENSTRAT, with .snp and .ind) or .trees
    /// (tskit, with the genealogy).
    void save_genotypes(const std::filesystem::path& file, std::size_t replicate, std::size_t sample = 0) {
        for (const File& f : export_genotypes(genotype_format(file), file.stem().string(), replicate, sample)) {
            const auto path = file.parent_path() / f.name;
            std::ofstream os(path, std::ios::binary);
            os.write(f.bytes.data(), static_cast<std::streamsize>(f.bytes.size()));
            if (!os.flush()) throw std::runtime_error("Cannot write " + path.string());
        }
    }
    static std::string genotype_format(const std::filesystem::path& file) {
        static const std::map<std::string, std::string> formats = {
            {".vcf", "vcf"}, {".ms", "ms"}, {".ped", "plink"}, {".geno", "eigenstrat"}, {".trees", "trees"}};
        const auto it = formats.find(file.extension().string());
        if (it == formats.end())
            throw std::invalid_argument("The name of a genotype file must end in .vcf, .ms, .ped, .geno or .trees");
        return it->second;
    }

    /// Does it record the genealogy, for the format "trees"?
    [[nodiscard]] bool records_trees() const { return record_trees_; }

    /// The same run up to now, but with the genealogy recorded.  This takes as
    /// long as the run itself.
    [[nodiscard]] std::unique_ptr<Engine> replay_with_trees() const {
        if (model_) throw std::invalid_argument("This model does not record family trees");
        auto copy = std::make_unique<Engine>(
            Json(Json::Object{{"settings", initial_}, {"events", log_}}), true);
        (void)copy->advance(std::size_t(gen_), 0);
        return copy;
    }

    static constexpr std::size_t kMaxPlanned = 1000;

    /// Carry out an event now, before the next generation.  See Course for the
    /// events.  Throws std::invalid_argument, and changes nothing, if it cannot
    /// happen or would make a planned event impossible.
    void apply(const Json& event) {
        if (model_) throw std::invalid_argument("This model has no events: change its settings and restart");
        Course next = course_;
        next.check(event, gen_);
        next.carry_out(event, gen_);
        check_plan(next, pending_.size(), "This would make the event planned for generation ", " impossible");
        course_ = next;

        const auto& type = event["type"].string("type");
        if (type == "set")   for (auto& r : reps_) r->configure(settings_);
        if (type == "split") restructured_ = true;
        if (type == "sweep") for (auto& r : reps_) r->introduce(*this, event);
        Json::Object logged = event.object("event");
        logged["gen"] = std::size_t(gen_);
        log_.emplace_back(std::move(logged));
    }

    /// Plan an event for a later generation: it is carried out before that
    /// generation step, after those already planned for it.  An event for this
    /// generation or an earlier one happens at once.  Throws like apply().
    void schedule(const Json& event, Generation when) {
        if (when <= gen_ || model_) return apply(event);
        if (pending_.size() >= kMaxPlanned) throw std::invalid_argument("Too many planned events");
        const auto at = std::upper_bound(pending_.begin(), pending_.end(), when,
                                         [](Generation g, const auto& e) { return g < e.first; });
        Json::Object planned = event.object("event");
        planned["gen"] = std::size_t(when);
        const auto index = std::size_t(at - pending_.begin());
        pending_.insert(at, {when, Json(std::move(planned))});
        try {
            Course ahead = course_;
            for (std::size_t k = 0; k < index; ++k) ahead.carry_out(pending_[k].second, pending_[k].first);
            ahead.check(event, when);
            check_plan(course_, pending_.size(), "This would make the event planned for generation ", " impossible");
        } catch (...) {
            pending_.erase(pending_.begin() + std::ptrdiff_t(index));
            throw;
        }
    }

    /// Drop a planned event, counted as `state()` lists them.  Throws
    /// std::invalid_argument if a later one cannot happen without it.
    void cancel(std::size_t index) {
        if (index >= pending_.size()) throw std::invalid_argument("There is no such planned event");
        check_plan(course_, index, "The event planned for generation ", " needs this one");
        pending_.erase(pending_.begin() + std::ptrdiff_t(index));
    }

    /// The generation an event is for, from a request or a file.
    static Generation generation_of(const Json& gen) {
        const double g = gen.number("gen");
        if (!(g >= 0 && g <= 1e9 && g == std::floor(g))) throw std::invalid_argument("Invalid event generation");
        return static_cast<Generation>(g);
    }

    /// Carry out the planned events that are due, as advance() does first.
    void carry_out_due() {
        while (!pending_.empty() && pending_.front().first <= gen_) {
            const Json event = pending_.front().second;
            pending_.erase(pending_.begin());
            apply(event);
        }
    }

    /// Run up to `generations`, for at most `budget_ms` (0 = no limit) but at
    /// least one.  Returns a sample for every generation divisible by `every`.
    Json::Array advance(std::size_t generations, std::size_t every, double budget_ms = 0) {
        using Clock = std::chrono::steady_clock;
        auto ms_since = [](Clock::time_point t) {
            return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
        };
        const auto start = Clock::now();
        const Generation end = gen_ + generations;
        Json::Array samples;
        while (model_ && gen_ < end) {
            model_->step();
            ++gen_;
            if (every > 0 && gen_ % every == 0) samples.push_back(sample());
            if (budget_ms > 0 && ms_since(start) >= budget_ms) break;
        }
        if (model_) return samples;
        while (gen_ < end && !extinct()) {
            carry_out_due();
            // As many generations as possible in one go: see step().
            Generation n = std::min<Generation>(end - gen_, 50);
            if (every > 0) n = std::min<Generation>(n, every - gen_ % every);
            if (!pending_.empty()) n = std::min<Generation>(n, pending_.front().first - gen_);
            if (budget_ms > 0)
                n = std::min<Generation>(n, Generation(std::clamp(budget_ms / 4 / ms_per_generation_, 1.0, 50.0)));

            const auto t = Clock::now();
            step(n);
            ms_per_generation_ = std::max(1e-3, ms_since(t) / double(n));
            if (every > 0 && gen_ % every == 0) samples.push_back(sample());
            if (budget_ms > 0 && ms_since(start) >= budget_ms) break;
        }
        return samples;
    }

    /// Current values for the time charts.  Per-replicate lists hold null for
    /// replicates that have died out.
    ///
    /// Of a model: {"g", "n", "values": {column: [for each replicate]},
    /// "expected": {column: value}}, the latter for the columns with a known
    /// course in a large population.
    Json sample() {
        if (model_) return model_sample();
        Json::Array pi, seg, w, fst, fis, track, trait_mean, trait_var, h2, pi_auto, pi_x, pi_y, tajd, load_x, load_y, males;
        bool tracking = false;
        const std::size_t D = std::size_t(settings_.demes);
        std::vector<double> pairs(D > 1 ? D * D : 0, 0);
        std::vector<double> sfs(kSfsBins, 0);
        std::size_t alive = 0;
        std::vector<std::optional<Census>> census(reps_.size());
        std::vector<TraitStatistics> traits(reps_.size());
        std::vector<double> phenotypic(reps_.size(), 0);   // variance of the trait with the environment's effects
        std::vector<Replicate::Pair> young(reps_.size());  // the X and Y copies of a young pair
        for_each_replicate([&](std::size_t k) {
            if (reps_[k]->extinct) return;
            census[k].emplace(reps_[k]->census(*this));
            if (settings_.sex_locus) young[k] = reps_[k]->pair_figures(settings_.arrest);
            auto& pop = reps_[k]->pop;
            pop.compute_fitness(threads_inside());
            if (!settings_.on_trait()) return;
            std::mt19937_64 unused;                    // the genetic values
            pop.compute_traits(AdditiveTraitModel{}, unused);
            traits[k] = compute_trait_statistics(pop.individuals(), 0);
            if (settings_.env_sd <= 0) return;
            // With the environment's effects: how much of the variance is genetic.
            auto& inds = pop.individuals();
            for (std::size_t i = 0; i < inds.size(); ++i)
                inds[i].traits[0] += settings_.env_sd * reps_[k]->env.at(i);
            phenotypic[k] = compute_trait_statistics(inds, 0).variance;
        });
        for (std::size_t k = 0; k < reps_.size(); ++k) {
            const auto& r = reps_[k];
            if (r->extinct) {
                for (auto* a : {&pi, &seg, &w, &fst, &fis, &track, &trait_mean, &trait_var, &h2, &pi_auto, &pi_x, &pi_y, &tajd})
                    a->emplace_back();
                continue;
            }
            const Census& c = *census[k];
            pi.emplace_back(c.pi);
            seg.emplace_back(c.segregating);
            fst.emplace_back(c.fst);
            fis.emplace_back(c.fis);
            w.emplace_back(r->pop.mean_fitness());
            trait_mean.emplace_back(traits[k].mean);
            trait_var.emplace_back(traits[k].variance);
            h2.emplace_back(phenotypic[k] > 0 ? Json(traits[k].variance / phenotypic[k]) : Json());
            pi_auto.emplace_back(c.pi_of[0]);
            pi_x.emplace_back(settings_.sex_locus ? young[k].pi_x : c.pi_of[1]);
            pi_y.emplace_back(settings_.sex_locus ? young[k].pi_y : c.pi_of[2]);
            load_x.emplace_back(young[k].load_x);
            load_y.emplace_back(young[k].load_y);
            males.emplace_back(young[k].males);
            // Tajima's D, for the autosomes: diversity against the number of variable sites.
            const std::size_t S = c.segregating_of[0], n = c.copies_of[0];
            tajd.emplace_back(S == 0 ? Json() : Json(compute_tajimas_d(
                c.pi_of[0] * double(Karyotype(settings_).x), compute_theta_w(S, n), S, n)));
            for (std::size_t k2 = 0; k2 < pairs.size(); ++k2) pairs[k2] += c.pair_fst[k2];
            track.emplace_back(r->tracked ? Json(r->tracked->freq) : Json());
            tracking = tracking || r->tracked;

            ++alive;
            for (std::size_t a = 1; a < c.count.size(); ++a)
                if (const std::size_t n = c.copies(c.site[a]); c.count[a] > 0 && c.count[a] < n)
                    sfs[c.count[a] * kSfsBins / n] += 1;
            if (r == reps_.front()) trajectories(*r, c);
        }
        for (double& x : sfs) x = alive ? x / double(alive) : 0;
        sfs_ = std::move(sfs);
        for (double& x : pairs) x = alive ? x / double(alive) : 0;
        fst_pairs_ = std::move(pairs);

        Json::Object o{{"g", std::size_t(gen_)}, {"n", size_at_last()}, {"pi", pi}, {"seg", seg},
                       {"w", w}, {"fis", fis}, {"tajd", tajd}, {"alleles", std::move(moves_)}};
        moves_ = {};
        if (settings_.demes > 1) o["fst"] = fst;
        if (tracking) o["track"] = track;
        if (settings_.on_trait()) {
            o["trait_mean"] = trait_mean;
            o["trait_var"]  = trait_var;
            o["optimum"]    = settings_.optimum;
            if (settings_.env_sd > 0) o["h2"] = h2;
        }
        if (settings_.sex_chromosomes) {
            o["pi_auto"] = pi_auto;
            o["pi_x"]    = pi_x;
            o["pi_y"]    = pi_y;
        }
        if (settings_.sex_locus) {         // for the part of the pair without crossovers in males, or all of it
            o["pi_x"]   = pi_x;
            o["pi_y"]   = pi_y;
            o["load_x"] = load_x;
            o["load_y"] = load_y;
            o["males"]  = males;
        }
        if (has_neutral_theory()) o["pi_theory"] = expected_pi_;
        const auto& t = reps_.front()->tracked;
        if (t && !t->antagonistic && standard_ancestry() && !settings_.on_trait() && !reps_.front()->extinct)
            o["track_theory"] = t->expected;
        return o;
    }

    /// Everything that is shown once rather than over time.  Call after
    /// sample(), which the frequency spectrum belongs to.  `until`: how far
    /// ahead to give the population size.
    [[nodiscard]] Json state(Generation until = 0) const {
        if (model_) {
            const Json::Array alive(std::size_t(settings_.replicates), Json(false));
            return Json::Object{{"generation", std::size_t(gen_)}, {"size", std::size_t(settings_.N)},
                                {"settings", initial_}, {"model", entry_->info.id}, {"log", Json::Array{}},
                                {"extinct", alive}, {"sfs", Json::Array{}}, {"pending", Json::Array{}},
                                {"history", Json::Array{Json::Array{std::size_t(0), std::size_t(settings_.N), std::size_t(1)}}},
                                {"outlook", Json::Array{}}, {"theory", Json::Object{}}};
        }
        Json::Array spectrum(sfs_.begin(), sfs_.end()), dead;
        for (auto& r : reps_) dead.emplace_back(r->extinct);
        Json::Object o{{"generation", std::size_t(gen_)}, {"size", size()},
                       {"settings", settings_.json()}, {"log", log_},
                       {"extinct", dead}, {"sfs", spectrum}};
        // Fst between every two subpopulations, mean of the replicates: a row for each.
        if (const std::size_t D = std::size_t(settings_.demes); D > 1 && fst_pairs_.size() == D * D) {
            Json::Array rows;
            for (std::size_t x = 0; x < D; ++x)
                rows.emplace_back(Json::Array(fst_pairs_.begin() + std::ptrdiff_t(x * D),
                                              fst_pairs_.begin() + std::ptrdiff_t(x * D + D)));
            o["fst_pairs"] = rows;
        }
        Json::Array upcoming;
        for (auto& [gen, e] : pending_) upcoming.push_back(e);
        o["pending"] = upcoming;
        // Size and number of subpopulations where they change: [generation, size, demes].
        Json::Array past;
        for (const Point& p : history_) past.push_back(Json::Array{std::size_t(p.g), p.n, p.d});
        o["history"] = past;
        o["outlook"] = outlook(until);

        Json::Object theory;
        const double N = double(size());
        if (has_neutral_theory()) {
            const std::size_t n = 2 * size();
            std::vector<double> bins(kSfsBins, 0);
            for (std::size_t k = 1; k < n; ++k)
                bins[k * kSfsBins / n] += 4 * effective_size(N) * settings_.mu * settings_.sites / double(k);
            theory["sfs"] = Json::Array(bins.begin(), bins.end());
        }
        if (settings_.demes > 1 && settings_.migration > 0 && settings_.mating != "clonal" &&
            (settings_.migration_pattern == "island" || settings_.demes == 2)) {
            const double D = settings_.demes;
            theory["fst"] = 1 / (1 + 4 * effective_size(N / D) * settings_.migration * D / (D - 1));
        }
        if (settings_.demes == 1 && settings_.mating == "selfing")
            theory["fis"] = settings_.selfing_rate / (2 - settings_.selfing_rate);

        if (reps_.front()->tracked) {
            const auto& first = *reps_.front()->tracked;
            std::size_t introductions = 0, fixed = 0, lost = 0;
            for (auto& r : reps_)
                if (r->tracked) {
                    introductions += r->tracked->introductions;
                    lost  += r->tracked->losses;
                    fixed += r->tracked->fixed;
                }
            o["sweep"] = Json::Object{{"s", first.s}, {"h", first.h}, {"site", first.site},
                                      {"introductions", introductions}, {"antagonistic", first.antagonistic},
                                      {"lost", lost}, {"fixed", fixed}};
            if (standard_ancestry() && !settings_.on_trait() && !first.antagonistic && settings_.survival == 0)
                theory["fixation"] = fixation_probability(N, first.s, first.h,
                                                          std::min(1.0, double(first.copies) / (2 * N)));
        }
        o["theory"] = theory;
        return o;
    }

    /// Mean r² against distance within chromosomes, in the first replicate.
    [[nodiscard]] Json ld_decay() const {
        Json::Array out;
        if (model_) return out;
        const auto& r = *reps_.front();
        const std::size_t L = std::size_t(settings_.sites), K = std::size_t(settings_.chromosomes);
        const auto bin = std::max<std::size_t>(1, L / K / 25);
        std::map<std::size_t, LDDecayPoint> bins;
        // Not the sex chromosomes: not every individual has two copies.
        for (std::size_t c = 0; c < K - (settings_.sex_chromosomes ? 2 : 0) && !r.extinct; ++c) {
            const auto begin = chromosome_begin(c, L, K), end = chromosome_begin(c + 1, L, K);
            if (end - begin < 2) continue;
            for (const auto& p : compute_ld_decay(r.pop.storage(), bin, begin, end, std::max<std::size_t>(200 / K, 10))) {
                auto& sum = bins[p.distance];
                sum.mean_r_sq += p.mean_r_sq * double(p.n_pairs);
                sum.n_pairs   += p.n_pairs;
            }
        }
        for (const auto& [distance, p] : bins)
            out.push_back(Json::Array{distance, p.mean_r_sq / double(p.n_pairs), p.n_pairs});
        return out;
    }

    /// Mean r² between variable sites on either side of places along the
    /// autosomes, in the first replicate: [site, r², pairs].  It is low where
    /// crossovers are frequent, and between chromosomes.
    [[nodiscard]] Json ld_along() const {
        constexpr std::size_t kPlaces = 60, kHaplotypes = 400, kEachSide = 8;
        Json::Array out;
        if (model_) return out;
        const auto& r = *reps_.front();
        const DenseHaplotypes& g = r.pop.storage();
        const std::size_t L = Karyotype(settings_).x;
        if (r.extinct || L < 2) return out;
        // Some of the haplotypes, and the sites where 5% to 95% of them have a mutation.
        const std::size_t stride = std::max<std::size_t>(1, g.num_haplotypes() / kHaplotypes);
        std::vector<const AlleleID*> rows;
        for (std::size_t h = 0; h < g.num_haplotypes(); h += stride) rows.push_back(g.hap_ptr(h));
        std::vector<std::uint32_t> carriers(L, 0);
        for (const AlleleID* row : rows)
            for (std::size_t s = 0; s < L; ++s) carriers[s] += row[s] != kRefAllele;
        std::vector<std::size_t> sites;
        const double m = double(rows.size());
        for (std::size_t s = 0; s < L; ++s)
            if (carriers[s] >= 0.05 * m && carriers[s] <= 0.95 * m) sites.push_back(s);

        auto r_squared = [&](std::size_t a, std::size_t b) {
            std::size_t both = 0;
            for (const AlleleID* row : rows) both += row[a] != kRefAllele && row[b] != kRefAllele;
            const double pa = carriers[a] / m, pb = carriers[b] / m, d = double(both) / m - pa * pb;
            return d * d / (pa * (1 - pa) * pb * (1 - pb));
        };
        const std::size_t places = std::min(kPlaces, L), reach = std::max<std::size_t>(2, L / places);
        for (std::size_t k = 1; k < places; ++k) {
            const std::size_t at = k * L / places;
            const auto right = std::lower_bound(sites.begin(), sites.end(), at);
            double sum = 0;
            std::size_t pairs = 0;
            for (auto a = right; a != sites.begin() && right - a < std::ptrdiff_t(kEachSide) && *(a - 1) + reach >= at;) {
                --a;
                for (auto b = right; b != sites.end() && b - right < std::ptrdiff_t(kEachSide) && *b < at + reach; ++b, ++pairs)
                    sum += r_squared(*a, *b);
            }
            if (pairs) out.push_back(Json::Array{at, sum / double(pairs), pairs});
        }
        return out;
    }

    /// Up to 150 individuals of the first replicate by their genotypes on the
    /// autosomes, along the two directions in which they differ most (principal
    /// components, with sites weighted as by Patterson et al. 2006):
    ///   {"points": [[x, y, deme], ...], "explained": [share, share]}
    /// deme counts from 1, or is null without subpopulations.
    [[nodiscard]] Json pca() const {
        constexpr std::size_t kIndividuals = 150, kSites = 3000;
        Json::Object out{{"points", Json::Array{}}, {"explained", Json::Array{}}};
        if (model_) return out;
        const auto& r = *reps_.front();
        if (r.extinct) return out;
        const DenseHaplotypes& g = r.pop.storage();
        const std::vector<std::size_t> who = draw_sample(0, kIndividuals);
        const std::size_t n = who.size(), L = Karyotype(settings_).x;
        if (n < 3) return out;

        // Copies of a mutation that each individual has at each variable site.
        std::vector<std::uint32_t> carriers(L, 0);
        for (const std::size_t i : who)
            for (std::size_t k = 0; k < 2; ++k) {
                const AlleleID* row = g.hap_ptr(2 * i + k);
                for (std::size_t s = 0; s < L; ++s) carriers[s] += row[s] != kRefAllele;
            }
        std::vector<std::size_t> sites;
        for (std::size_t s = 0; s < L; ++s) if (carriers[s] > 0 && carriers[s] < 2 * n) sites.push_back(s);
        if (sites.size() > kSites) {                       // evenly spaced ones
            for (std::size_t k = 0; k < kSites; ++k) sites[k] = sites[k * sites.size() / kSites];
            sites.resize(kSites);
        }
        const std::size_t M = sites.size();
        if (M < 2) return out;
        std::vector<double> x(n * M);
        for (std::size_t a = 0; a < n; ++a) {
            const AlleleID* h0 = g.hap_ptr(2 * who[a]);
            const AlleleID* h1 = g.hap_ptr(2 * who[a] + 1);
            for (std::size_t m = 0; m < M; ++m) {
                const double p = carriers[sites[m]] / (2.0 * double(n));
                x[a * M + m] = ((h0[sites[m]] != kRefAllele) + (h1[sites[m]] != kRefAllele) - 2 * p) / std::sqrt(2 * p * (1 - p));
            }
        }
        // How alike every two individuals are, and its two largest eigenvectors.
        std::vector<double> alike(n * n);
        double total = 0;
        for (std::size_t a = 0; a < n; ++a) {
            for (std::size_t b = a; b < n; ++b)
                alike[a * n + b] = alike[b * n + a] =
                    std::inner_product(&x[a * M], &x[a * M] + M, &x[b * M], 0.0) / double(M);
            total += alike[a * n + a];
        }
        std::vector<std::vector<double>> axes;             // of length 1
        std::vector<double> values;
        for (std::size_t k = 0; k < 2; ++k) {
            std::vector<double> v(n), next(n);
            for (std::size_t a = 0; a < n; ++a) v[a] = std::sin(double(a + 1) * double(k + 1));   // any start
            double value = 0;
            for (int round = 0; round < 300; ++round) {
                for (std::size_t a = 0; a < n; ++a)
                    next[a] = std::inner_product(&alike[a * n], &alike[a * n] + n, v.begin(), 0.0);
                for (const auto& before : axes) {          // at right angles to the first
                    const double along = std::inner_product(next.begin(), next.end(), before.begin(), 0.0);
                    for (std::size_t a = 0; a < n; ++a) next[a] -= along * before[a];
                }
                const double length = std::sqrt(std::inner_product(next.begin(), next.end(), next.begin(), 0.0));
                if (length < 1e-12) { value = 0; break; }
                for (double& y : next) y /= length;
                const bool settled = std::abs(length - value) < 1e-9 * length;
                value = length;
                v.swap(next);
                if (settled) break;
            }
            // Either direction would do: take the one in which the largest entry is positive.
            if (*std::max_element(v.begin(), v.end(), [](double a, double b) { return std::abs(a) < std::abs(b); }) < 0)
                for (double& y : v) y = -y;
            axes.push_back(std::move(v));
            values.push_back(value);
        }
        Json::Array points;
        const std::size_t D = std::size_t(settings_.demes), N = g.num_individuals();
        for (std::size_t a = 0; a < n; ++a)
            points.push_back(Json::Array{axes[0][a] * std::sqrt(values[0]), axes[1][a] * std::sqrt(values[1]),
                                         D > 1 ? Json(who[a] * D / N + 1) : Json()});
        Json::Array explained;
        for (const double value : values) explained.emplace_back(total > 0 ? value / total : 0);
        out["points"] = points;
        out["explained"] = explained;
        return out;
    }

    /// The ancestry of `individuals` random individuals of the first replicate,
    /// and who they are.  Unless the genealogy is recorded, this repeats the run.
    struct Ancestry {
        TreeSequence trees;
        std::vector<std::size_t> who;
        Generation generation = 0;
    };
    [[nodiscard]] Ancestry ancestry(std::size_t individuals) const {
        if (model_) throw std::invalid_argument("This model does not record family trees");
        check_alive(0);
        if (!record_trees_) return replay_with_trees()->ancestry(individuals);
        Ancestry a{reps_.front()->sim.tree_sequence(), draw_sample(0, individuals), gen_};
        if (a.who.size() < a.trees.sexes.size()) a.trees.select(a.who);
        return a;
    }

    /// The family tree of the haplotypes in `a` at one site: who has a common
    /// ancestor with whom at that site, and how long ago.
    ///   {"site", "nodes": [[parent, age, haplotype, deme, mutated], ...]}
    /// parent: index of a node, or null for an ancestor at the start of the run
    /// or one that all have in common; age: in generations.  For the haplotypes
    /// themselves, which come first: their number in the population, their
    /// subpopulation from 1 (or null) and whether they have a mutation there.
    [[nodiscard]] Json family_tree(const Ancestry& a, std::size_t site) const {
        using NodeID = TreeSequence::NodeID;
        constexpr NodeID kNone = std::numeric_limits<NodeID>::max();
        if (site >= std::size_t(settings_.sites)) throw std::invalid_argument("There is no such site");
        check_alive(0);
        const TreeSequence& ts = a.trees;
        const std::size_t first = ts.first_sample(), S = ts.num_samples();
        std::vector<NodeID> up(ts.nodes.size(), kNone);
        for (const auto& e : ts.edges) if (e.left <= site && site < e.right) up[e.child] = e.parent;
        // Ancestors with descendants among the haplotypes, and along how many lines.
        std::vector<std::uint32_t> lines(ts.nodes.size(), 0);
        std::vector<std::uint8_t> seen(ts.nodes.size(), 0);
        for (std::size_t s = first; s < first + S; ++s)
            for (NodeID u = NodeID(s);;) {
                seen[u] = 1;
                const NodeID p = up[u];
                if (p == kNone) break;
                ++lines[p];
                if (seen[p]) break;
                u = p;
            }
        // Keep the haplotypes, the ancestors where lines meet and the oldest ones.
        std::vector<NodeID> index(ts.nodes.size(), kNone), kept;
        auto keep = [&](std::size_t u) { index[u] = NodeID(kept.size()); kept.push_back(NodeID(u)); };
        for (std::size_t s = first; s < first + S; ++s) keep(s);
        for (std::size_t u = first; u-- > 0;)
            if (seen[u] && (lines[u] >= 2 || up[u] == kNone)) keep(u);

        const std::size_t D = std::size_t(settings_.demes), N = genotypes(0).num_individuals();
        Json::Array nodes;
        for (const NodeID u : kept) {
            NodeID p = up[u];
            while (p != kNone && index[p] == kNone) p = up[p];
            Json::Array node{p == kNone ? Json() : Json(std::size_t(index[p])),
                             double(a.generation) - double(ts.nodes[u].birth)};
            if (u >= first) {
                const std::size_t h = 2 * a.who.at((u - first) / 2) + (u - first) % 2;
                node.emplace_back(h);
                node.emplace_back(D > 1 ? Json(h / 2 * D / N + 1) : Json());
                node.emplace_back(genotypes(0).get(h, site) != kRefAllele);
            }
            nodes.emplace_back(std::move(node));
        }
        return Json::Object{{"site", site}, {"generation", std::size_t(a.generation)}, {"nodes", nodes}};
    }

private:
    using Pop = Population<DenseHaplotypes, DFEMutation, LiveRecombination, LiveFitness>;
    using Sim = AdvancedSimulation<Pop, LiveSelection, LiveMating>;

    /// A mutation the user has introduced and follows.
    struct Tracked {
        AlleleID id;
        std::size_t site, copies;
        double s, h;
        bool reintroduce;
        bool antagonistic = false;         // s in males, -s in females
        double freq = 0, expected = 0;     // expected: deterministic selection
        std::size_t introductions = 0, losses = 0;
        bool fixed = false, lost = false;
    };

    struct Replicate {
        AlleleTable table;
        Pop pop;
        Sim sim;
        std::mt19937_64 event_rng;         // so that events do not disturb `sim`
        std::mt19937_64 env_rng;           // nor does the environment
        std::uint64_t survival_seed;       // nor who lives on
        std::vector<double> env;           // its effect on each individual's trait, in SD
        Karyotype karyotype;
        std::vector<std::uint8_t> sons;    // with a young pair of sex chromosomes: see LiveRecombination
        std::optional<Tracked> tracked;
        bool extinct = false;              // sim.generation() is then the first without anybody

        Replicate(Engine& e, std::size_t index)
            : pop(std::size_t(e.settings_.N), std::size_t(e.settings_.sites),
                  e.settings_.mutation(), LiveRecombination{}, LiveFitness{}, table)
            , sim(pop, std::uint64_t(e.settings_.seed) * 1000 + index, {}, LiveMating{&e.settings_, 0})
            , event_rng(std::uint64_t(e.settings_.seed) * 1000 + index + (std::uint64_t{1} << 40))
            , env_rng(std::uint64_t(e.settings_.seed) * 1000 + index + (std::uint64_t{1} << 42))
            , survival_seed(std::uint64_t(e.settings_.seed) * 1000 + index + (std::uint64_t{1} << 44))
            , karyotype(e.settings_)
        {
            pop.fitness_policy().env = &env;
            if (karyotype.young()) {
                karyotype.male = table.new_allele({0, 0.0, 0.5, "male"});
                sons.assign(pop.size(), 0);
                pop.recomb_policy().sons = &sons;
            }
            configure(e.settings_);
            label(e, pop.individuals(), true);
            sim.set_gc_interval(20);
            // Offspring in blocks with their own random numbers: other results
            // than without, but the same on every computer.
            if (e.settings_.large) sim.set_threads(e.threads_inside());
            SimulationEvents<Pop> hooks;
            hooks.on_pre_selection_mut = [this, &e](Generation g, Pop& p) {
                const std::size_t next = e.size_at(g);
                p.set_offspring_size(next, sim.rng());
                sim.mating_system().offspring = next;
                if (karyotype.young()) sons.assign(next, 0);
                label(e, p.individuals(), !karyotype.young());
                label(e, p.offspring_individuals(), !karyotype.young());
            };
            sim.set_events(std::move(hooks));

            // Standing variation, at evenly spaced sites.
            const std::size_t n = 2 * pop.size(), L = std::size_t(e.settings_.sites);
            const std::size_t K = std::size_t(e.settings_.init_sites);
            // For a trait, pairs of opposite effects: the mean starts at 0.
            double effect = 0;
            for (std::size_t k = 0; k < K; ++k) {
                if (e.settings_.on_trait() && e.settings_.effect_sd > 0)
                    effect = k % 2 ? -effect : k + 1 == K ? 0 : std::normal_distribution<double>(0, e.settings_.effect_sd)(event_rng);
                const std::size_t site = k * L / K;
                const double there = double(Karyotype::copies(karyotype.region(site), 0, pop.size()));
                put(table.new_allele({0, effect, 0.5, {}}), site,
                    std::size_t(std::round(e.settings_.init_freq * there)), 0, n);
            }
            // The first males: every second individual, as labelled.
            if (karyotype.young())
                for (std::size_t h = 0; h < n; ++h)
                    pop.storage().hap_ptr(h)[karyotype.sdr] = h % 4 == 3 ? karyotype.male : kRefAllele;
        }

        /// Sexes alternate, so that every deme has both; unless they are inherited.
        static void label(const Engine& e, std::vector<Individual>& inds, bool sexes) {
            const std::size_t D = std::size_t(e.settings_.demes);
            for (std::size_t i = 0; i < inds.size(); ++i) {
                if (sexes) inds[i].sex = i % 2 ? Sex::Male : Sex::Female;
                inds[i].deme = D > 1 ? static_cast<DemeID>(i * D / inds.size()) : kNoDeme;
            }
        }

        /// With a young pair of sex chromosomes: who has a Y is male.
        void read_sexes() {
            auto& inds = pop.individuals();
            for (std::size_t i = 0; i < inds.size(); ++i)
                inds[i].sex = karyotype.is_y(pop.storage(), 2 * i + 1) ? Sex::Male : Sex::Female;
        }

        /// Figures for the X and the Y copies of a young pair, on the part
        /// without crossovers in males, or on all of it if there is none:
        /// diversity, and the number of harmful mutations on a copy.
        struct Pair { double pi_x = 0, pi_y = 0, load_x = 0, load_y = 0, males = 0; };
        [[nodiscard]] Pair pair_figures(double arrest) const {
            const DenseHaplotypes& g = pop.storage();
            auto [from, to] = arrest > 0 ? karyotype.arrested(arrest) : std::pair{karyotype.pair, karyotype.sites};
            std::vector<std::size_t> copies[2];            // X, Y
            for (std::size_t h = 0; h < 2 * pop.size(); ++h) copies[karyotype.is_y(g, h)].push_back(h);
            Pair out;
            out.males = double(copies[1].size()) / double(pop.size());
            double* pi[2] = {&out.pi_x, &out.pi_y};
            double* load[2] = {&out.load_x, &out.load_y};
            std::vector<AlleleID> column;
            std::size_t sites = 0;
            for (std::size_t s = from; s < to; ++s) {
                if (s == karyotype.sdr) continue;
                ++sites;
                for (const int k : {0, 1}) {
                    const double n = double(copies[k].size());
                    if (n < 1) continue;
                    column.clear();
                    for (const std::size_t h : copies[k])
                        if (const AlleleID a = g.hap_ptr(h)[s]; a != kRefAllele) column.push_back(a);
                    if (column.empty()) continue;
                    std::sort(column.begin(), column.end());
                    double same = (n - double(column.size())) * (n - double(column.size()));   // pairs of reference alleles
                    for (std::size_t i = 0, j; i < column.size(); i = j) {
                        for (j = i; j < column.size() && column[j] == column[i];) ++j;
                        same += double(j - i) * double(j - i);
                        if (table[column[i]].sel_coeff < 0) *load[k] += double(j - i) / n;
                    }
                    if (n > 1) *pi[k] += (1 - same / (n * n)) * n / (n - 1);
                }
            }
            if (sites) { out.pi_x /= double(sites); out.pi_y /= double(sites); }
            return out;
        }

        void configure(const Settings& s) {
            pop.mutation_policy() = s.mutation();
            pop.recomb_policy().crossovers.expected_breakpoints = s.crossovers;
            pop.recomb_policy().chromosomes = std::size_t(s.chromosomes);
            pop.recomb_policy().hotspots = std::size_t(s.hotspots);
            pop.recomb_policy().hotspot_share = s.hotspot_share;
            pop.recomb_policy().karyotype = karyotype;
            pop.recomb_policy().arrest = s.arrest;
            LiveFitness& fitness = pop.fitness_policy();
            fitness.additive = s.fitness == "additive";
            fitness.trait    = s.fitness == "trait" ? LiveFitness::Optimum
                             : s.fitness == "trait_directional" ? LiveFitness::Larger
                             : s.fitness == "trait_disruptive" ? LiveFitness::Away : LiveFitness::None;
            fitness.optimum  = s.optimum;
            fitness.width    = s.width;
            fitness.env_sd   = s.on_trait() ? s.env_sd : 0;
            if (s.selects()) fitness.neutral = false;   // stays so: alleles persist
            if (s.sex_chromosomes) {
                // An allele with a single copy, as on a male's X, has its whole effect.
                const std::size_t L = std::size_t(s.sites);
                GenomeSpec genome;
                genome.chromosomes = {{0, "autosomes", karyotype.x, ChromosomeType::Autosome, 0, {}},
                                      {1, "X", karyotype.y - karyotype.x, ChromosomeType::X, 0, {}},
                                      {2, "Y", L - karyotype.y, ChromosomeType::Y, 0, {}}};
                fitness.sexed = ChromosomeFitness{std::move(genome), fitness.additive};
            }
            sim.selection_policy().kind  = s.selection == "truncation" ? LiveSelection::Truncation
                                         : s.selection == "tournament" ? LiveSelection::Tournament
                                         : LiveSelection::Proportional;
            sim.selection_policy().share = s.breeding_share;
            sim.selection_policy().size  = std::size_t(s.tournament_size);
            if (s.survival > 0 || sim.survival()) {        // never set: results as before
                Survival life;
                life.rate = s.survival;
                sim.set_survival(life, survival_seed);
            }
            if (fitness.env_sd > 0 && env.size() != pop.size()) weather();
        }

        /// The environment's effects on the trait, for the individuals alive now.
        void weather() {
            env.resize(pop.size());
            std::normal_distribution<double> normal;
            for (double& x : env) x = normal(env_rng);
        }

        /// Give `copies` random haplotypes in [begin, end) the allele, of those
        /// that have a copy of its chromosome.
        void put(AlleleID id, std::size_t site, std::size_t copies, std::size_t begin, std::size_t end) {
            std::vector<std::size_t> haps, chosen;
            for (std::size_t h = begin; h < end; ++h)
                if (Karyotype::has(karyotype.region(site), h)) haps.push_back(h);
            std::sample(haps.begin(), haps.end(), std::back_inserter(chosen), copies, event_rng);
            for (std::size_t h : chosen) pop.storage().hap_ptr(h)[site] = id;
        }

        void introduce(const Engine& e, const Json& event) {
            if (extinct) return;
            Tracked t;
            t.s           = event["s"].number("s");
            t.h           = event["h"].is_null() ? 0.5 : event["h"].number("h");
            t.copies      = event["copies"].is_null() ? 1 : std::size_t(event["copies"].number("copies"));
            t.site        = event["site"].is_null() ? std::size_t(e.settings_.sites) / 2
                                                    : std::size_t(event["site"].number("site"));
            if (!event["near_sex"].is_null())       // 0: next to the site that decides the sex, 1: at the end of its chromosome
                t.site = karyotype.sdr + 1 + std::size_t(std::round(event["near_sex"].number("near_sex") *
                                                                    double(karyotype.sites - karyotype.sdr - 2)));
            if (t.site == karyotype.sdr) ++t.site;
            t.reintroduce  = !event["reintroduce"].is_null() && event["reintroduce"].boolean("reintroduce");
            t.antagonistic = !event["antagonistic"].is_null() && event["antagonistic"].boolean("antagonistic");
            if (t.antagonistic) {
                t.id = table.new_allele({e.gen_, 0.0, t.h, "tracked"});
                pop.fitness_policy().antagonistic.push_back({t.site, t.id, t.s, t.h});
            } else {
                t.id = table.new_allele({e.gen_, t.s, t.h, "tracked"});
            }
            if (t.s != 0) pop.fitness_policy().neutral = false;
            tracked = t;
            introduce_again(e);
        }

        /// Into the first deme, so that its spread to the others can be seen.
        void introduce_again(const Engine& e) {
            Tracked& t = *tracked;
            const std::size_t first = 2 * deme_begin(1, pop.size(), std::size_t(e.settings_.demes));
            put(t.id, t.site, std::min(t.copies, first), 0, first);
            ++t.introductions;
            t.lost = false;
            t.freq = t.expected = frequency(t.id, t.site);
        }

        [[nodiscard]] double frequency(AlleleID id, std::size_t site) const {
            std::size_t n = 0;
            for (std::size_t h = 0; h < 2 * pop.size(); ++h) n += pop.storage().hap_ptr(h)[site] == id;
            return double(n) / double(Karyotype::copies(karyotype.region(site), 0, pop.size()));
        }

        void step(const Engine& e) {
            if (extinct) return;
            if (tracked && tracked->lost && tracked->reintroduce) introduce_again(e);
            sim.run(1);
            if (sim.extinct()) {                       // nobody could reproduce
                extinct = true;
                return;
            }
            if (karyotype.young()) read_sexes();
            if (pop.fitness_policy().env_sd > 0) weather();
            if (!tracked || tracked->fixed || tracked->lost) return;
            Tracked& t = *tracked;
            const double p = t.expected, q = 1 - p, het = std::max(0.0, 1 + t.h * t.s), hom = std::max(0.0, 1 + t.s);
            const double mean = p * p * hom + 2 * p * q * het + q * q;
            // Those who live on keep the frequency of before; the newborns have the new one.
            const double born = mean > 0 ? (p * p * hom + p * q * het) / mean : p, stay = e.settings_.survival;
            t.expected = stay > 0 ? stay * p + (1 - stay) * born : born;
            t.freq = frequency(t.id, t.site);
            if (t.freq == 1) t.fixed = true;       // later mutations at the site don't matter
            if (t.freq == 0) { t.lost = true; ++t.losses; }
        }

        [[nodiscard]] Census census(const Engine& e) const {
            return Census(pop.storage(), table.size(), std::size_t(e.settings_.demes), karyotype);
        }
    };

    void check_alive(std::size_t replicate) const {
        if (model_) {
            if (replicate >= std::size_t(settings_.replicates)) throw std::invalid_argument("No such replicate");
            return;
        }
        if (replicate >= reps_.size()) throw std::invalid_argument("No such replicate");
        if (reps_[replicate]->extinct)
            throw std::invalid_argument("Replicate " + std::to_string(replicate + 1) + " has died out");
    }

    /// Threads for the work within a replicate, with `large`.  The replicates
    /// then take turns.
    [[nodiscard]] std::size_t threads_inside() const {
        return settings_.large ? std::min<std::size_t>(hardware_threads(), 8) : 1;
    }

    /// Call f(index) for every replicate, on several threads.
    /// Replicates share nothing that changes meanwhile, and each has its own
    /// random numbers, so the results do not depend on the number of threads.
    template <typename F>
    void for_each_replicate(F f) {
        // Memory, not the processor, limits the speed of larger replicates:
        // more threads would slow each other down.
        const double bytes = 16 * double(size_at_last()) * settings_.sites;
        const std::size_t n = reps_.size(), cores = std::max(1u, std::thread::hardware_concurrency()),
                          threads = settings_.large ? 1 : std::min({n, cores, std::size_t(bytes <= 1e6 ? 4 : 2)});
        std::atomic<std::size_t> next{0};
        std::vector<std::exception_ptr> errors(threads);
        auto work = [&](std::size_t t) {
            try {
                for (std::size_t k; (k = next++) < n;) f(k);
            } catch (...) { errors[t] = std::current_exception(); }
        };
        std::vector<std::thread> pool;
        pool.reserve(threads);
        try {
            for (std::size_t t = 1; t < threads; ++t) pool.emplace_back(work, t);
        } catch (const std::system_error&) {}      // do with fewer threads
        work(0);
        for (auto& t : pool) t.join();
        for (auto& e : errors) if (e) std::rethrow_exception(e);
    }

    /// Run n generations, in which no event is due.  Each replicate does all of
    /// them before the next one starts, as together they rarely fit in the
    /// processor's cache.
    void step(Generation n) {
        for_each_replicate([&](std::size_t k) {
            for (Generation g = 0; g < n; ++g) reps_[k]->step(*this);
        });
        if (extinct()) {                   // stop at the last extinction
            Generation last = 0;
            for (auto& r : reps_) last = std::max(last, r->sim.generation());
            n = last - gen_;
        }
        for (Generation g = 0; g < n; ++g, ++gen_) {
            // Chance that two haplotypes are alike: no mutation in either, and
            // the same parent copy (1/2N) or different copies that were alike.
            // With survival s, a step replaces 1 − s of the population: only
            // those mutate, and variation is lost as among N / (1 − s²).
            const double born = 1 - settings_.survival;
            const double copies = 2 * effective_size(double(size_at_last())) / born;
            expected_pi_ = 1 - std::exp(-2 * settings_.mu * born) * (1 / copies + (1 - 1 / copies) * (1 - expected_pi_));
            last_size_ = size_at(gen_);
            record(gen_ + 1, last_size_, std::size_t(settings_.demes));
        }
    }

    /// Note the size and the subpopulations of a generation, if they changed.
    void record(Generation g, std::size_t n, std::size_t d) {
        const Point last = history_.back();
        if (n == last.n && d == last.d) return;
        // Growth changes the size every generation: keep steps of 1% and the latest.
        const bool gradual = last.g + 1 == g;
        if (gradual && last.gradual && history_.size() >= 2) {
            const Point& before = history_[history_.size() - 2];
            const double step = std::abs(double(n) - double(before.n));
            if (d == before.d && step <= 0.01 * double(before.n)) history_.pop_back();
        }
        history_.push_back({g, n, d, gradual});
    }

    /// The size and the subpopulations from the next generation to `until`,
    /// where they change, as the planned events will have it.
    [[nodiscard]] Json outlook(Generation until) const {
        Json::Array points;
        Course c = course_;
        std::size_t n = history_.back().n, d = history_.back().d;
        const Generation stride = until > gen_ ? std::max<Generation>(1, (until - gen_) / 300) : 1;
        auto next_event = pending_.begin();
        for (Generation g = gen_; g < until;) {        // step g makes generation g + 1
            for (; next_event != pending_.end() && next_event->first <= g; ++next_event)
                c.carry_out(next_event->second, g);
            const std::size_t n1 = c.size_at(g), d1 = std::size_t(c.settings.demes);
            if (n1 != n || d1 != d) points.push_back(Json::Array{std::size_t(g + 1), n1, d1});
            n = n1;
            d = d1;
            Generation next = until;
            if (next_event != pending_.end()) next = std::min(next, next_event->first);
            for (const Generation turn : {c.from, c.until}) if (turn > g) next = std::min(next, turn);
            if (c.growing && g >= c.from && g < c.until) next = std::min(next, g + stride);
            g = next;
        }
        return points;
    }

    /// Throws unless the planned events, leaving out number `skip`, can all
    /// happen after `start`.  The message names the first that cannot.
    void check_plan(const Course& start, std::size_t skip, const char* before, const char* after) const {
        Course ahead = start;
        for (std::size_t k = 0; k < pending_.size(); ++k) {
            if (k == skip) continue;
            const auto& [when, e] = pending_[k];
            try {
                ahead.check(e, when);
            } catch (const std::invalid_argument& why) {
                throw std::invalid_argument(before + std::to_string(when) + after + ": " + why.what());
            }
            ahead.carry_out(e, when);
        }
    }

    /// Offspring produced in generation step g.
    [[nodiscard]] std::size_t size_at(Generation g) const { return course_.size_at(g); }
    /// Individuals alive now.
    [[nodiscard]] std::size_t size_at_last() const { return last_size_; }

    // Theory assumes one random-mating population, or selfing via Ne.
    [[nodiscard]] bool standard_ancestry() const {
        return settings_.demes == 1 && settings_.mating != "clonal" && settings_.mating != "selfing" &&
               settings_.selection == "proportional" && !settings_.sex_chromosomes && !settings_.sex_locus;
    }
    [[nodiscard]] bool has_neutral_theory() const {     // nor for one that was subdivided
        return settings_.demes == 1 && !restructured_ && settings_.mating != "clonal" &&
               !settings_.sex_chromosomes && !settings_.sex_locus;
    }
    [[nodiscard]] double effective_size(double N) const {
        // Per generation, which with survival s lasts 1 / (1 − s) steps: N / (1 + s).
        return (settings_.mating == "selfing" ? N * (2 - settings_.selfing_rate) / 2 : N) / (1 + settings_.survival);
    }

    // ── Allele trajectories of the first replicate ──────────────────────────
    // An allele is followed from when it first reaches 5% until it is lost or
    // fixed.  Entries in a sample: {k: line number, f: frequency} plus, when a
    // line starts, its site and s.
    struct Line { std::size_t k; AlleleID id; Generation origin; std::size_t site; };

    void trajectories(const Replicate& r, const Census& c) {
        constexpr double kShowFrom = 0.05;
        constexpr std::size_t kMaxLines = 40;      // the introduced mutation always gets one
        auto copies = [&](AlleleID id) { return double(c.copies(c.site[id])); };
        auto report = [&](std::size_t k, double f) { moves_.push_back(Json::Object{{"k", k}, {"f", f}}); };

        std::vector<std::uint8_t> shown(c.count.size(), 0);
        std::erase_if(lines_, [&](const Line& line) {
            const bool same = r.table.state(line.id) != AlleleState::Free &&
                              r.table[line.id].origin_gen == line.origin && c.count[line.id] > 0 &&
                              c.site[line.id] == line.site;
            if (!same) {
                // Gone: lost, or fixed and then reset by GC.
                const auto& subs = r.sim.substitutions();
                const bool fixed = std::any_of(subs.begin(), subs.end(), [&](const Substitution& x) {
                    return x.allele_id == line.id && x.site == line.site && x.fixation_gen > line.origin;
                });
                report(line.k, fixed ? 1 : 0);
                return true;
            }
            const double n = copies(line.id);
            report(line.k, c.count[line.id] / n);
            shown[line.id] = 1;
            if (c.count[line.id] == n) done_.push_back({line.id, line.origin});
            return c.count[line.id] == n;
        });

        std::vector<std::pair<std::uint32_t, AlleleID>> candidates;
        for (std::size_t a = 1; a < c.count.size(); ++a)
            if (const double n = copies(AlleleID(a)); !shown[a] && c.count[a] >= kShowFrom * n && c.count[a] < n &&
                std::none_of(done_.begin(), done_.end(), [&](auto& d) {
                    return d.first == a && d.second == r.table[AlleleID(a)].origin_gen; }))
                candidates.emplace_back(c.count[a], AlleleID(a));
        std::sort(candidates.rbegin(), candidates.rend());
        for (auto [count, id] : candidates) {
            if (lines_.size() >= kMaxLines && !(r.tracked && id == r.tracked->id)) continue;
            lines_.push_back({next_line_++, id, r.table[id].origin_gen, c.site[id]});
            moves_.push_back(Json::Object{{"k", lines_.back().k}, {"f", count / copies(id)},
                                          {"site", std::size_t(c.site[id])}, {"s", r.table[id].sel_coeff}});
        }
    }

    /// Random individuals in order, in equal numbers from every deme.
    [[nodiscard]] std::vector<std::size_t> draw_sample(std::size_t replicate, std::size_t n) const {
        const std::size_t N = genotypes(replicate).num_individuals(), D = std::size_t(settings_.demes);
        std::vector<std::size_t> all(N), out;
        std::iota(all.begin(), all.end(), std::size_t{0});
        if (n == 0 || n >= N) return all;
        std::mt19937_64 rng(std::uint64_t(settings_.seed) * 1000 + replicate + (std::uint64_t{1} << 41));
        for (std::size_t d = 0; d < D; ++d)
            std::sample(all.begin() + std::ptrdiff_t(deme_begin(d, N, D)), all.begin() + std::ptrdiff_t(deme_begin(d + 1, N, D)),
                        std::back_inserter(out), (d + 1) * n / D - d * n / D, rng);
        return out;
    }

    /// Run a model of models.hpp.  Its settings are its own: "model", and the
    /// parameters that describe_models() lists.  Of Settings, only N, replicates,
    /// seed and sites then mean anything.
    void start_model(const Json& setup, bool record_trees) {
        const std::string& id = setup["settings"]["model"].string("model");
        entry_ = find_model(id);
        if (!entry_) throw std::invalid_argument("model: there is no model called " + id);
        if (!setup["events"].is_null() && !setup["events"].array("events").empty())
            throw std::invalid_argument("This model has no events");
        if (record_trees) throw std::invalid_argument("This model does not record family trees: choose another format");
        const Values values = model_values(*entry_, setup["settings"]);
        settings_.N = values.at("N");
        settings_.replicates = values.at("replicates");
        settings_.seed = values.at("seed");
        Json::Object all{{"model", id}};
        for (const auto& [key, value] : values) all[key] = value;
        initial_ = Json(std::move(all));
        model_ = entry_->make(values, std::size_t(settings_.replicates), std::uint64_t(settings_.seed));
        settings_.sites = double(model_->genotypes(0).num_sites());
        last_size_ = std::size_t(settings_.N);
        history_.push_back({0, last_size_, 1, false});
    }

    Json model_sample() {
        const std::size_t R = std::size_t(settings_.replicates);
        std::vector<std::vector<double>> measured(R);
        model_detail::parallel(R, [&](std::size_t r) { measured[r] = model_->measure(r, gen_); });
        auto number = [](double x) { return std::isfinite(x) ? Json(x) : Json{}; };
        const std::vector<double> expected = model_->expected();
        Json::Object values, theory;
        const auto& columns = entry_->info.columns;
        for (std::size_t c = 0; c < columns.size(); ++c) {
            Json::Array by_replicate;
            for (std::size_t r = 0; r < R; ++r) by_replicate.push_back(number(measured[r].at(c)));
            values[columns[c].key] = std::move(by_replicate);
            if (c < expected.size() && std::isfinite(expected[c])) theory[columns[c].key] = expected[c];
        }
        return Json::Object{{"g", std::size_t(gen_)}, {"n", std::size_t(settings_.N)}, {"alleles", Json::Array{}},
                            {"values", values}, {"expected", theory}};
    }

    const ModelEntry* entry_ = nullptr;        // with model_
    std::unique_ptr<Model> model_;             // in place of the replicates

    Course course_;
    Settings& settings_ = course_.settings;   // as they are now
    Json initial_;                         // settings at the start
    bool record_trees_ = false;
    std::vector<std::unique_ptr<Replicate>> reps_;
    std::vector<std::pair<Generation, Json>> pending_;
    Json::Array log_;
    Generation gen_ = 0;

    struct Point { Generation g; std::size_t n, d; bool gradual; };
    std::vector<Point> history_;           // size and subpopulations, where they changed
    std::size_t last_size_ = 0;
    bool restructured_ = false;            // subpopulations have split or merged
    double expected_pi_ = 0;
    double ms_per_generation_ = 1;

    std::vector<double> sfs_ = std::vector<double>(kSfsBins, 0);
    std::vector<double> fst_pairs_;        // as Census::pair_fst, mean of the replicates
    std::vector<Line> lines_;
    std::vector<std::pair<AlleleID, Generation>> done_;   // fixed, still in the genotypes
    std::size_t next_line_ = 0;
    Json::Array moves_;
};

}  // namespace gensim::app
