// =============================================================================
// chromosome.hpp — Multi-chromosome genome architecture.
//
// Real organisms have multiple chromosomes (linkage groups) with free
// recombination between them and variable recombination within.  This header
// provides:
//
//   ChromosomeSpec    — describes one chromosome (length, type, recomb rates)
//   GenomeSpec        — describes the full genome (vector of ChromosomeSpecs)
//   ChromosomeRecombination — recombination policy for Population
//   ChromosomeFitness — fitness policy that knows which copies exist
//   ChromosomeCopies  — the existing copies of one chromosome, for statistics
//   MultiChromGenome  — dense storage for a multi-chromosome diploid genome
//                       with per-chromosome double-buffered DenseHaplotypes
//
// Sex chromosome inheritance:
//   Autosomes  — diploid in all individuals
//   X          — diploid in females, hemizygous in males (one copy)
//   Y          — present only in males (hemizygous)
//   Mito       — haploid, maternally inherited, no recombination
//
// All chromosomes lie one after the other in the same storage.  Recombination is
// applied per chromosome, and chromosomes segregate independently.
//
// To simulate several chromosomes, give a Population a ChromosomeRecombination:
//
//   Population<DenseHaplotypes, DFEMutation, ChromosomeRecombination, ChromosomeFitness>
//       pop(N, genome.total_sites(), mutation, ChromosomeRecombination{genome},
//           ChromosomeFitness{genome}, table);
//
// With sex chromosomes, also call pop.assign_sex(0.5, rng) and use a mating
// system with a mother and a father, such as SexualMating.  MultiChromGenome is
// for hand-written generation loops.
//
// Haplotype 2i of individual i comes from its mother, 2i+1 from its father.
// Chromosomes with a single copy are stored where they came from, and the
// other slot is filled with kRefAllele:
//
//                    haplotype 2i (maternal)   haplotype 2i+1 (paternal)
//   X, daughter      X                         X
//   X, son           X                         –
//   Y, daughter      –                         –
//   Y, son           –                         Y
//   Mitochondrial    mtDNA                     –
//
// Follow this layout when setting up founders; anything in a slot marked – is
// never transmitted.  For ZW species, swap the roles of the sexes.
// =============================================================================
#pragma once

#include "allele_table.hpp"
#include "concepts.hpp"
#include "dense_haplotypes.hpp"
#include "recombination_model.hpp"
#include "sparse_variants.hpp"
#include "types.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <concepts>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gensim {

// ── ChromosomeSpec ──────────────────────────────────────────────────────────
/// Describes a single chromosome's physical and genetic properties.
struct ChromosomeSpec {
    ChromosomeID    id       = 0;
    std::string     name;               // e.g. "chr1", "chrX"
    std::size_t     num_sites = 0;      // number of sites on this chromosome
    ChromosomeType  type     = ChromosomeType::Autosome;

    /// Per-site recombination rate (uniform within chromosome).
    /// Set to 0 for non-recombining chromosomes (Y, mito, …).
    double recomb_rate = 1e-4;

    /// Optional: full recombination map for this chromosome.
    /// If empty, a uniform map is built from `recomb_rate`.
    RecombinationMap recomb_map;

    /// Build the effective recombination map (lazy).
    [[nodiscard]] RecombinationMap effective_map() const {
        if (!recomb_map.endpoints.empty()) return recomb_map;
        return RecombinationMap::uniform(num_sites, recomb_rate);
    }
};

// ── GenomeSpec ───────────────────────────────────────────────────────────────
/// Full genome architecture: an ordered list of chromosomes.
struct GenomeSpec {
    std::vector<ChromosomeSpec> chromosomes;

    /// Total number of sites across all chromosomes.
    [[nodiscard]] std::size_t total_sites() const noexcept {
        std::size_t total = 0;
        for (auto& c : chromosomes) total += c.num_sites;
        return total;
    }

    /// Number of chromosomes.
    [[nodiscard]] std::size_t num_chromosomes() const noexcept {
        return chromosomes.size();
    }

    /// Return the site offset into a flat genome for chromosome `ci`.
    [[nodiscard]] std::size_t chromosome_offset(std::size_t ci) const noexcept {
        std::size_t off = 0;
        for (std::size_t i = 0; i < ci && i < chromosomes.size(); ++i)
            off += chromosomes[i].num_sites;
        return off;
    }

    // ── Builders ────────────────────────────────────────────────────────────

    /// Create a simple genome with `n` autosomes of equal length.
    static GenomeSpec uniform_autosomes(std::size_t n_chrom,
                                         std::size_t sites_per_chrom,
                                         double recomb_rate = 1e-4)
    {
        GenomeSpec gs;
        gs.chromosomes.resize(n_chrom);
        for (std::size_t i = 0; i < n_chrom; ++i) {
            gs.chromosomes[i].id         = static_cast<ChromosomeID>(i);
            gs.chromosomes[i].name       = "chr" + std::to_string(i + 1);
            gs.chromosomes[i].num_sites  = sites_per_chrom;
            gs.chromosomes[i].type       = ChromosomeType::Autosome;
            gs.chromosomes[i].recomb_rate = recomb_rate;
        }
        return gs;
    }

    /// Add a sex chromosome pair (X + Y).
    GenomeSpec& add_sex_chromosomes(std::size_t x_sites, std::size_t y_sites,
                                     double x_recomb = 1e-4,
                                     double y_recomb = 0.0)
    {
        ChromosomeSpec cx;
        cx.id = static_cast<ChromosomeID>(chromosomes.size());
        cx.name = "chrX";
        cx.num_sites = x_sites;
        cx.type = ChromosomeType::X;
        cx.recomb_rate = x_recomb;
        chromosomes.push_back(cx);

        ChromosomeSpec cy;
        cy.id = static_cast<ChromosomeID>(chromosomes.size());
        cy.name = "chrY";
        cy.num_sites = y_sites;
        cy.type = ChromosomeType::Y;
        cy.recomb_rate = y_recomb;  // Y typically doesn't recombine
        chromosomes.push_back(cy);

        return *this;
    }

    /// Add a mitochondrial chromosome.
    GenomeSpec& add_mitochondrial(std::size_t sites) {
        ChromosomeSpec cm;
        cm.id = static_cast<ChromosomeID>(chromosomes.size());
        cm.name = "chrM";
        cm.num_sites = sites;
        cm.type = ChromosomeType::Mitochondrial;
        cm.recomb_rate = 0.0;
        chromosomes.push_back(cm);
        return *this;
    }
};

/// Does haplotype slot `hap` of an individual hold a copy of such a chromosome?
/// Hermaphrodites are taken to have two X and no Y.
[[nodiscard]] constexpr bool has_copy(ChromosomeType type, std::size_t hap, Sex sex) noexcept {
    const bool maternal = hap % 2 == 0;
    switch (type) {
    case ChromosomeType::X:             return maternal || sex != Sex::Male;
    case ChromosomeType::Y:             return !maternal && sex == Sex::Male;
    case ChromosomeType::Mitochondrial: return maternal;
    case ChromosomeType::Autosome:      break;
    }
    return true;
}

// ── ChromosomeRecombination ─────────────────────────────────────────────────
struct MendelianRules {};

/// Recombination policy for several chromosomes, including sex chromosomes and
/// mitochondrial DNA.  Population passes it the sexes, which for an offspring
/// is that of its record in Population::offspring_individuals(): slots keep
/// their sex from one generation to the next.
///
/// `Rules` may have the optional members transmission(), suppress(), convert()
/// and inherit() of a recombination policy (recombination_model.hpp), to bias
/// which copy of a chromosome a gamete gets, to take away crossovers, to change
/// alleles of a gamete and to pass on what is not in the genome.
/// ChromosomeRecombination, with MendelianRules, has neither.
template <typename Rules = MendelianRules>
class BasicChromosomeRecombination {
public:
    explicit BasicChromosomeRecombination(GenomeSpec genome, Rules rules = {})
        : genome_{std::move(genome)}, rules_{std::move(rules)}
    {
        for (const ChromosomeSpec& c : genome_.chromosomes) {
            const RecombinationMap map = c.effective_map();
            if (map.endpoints.size() != map.rates.size() + 1 || map.endpoints.front() != 0 ||
                map.endpoints.back() != c.num_sites)
                throw std::invalid_argument("The recombination map of chromosome " + c.name +
                                            " does not fit its number of sites");
            has_sex_chromosomes_ |= c.type == ChromosomeType::X || c.type == ChromosomeType::Y;
            Part part{total_, total_ + c.num_sites, c.type, map.total_map_length(), {}};
            if (!c.recomb_map.endpoints.empty() && part.crossovers > 0 && c.num_sites > 1)
                part.weights = map.cumulative_weights();
            parts_.push_back(std::move(part));
            total_ += c.num_sites;
        }
    }

    [[nodiscard]] const GenomeSpec& genome() const noexcept { return genome_; }
    [[nodiscard]] bool has_sex_chromosomes() const noexcept { return has_sex_chromosomes_; }
    [[nodiscard]] const Rules& rules() const noexcept { return rules_; }
    [[nodiscard]]       Rules& rules()       noexcept { return rules_; }

    void inherit(Individual& child, const Individual& mother, const Individual& father,
                 std::mt19937_64& rng) const
        requires requires(const Rules& r) { r.inherit(child, mother, father, rng); }
    {
        rules_.inherit(child, mother, father, rng);
    }

    template <typename Storage>
    void learn(Individual& child, const Individual& mother, const Individual& father,
               const std::vector<Individual>& elders, const Storage& genotypes,
               std::mt19937_64& rng) const
        requires requires(const Rules& r) { r.learn(child, mother, father, elders, genotypes, rng); }
    {
        rules_.learn(child, mother, father, elders, genotypes, rng);
    }

    template <typename Storage>
    void convert(Storage& storage, std::size_t parent, std::size_t offspring_hap,
                 std::mt19937_64& rng) const
        requires requires(const Rules& r) { r.convert(storage, parent, offspring_hap, rng); }
    {
        rules_.convert(storage, parent, offspring_hap, rng);
    }

    /// Sorted crossovers in chromosome `c`, as site indices in the genome.
    [[nodiscard]] std::vector<SiteIndex> breakpoints(std::size_t c, std::mt19937_64& rng) const {
        const Part& p = parts_[c];
        if (p.crossovers <= 0.0 || p.end - p.begin < 2) return {};
        std::vector<SiteIndex> bps(std::poisson_distribution<std::size_t>(p.crossovers)(rng));
        for (SiteIndex& bp : bps) {
            if (p.weights.empty()) {
                bp = std::uniform_int_distribution<SiteIndex>(p.begin + 1, p.end - 1)(rng);
            } else {
                const double r = std::uniform_real_distribution<double>(0.0, p.weights.back())(rng);
                const auto gap = std::lower_bound(p.weights.begin(), p.weights.end(), r) - p.weights.begin();
                bp = std::min(p.begin + static_cast<SiteIndex>(gap) + 1, p.end - 1);
            }
        }
        return detail::sorted_unique(std::move(bps));
    }

    /// Write one offspring haplotype: 2i from the mother or 2i+1 from the father
    /// of offspring i.  For every chromosome, the parent's copies are recombined
    /// starting with either, or as the rules' transmission() has it.  A mother passes on a recombined X; a father passes
    /// his X to daughters and his Y to sons.  Mitochondria come from the mother.
    ///
    /// `segments`, if given, receives where each part was copied from.
    /// Throws std::invalid_argument if there are sex chromosomes and the sexes
    /// are not a mother (Female) or a father (Male) with offspring of either sex.
    template <typename Storage>
    void gamete(Storage& storage, std::size_t parent, Sex parent_sex,
                std::size_t offspring_hap, Sex offspring_sex, std::mt19937_64& rng,
                std::vector<InheritedSegment>* segments = nullptr) const
    {
        const bool is_maternal = offspring_hap % 2 == 0;
        if (storage.num_sites() != total_)
            throw std::invalid_argument("The number of sites does not match the chromosomes");
        if (has_sex_chromosomes_ &&
            (parent_sex != (is_maternal ? Sex::Female : Sex::Male) ||
             offspring_sex == Sex::Hermaphrodite))
            throw std::invalid_argument("Sex chromosomes need a female mother, a male "
                                        "father, and male or female offspring");

        const std::size_t maternal = 2 * parent, paternal = maternal + 1;
        auto copy = [&](SiteIndex begin, SiteIndex end, std::size_t hap) {
            storage.copy_segment(hap, offspring_hap, begin, end);
            if (segments && begin < end) segments->push_back({begin, end, hap});
        };
        for (std::size_t c = 0; c < parts_.size(); ++c) {
            const Part& p = parts_[c];
            if (!has_copy(p.type, offspring_hap, offspring_sex)) {
                clear(storage, offspring_hap, p);
            } else if (p.type == ChromosomeType::Autosome ||
                       (p.type == ChromosomeType::X && is_maternal)) {
                bool flip;             // start with the parent's second copy
                SiteIndex site = p.begin;
                if constexpr (requires { rules_.transmission(std::as_const(storage), parent, c); }) {
                    Transmission t = rules_.transmission(std::as_const(storage), parent, c);
                    flip = detail::second_at_site(t, p.begin, p.end, rng);
                    site = t.site;
                } else {
                    flip = std::bernoulli_distribution(0.5)(rng);
                }
                std::vector<SiteIndex> bps = breakpoints(c, rng);
                if constexpr (requires { rules_.suppress(std::as_const(storage), parent, c, bps); })
                    rules_.suppress(std::as_const(storage), parent, c, bps);
                flip = detail::starts_with_second(flip, site, bps);
                detail::for_each_segment(bps, p.begin, p.end,
                                         flip ? paternal : maternal,
                                         flip ? maternal : paternal, copy);
            } else {                       // the parent's only copy
                copy(p.begin, p.end, p.type == ChromosomeType::Y ? paternal : maternal);
            }
        }
    }

    /// Throws std::invalid_argument if a clone would have the wrong chromosomes.
    void check_clone(Sex parent_sex, Sex offspring_sex) const {
        if (has_sex_chromosomes_ &&
            (parent_sex != offspring_sex || parent_sex == Sex::Hermaphrodite))
            throw std::invalid_argument("With sex chromosomes, a clone needs the sex of its parent");
    }

    /// Undo mutations in offspring slots that hold no copy of a chromosome.
    template <typename Storage>
    void clear_missing_copies(Storage& storage, const std::vector<Individual>& offspring) const {
        for (const Part& p : parts_) {
            if (p.type == ChromosomeType::Autosome) continue;
            for (std::size_t h = 0; h < 2 * offspring.size(); ++h)
                if (!has_copy(p.type, h, offspring[h / 2].sex)) clear(storage, h, p);
        }
    }

private:
    struct Part {
        SiteIndex begin, end;
        ChromosomeType type;
        double crossovers;             // expected number
        std::vector<double> weights;   // cumulative, per gap between sites; empty if uniform
    };

    template <typename Storage>
    static void clear(Storage& storage, std::size_t hap, const Part& p) {
        if constexpr (PointerAccessStorage<Storage>) {
            std::fill(storage.offspring_hap_ptr(hap) + p.begin,
                      storage.offspring_hap_ptr(hap) + p.end, kRefAllele);
        } else if constexpr (std::same_as<Storage, SparseVariants>) {
            auto& variants = storage.back_variants();
            auto it = std::lower_bound(variants.begin(), variants.end(), p.begin,
                                       [](const Variant& v, SiteIndex s) { return v.pos < s; });
            for (; it != variants.end() && it->pos < p.end; ++it) it->alleles[hap] = kRefAllele;
        } else {
            for (SiteIndex s = p.begin; s < p.end; ++s)
                if (storage.offspring_get(hap, s) != kRefAllele)
                    storage.offspring_set(hap, s, kRefAllele);
        }
    }

    GenomeSpec        genome_;
    Rules             rules_;
    std::vector<Part> parts_;
    std::size_t       total_ = 0;
    bool              has_sex_chromosomes_ = false;
};

using ChromosomeRecombination = BasicChromosomeRecombination<>;

// ── ChromosomeFitness ───────────────────────────────────────────────────────
/// MultiplicativeFitness or AdditiveFitness for several chromosomes.  The only
/// difference: an allele on a chromosome with a single copy, such as a male's X,
/// has its full effect s, whatever its dominance.
struct ChromosomeFitness {
    GenomeSpec genome;
    bool       additive = false;

    template <typename Storage>
    [[nodiscard]] Fitness operator()(const Storage& storage, std::size_t ind,
                                     const AlleleTable& table, const Individual& who) const
    {
        double w = 1.0;
        auto apply = [&](double effect) {
            if (additive) w += effect;
            else          w *= std::max(1.0 + effect, 0.0);
        };
        auto site = [&](AlleleID a, AlleleID b, bool single) {
            if (single || a == b) {
                const AlleleID x = a != kRefAllele ? a : b;
                if (x != kRefAllele) apply(table[x].sel_coeff);
            } else {
                for (const AlleleID x : {a, b})
                    if (x != kRefAllele) apply(table[x].dominance_h * table[x].sel_coeff);
            }
        };

        [[maybe_unused]] std::size_t next = 0;      // in storage.variants()
        SiteIndex begin = 0;
        for (const ChromosomeSpec& c : genome.chromosomes) {
            const SiteIndex end = begin + c.num_sites;
            const bool single = !(has_copy(c.type, 0, who.sex) && has_copy(c.type, 1, who.sex));
            if constexpr (std::same_as<Storage, SparseVariants>) {
                const auto& v = storage.variants();
                for (; next < v.size() && v[next].pos < end; ++next)
                    site(v[next].alleles[2 * ind], v[next].alleles[2 * ind + 1], single);
            } else if constexpr (PointerAccessStorage<Storage>) {
                const AlleleID* a = storage.hap_ptr(2 * ind);
                const AlleleID* b = storage.hap_ptr(2 * ind + 1);
                for (SiteIndex s = begin; s < end; ++s)
                    if ((a[s] | b[s]) != kRefAllele) site(a[s], b[s], single);
            } else {
                for (SiteIndex s = begin; s < end; ++s)
                    site(storage.get(2 * ind, s), storage.get(2 * ind + 1, s), single);
            }
            begin = end;
        }
        return std::max(w, 0.0);
    }
};

// ── ChromosomeCopies ────────────────────────────────────────────────────────
/// The existing copies of one chromosome, e.g. one Y per male.  Works with the
/// functions of statistics.hpp and ld.hpp; sites count from the start of the
/// chromosome.
class ChromosomeCopies {
public:
    template <typename Storage>
    ChromosomeCopies(const Storage& storage, const GenomeSpec& genome,
                     std::size_t chromosome, const std::vector<Individual>& individuals)
    {
        if (genome.total_sites() != storage.num_sites() ||
            individuals.size() != storage.num_individuals())
            throw std::invalid_argument("The genome or the individuals do not match the genotypes");
        const ChromosomeSpec& c = genome.chromosomes.at(chromosome);
        const SiteIndex begin = genome.chromosome_offset(chromosome);
        sites_ = c.num_sites;
        for (std::size_t h = 0; h < 2 * individuals.size(); ++h)
            if (has_copy(c.type, h, individuals[h / 2].sex)) source_.push_back(h);
        alleles_.reserve(source_.size() * sites_);
        for (const std::size_t h : source_)
            for (SiteIndex s = begin; s < begin + sites_; ++s) alleles_.push_back(storage.get(h, s));
    }

    [[nodiscard]] std::size_t num_haplotypes() const noexcept { return source_.size(); }
    [[nodiscard]] std::size_t num_sites()      const noexcept { return sites_; }
    [[nodiscard]] AlleleID get(std::size_t copy, SiteIndex site) const noexcept {
        return alleles_[copy * sites_ + site];
    }
    /// The haplotype in the population that a copy is from.
    [[nodiscard]] std::size_t source_haplotype(std::size_t copy) const { return source_.at(copy); }

    [[nodiscard]] std::size_t count_segregating_sites() const noexcept {
        std::size_t n = 0;
        for (SiteIndex s = 0; s < sites_; ++s)
            for (std::size_t h = 1; h < source_.size(); ++h)
                if (get(h, s) != get(0, s)) { ++n; break; }
        return n;
    }

private:
    std::size_t              sites_ = 0;
    std::vector<std::size_t> source_;
    std::vector<AlleleID>    alleles_;
};

// ── MultiChromGenome ────────────────────────────────────────────────────────
/// Multi-chromosome diploid genome storage.
///
/// This stores genotypes as a single flat DenseHaplotypes block where
/// chromosomes are laid out contiguously.  The GenomeSpec provides the
/// boundaries.
///
/// See the top of this file for the layout.
///
/// This class handles:
///   - Per-chromosome recombination with independent assortment
///   - Sex-aware inheritance (X from mother, Y from father, mito from mother)
///   - Mutation mapped to per-chromosome regions
class MultiChromGenome {
public:
    MultiChromGenome(std::size_t N, const GenomeSpec& spec)
        : recombination_{spec}
        , N_{N}
        , storage_{N, spec.total_sites()}
    {}

    // ── Accessors ───────────────────────────────────────────────────────────
    [[nodiscard]] const GenomeSpec& spec() const noexcept { return recombination_.genome(); }
    [[nodiscard]] std::size_t num_individuals() const noexcept { return N_; }
    [[nodiscard]] std::size_t total_sites() const noexcept { return spec().total_sites(); }
    [[nodiscard]] DenseHaplotypes& storage() noexcept { return storage_; }
    [[nodiscard]] const DenseHaplotypes& storage() const noexcept { return storage_; }

    // ── Per-chromosome allele access ────────────────────────────────────────

    /// Get the allele at a specific chromosome position for a haplotype.
    [[nodiscard]] AlleleID get(std::size_t haplotype,
                               std::size_t chrom_idx,
                               std::size_t site_in_chrom) const
    {
        std::size_t flat = spec().chromosome_offset(chrom_idx) + site_in_chrom;
        return storage_.get(haplotype, flat);
    }

    /// Set an offspring allele at a chromosome position.
    void offspring_set(std::size_t haplotype,
                       std::size_t chrom_idx,
                       std::size_t site_in_chrom,
                       AlleleID allele)
    {
        std::size_t flat = spec().chromosome_offset(chrom_idx) + site_in_chrom;
        storage_.offspring_set(haplotype, flat, allele);
    }

    // ── Recombination with independent assortment ───────────────────────────
    /// Produce one offspring haplotype for a given chromosome by recombining
    /// two parental haplotypes.  The caller decides which parental haps to
    /// pass based on independent assortment and sex chromosome rules.
    void recombine_chromosome(std::size_t chrom_idx,
                               std::size_t parent_hap0,
                               std::size_t parent_hap1,
                               std::size_t offspring_hap,
                               std::mt19937_64& rng)
    {
        const std::size_t begin = spec().chromosome_offset(chrom_idx);
        detail::for_each_segment(recombination_.breakpoints(chrom_idx, rng), begin,
                                 begin + spec().chromosomes[chrom_idx].num_sites,
                                 parent_hap0, parent_hap1,
                                 [&](SiteIndex from, SiteIndex to, std::size_t hap) {
            storage_.copy_segment(hap, offspring_hap, from, to);
        });
    }

    // ── Full-genome meiosis with independent assortment ─────────────────────
    /// Produce one offspring haplotype by performing meiosis on a parent's
    /// diploid genome.  Each chromosome independently picks which parental
    /// copy goes first (= independent assortment), then recombines.
    ///
    /// For autosomal chromosomes:
    ///   - Randomly choose which parental hap is hap0 vs hap1
    ///   - Recombine to produce the offspring chrom copy
    ///
    /// Sex chromosomes: a mother passes a recombined X; a father passes his X
    /// to daughters and his Y to sons.  Mitochondria come from the mother.
    ///
    /// `is_maternal` says whether this gamete comes from the mother, in which
    /// case `offspring_hap` must be even (2i), and otherwise odd (2i+1).
    /// Throws std::invalid_argument if that does not hold, or if the genome has
    /// sex chromosomes and the sexes are not one mother (Female) and one father
    /// (Male) with offspring of either sex.  See also reproduce().
    void meiosis(std::size_t parent_idx,
                 std::size_t offspring_hap,
                 Sex parent_sex,
                 Sex offspring_sex,
                 bool is_maternal,  // true = this parent is the mother
                 std::mt19937_64& rng)
    {
        if ((offspring_hap % 2 == 0) != is_maternal)
            throw std::invalid_argument("The maternal gamete belongs in haplotype 2i "
                                        "and the paternal one in 2i+1");
        recombination_.gamete(storage_, parent_idx, parent_sex, offspring_hap,
                              offspring_sex, rng);
    }

    /// Produce both haplotypes of offspring `offspring_idx`.
    void reproduce(std::size_t mother_idx, std::size_t father_idx,
                   std::size_t offspring_idx, Sex offspring_sex,
                   std::mt19937_64& rng)
    {
        meiosis(mother_idx, 2 * offspring_idx, Sex::Female, offspring_sex, true, rng);
        meiosis(father_idx, 2 * offspring_idx + 1, Sex::Male, offspring_sex, false, rng);
    }

    // ── Buffer management ───────────────────────────────────────────────────
    void swap_buffers() { storage_.swap_buffers(); }

    void prepare_offspring() {
        // For DenseHaplotypes, nothing needed (double-buffered).
    }

private:
    ChromosomeRecombination recombination_;
    std::size_t             N_;
    DenseHaplotypes         storage_;
};

}  // namespace gensim
