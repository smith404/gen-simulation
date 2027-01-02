// =============================================================================
// population.hpp — Diploid population container, templated on storage backend
//                  and policy objects.
//
// Template parameters:
//   Storage          – DenseHaplotypes or SparseVariants (or any type that
//                      satisfies the HaplotypeStorage concept).
//   MutationPolicy   – callable (storage, table, gen, rng)
//   RecombPolicy     – callable (parents, offspring, h0, h1, ohap, rng), or
//                      with gamete() like ChromosomeRecombination.  Optional
//                      members: transmission() and inherit(), see
//                      recombination_model.hpp
//   FitnessPolicy    – callable (storage, individual, table) → Fitness, or
//                      (storage, individual, table, const Individual&)
//
// The Population owns:
//   • the haplotype storage (with double-buffering),
//   • the global AlleleTable (shared across the simulation),
//   • a fitness cache (recomputed each generation before selection).
//
// Individual is defined in types.hpp so that other headers (mating systems,
// trait models, output formats) can use it without circular includes.
// =============================================================================
#pragma once

#include "allele_table.hpp"
#include "concepts.hpp"
#include "parallel.hpp"
#include "recombination_model.hpp"
#include "selection.hpp"
#include "types.hpp"

#include <algorithm>
#include <cassert>
#include <iterator>
#include <cmath>
#include <memory>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gensim {

namespace detail {

/// `n` records for the next generation, taken from those of `from` (not
/// empty): a random subset when there are fewer, and copies of random ones in
/// addition when there are more.  Each sex that is present is kept if n >= 2,
/// so that sexual mating remains possible.
inline std::vector<Individual> resample_records(const std::vector<Individual>& from,
                                                std::size_t n, std::mt19937_64& rng)
{
    std::vector<Individual> next;
    std::sample(from.begin(), from.end(), std::back_inserter(next), n, rng);
    std::uniform_int_distribution<std::size_t> pick(0, from.size() - 1);
    while (next.size() < n) next.push_back(from[pick(rng)]);

    auto has = [](const std::vector<Individual>& v, Sex s) {
        return std::any_of(v.begin(), v.end(), [s](const Individual& x) { return x.sex == s; });
    };
    if (n >= 2) {
        if (has(from, Sex::Female) && !has(next, Sex::Female)) next[0].sex = Sex::Female;
        if (has(from, Sex::Male) && !has(next, Sex::Male))     next[1].sex = Sex::Male;
    }
    return next;
}

}  // namespace detail

// ── Population ──────────────────────────────────────────────────────────────
template <typename Storage,
          typename MutationPolicy,
          typename RecombPolicy,
          typename FitnessPolicy>
class Population {
public:
    // ── Construction ────────────────────────────────────────────────────────
    Population(std::size_t N, std::size_t L,
               MutationPolicy  mut_policy,
               RecombPolicy    rec_policy,
               FitnessPolicy   fit_policy,
               AlleleTable&    allele_table)
        : storage_{N, L}
        , mut_policy_{std::move(mut_policy)}
        , rec_policy_{std::move(rec_policy)}
        , fit_policy_{std::move(fit_policy)}
        , allele_table_{allele_table}
        , table_usage_{allele_table.usage_token()}
    {
        individuals_.resize(N);
        for (std::size_t i = 0; i < N; ++i) individuals_[i].index = i;
        fitness_cache_.resize(N, 1.0);
    }

    // ── Accessors ───────────────────────────────────────────────────────────
    [[nodiscard]] std::size_t          size()     const noexcept { return individuals_.size(); }
    [[nodiscard]] const Storage&       storage()  const noexcept { return storage_; }
    [[nodiscard]]       Storage&       storage()        noexcept { return storage_; }
    [[nodiscard]] const AlleleTable&   alleles()  const noexcept { return allele_table_; }
    [[nodiscard]]       AlleleTable&   alleles()        noexcept { return allele_table_; }
    [[nodiscard]] const std::vector<Fitness>& fitness() const noexcept { return fitness_cache_; }

    [[nodiscard]] const std::vector<Individual>& individuals() const noexcept { return individuals_; }
    [[nodiscard]]       std::vector<Individual>& individuals()       noexcept { return individuals_; }

    /// Records of the offspring being produced: individuals(), unless the
    /// offspring have records of their own (see set_offspring_size(),
    /// set_offspring_records() and inherit()).
    [[nodiscard]] const std::vector<Individual>& offspring_individuals() const noexcept {
        return own_records_ ? next_individuals_ : individuals_;
    }
    [[nodiscard]] std::vector<Individual>& offspring_individuals() noexcept {
        return own_records_ ? next_individuals_ : individuals_;
    }

    /// Nobody is left.  An extinct population stays so: it has no parents.
    [[nodiscard]] bool extinct() const noexcept { return individuals_.empty(); }

    // ── Policy access (for inspection / hot-swap) ───────────────────────────
    [[nodiscard]] const MutationPolicy& mutation_policy() const noexcept { return mut_policy_; }
    [[nodiscard]] const RecombPolicy&   recomb_policy()   const noexcept { return rec_policy_; }
    [[nodiscard]] const FitnessPolicy&  fitness_policy()  const noexcept { return fit_policy_; }
    [[nodiscard]] MutationPolicy& mutation_policy() noexcept { return mut_policy_; }
    [[nodiscard]] RecombPolicy&   recomb_policy()   noexcept { return rec_policy_; }
    [[nodiscard]] FitnessPolicy&  fitness_policy()  noexcept { return fit_policy_; }

    /// Replace the current generation, e.g. from a checkpoint.  `individuals`
    /// may be empty if no records were saved; the present ones are then kept if
    /// their number fits, and otherwise reset.
    void restore(Storage storage, std::vector<Individual> individuals) {
        const std::size_t N = storage.num_individuals();
        if (!individuals.empty() && individuals.size() != N)
            throw std::invalid_argument("Individual records do not match the genotypes");
        storage_ = std::move(storage);
        if (!individuals.empty()) individuals_ = std::move(individuals);
        else if (individuals_.size() != N) individuals_.assign(N, Individual{});
        for (std::size_t i = 0; i < N; ++i) individuals_[i].index = i;
        next_individuals_.clear();
        own_records_ = false;
        fitness_cache_.assign(N, 1.0);
        compute_fitness();
    }

    // ── Core lifecycle (called by Simulation) ───────────────────────────────

    /// Recompute fitness for every individual.  This fills fitness_cache_.
    ///
    /// With `threads` > 1 the individuals are shared among that many threads.
    /// The values are the same; the fitness policy must then be safe to call
    /// for different individuals at the same time, as the built-in ones are.
    void compute_fitness(std::size_t threads = 1) {
        auto evaluate = [&](std::size_t, std::size_t begin, std::size_t end) {
            for (std::size_t i = begin; i < end; ++i) {
                if constexpr (requires { fit_policy_(storage_, i, allele_table_, individuals_[i]); })
                    fitness_cache_[i] = fit_policy_(storage_, i, allele_table_, individuals_[i]);
                else
                    fitness_cache_[i] = fit_policy_(storage_, i, allele_table_);
            }
        };
        const std::size_t N = individuals_.size();
        if (threads > 1) detail::for_each_block(N, 64, threads, evaluate);
        else             evaluate(0, 0, N);
    }

    /// Replace the values from compute_fitness(), e.g. by trait-based ones.
    void set_fitness(std::vector<Fitness> fitness) {
        if (fitness.size() != size())
            throw std::invalid_argument("One fitness value per individual is needed");
        for (const Fitness w : fitness)
            if (!(w >= 0.0 && std::isfinite(w)))
                throw std::invalid_argument("Fitness must be a non-negative number");
        fitness_cache_ = std::move(fitness);
    }

    /// Select a parent index by fitness-proportionate sampling (roulette wheel).
    /// Expects compute_fitness() to have been called this generation.
    [[nodiscard]] std::size_t select_parent(std::mt19937_64& rng) const {
        // For repeated draws, keep make_selector(FitnessProportionate{}, fitness()).
        return FitnessProportionate{}(fitness_cache_, rng);
    }

    /// Produce one offspring haplotype by recombining two parental haplotypes
    /// and write it into the offspring buffer at position `offspring_hap`.
    ///
    /// Recombination policies start copying from the first haplotype they are
    /// given, so the order is randomised here.  Without this, sites left of the
    /// first crossover would always come from haplotype 0 (non-Mendelian).
    /// A policy with transmission() sets the chances itself.
    ///
    /// `segments`, if given, receives where each part was copied from.  This
    /// does not change the result.
    void recombine(std::size_t parent_ind,
                   std::size_t offspring_hap,
                   std::mt19937_64& rng,
                   std::vector<InheritedSegment>* segments = nullptr) {
        if constexpr (requires { rec_policy_.gamete(storage_, parent_ind, Sex{}, offspring_hap,
                                                    Sex{}, rng, segments); }) {
            rec_policy_.gamete(storage_, parent_ind, individuals_[parent_ind].sex, offspring_hap,
                               offspring_individuals()[offspring_hap / 2].sex, rng, segments);
        } else {
            recombine_whole(parent_ind, offspring_hap, rng, segments);
        }
        // A policy with convert() may now change alleles of the gamete, as a
        // gene drive does.  See recombination_model.hpp.
        if constexpr (requires { rec_policy_.convert(storage_, parent_ind, offspring_hap, rng); })
            rec_policy_.convert(storage_, parent_ind, offspring_hap, rng);
    }

    /// Copy both haplotypes of a parent, unrecombined, into offspring
    /// `offspring_ind` (asexual reproduction).
    void clone(std::size_t parent_ind, std::size_t offspring_ind) {
        if constexpr (requires { rec_policy_.check_clone(Sex{}, Sex{}); })
            rec_policy_.check_clone(individuals_[parent_ind].sex,
                                    offspring_individuals()[offspring_ind].sex);
        const std::size_t L = storage_.num_sites();
        storage_.copy_segment(2 * parent_ind,     2 * offspring_ind,     0, L);
        storage_.copy_segment(2 * parent_ind + 1, 2 * offspring_ind + 1, 0, L);
    }

    // ── Overlapping generations: see life_history.hpp ───────────────────────

    /// Individual `from` lives on in slot `to` of the next generation: copy
    /// its genome there.  May be called from several threads, like clone().
    void copy_genome(std::size_t from, std::size_t to) {
        const std::size_t L = storage_.num_sites();
        storage_.copy_segment(2 * from,     2 * to,     0, L);
        storage_.copy_segment(2 * from + 1, 2 * to + 1, 0, L);
    }

    /// The next generation gets records of its own, in which survivors and
    /// newborns differ.  Call before keep_record() and newborn_record().
    void begin_overlap() {
        if (!own_records_) {
            next_individuals_ = individuals_;
            own_records_ = true;
        }
    }
    /// Slot `to` of the next generation is individual `from`, a step older.
    void keep_record(std::size_t from, std::size_t to) {
        Individual& who = next_individuals_[to];
        who = individuals_[from];
        who.index = to;
        if (who.age < std::numeric_limits<std::uint16_t>::max()) ++who.age;
    }
    /// Slot `ind` of the next generation is a newborn.
    void newborn_record(std::size_t ind) { next_individuals_[ind].age = 0; }

    /// Does the recombination policy pass on what is not in the genome?
    static constexpr bool kInherits =
        requires(const RecombPolicy& policy, Individual& child, const Individual& parent,
                 std::mt19937_64& rng) { policy.inherit(child, parent, parent, rng); };

    /// Do offspring learn from the generation before?  See inherit().
    static constexpr bool kLearns =
        requires(const RecombPolicy& policy, Individual& child, const Individual& parent,
                 const std::vector<Individual>& elders, const Storage& genotypes,
                 std::mt19937_64& rng) { policy.learn(child, parent, parent, elders, genotypes, rng); };

    /// Let offspring `child` take after its parents in what is not in the
    /// genome: sex, deme, position, age, traits, info fields.  Call once for
    /// every birth, after its haplotypes are made; for a clone, mother and
    /// father are the same.
    ///
    /// This calls the recombination policy's
    ///   inherit(Individual& child, const Individual& mother,
    ///           const Individual& father, rng) const
    /// where `child` starts as the record of the slot it is born into.  Without
    /// that member nothing happens, and records stay with their slots.
    ///
    /// Then it calls the policy's
    ///   learn(Individual& child, const Individual& mother, const Individual& father,
    ///         const std::vector<Individual>& elders, const Storage& genotypes, rng) const
    /// if it has one: `elders` is the whole parental generation, and the
    /// child's own haplotypes, before mutation, are
    /// genotypes.offspring_get(2 * child.index + k, site).  See culture.hpp.
    void inherit(std::size_t child, std::size_t mother, std::size_t father, std::mt19937_64& rng) {
        if constexpr (kInherits || kLearns) {
            // Parents and offspring share the slots: the offspring need records
            // of their own, which replace those of the parents at advance().
            if (!own_records_) {
                next_individuals_ = individuals_;
                own_records_ = true;
            }
            next_individuals_[child].index = child;
            if constexpr (kInherits)
                rec_policy_.inherit(next_individuals_[child], std::as_const(individuals_[mother]),
                                    std::as_const(individuals_[father]), rng);
            next_individuals_[child].index = child;
            if constexpr (kLearns) {
                rec_policy_.learn(next_individuals_[child], std::as_const(individuals_[mother]),
                                  std::as_const(individuals_[father]), std::as_const(individuals_),
                                  std::as_const(storage_), rng);
                next_individuals_[child].index = child;
            }
        } else {
            (void)child; (void)mother; (void)father; (void)rng;
        }
    }

    /// Apply mutations to all offspring haplotypes in the back buffer.
    void mutate(Generation gen, std::mt19937_64& rng) {
        mut_policy_(storage_, allele_table_, gen, rng);
        if constexpr (requires { rec_policy_.clear_missing_copies(storage_, offspring_individuals()); })
            rec_policy_.clear_missing_copies(storage_, offspring_individuals());
    }

    /// Number of offspring to produce this generation: size() unless changed
    /// by set_offspring_size().
    [[nodiscard]] std::size_t offspring_size() const noexcept {
        if constexpr (ResizableOffspringStorage<Storage>)
            return storage_.num_offspring_haplotypes() / 2;
        else
            return size();
    }

    /// Make the next generation `new_N` individuals.  Call after fitness
    /// evaluation and before producing offspring; size() changes at advance().
    ///
    /// Per-individual records (sex, deme, position, …) belong to slots that
    /// persist between generations.  Shrinking keeps a random subset of them;
    /// growing adds copies of random ones.  Each sex that is present is kept
    /// (if new_N >= 2), so that sexual mating remains possible.
    void set_offspring_size(std::size_t new_N, std::mt19937_64& rng) {
        if (new_N == offspring_size()) return;
        if (new_N == 0)
            throw std::invalid_argument("Population size must be at least 1");
        if (extinct())
            throw std::logic_error("An extinct population cannot grow");

        if constexpr (ResizableOffspringStorage<Storage>) {
            storage_.resize_offspring(new_N);
            next_individuals_.clear();
            own_records_ = false;
            if (new_N == size()) return;

            next_individuals_ = detail::resample_records(individuals_, new_N, rng);
            for (std::size_t i = 0; i < new_N; ++i) next_individuals_[i].index = i;
            own_records_ = true;
        } else {
            throw std::logic_error("This storage backend does not support "
                                   "changing the population size");
        }
    }

    /// Make the next generation these individuals: as many as there are
    /// records, possibly none.  Like set_offspring_size(), but the caller
    /// decides which records the offspring start with.
    void set_offspring_records(std::vector<Individual> records) {
        if constexpr (ResizableOffspringStorage<Storage>) {
            storage_.resize_offspring(records.size());
            next_individuals_ = std::move(records);
            for (std::size_t i = 0; i < next_individuals_.size(); ++i) next_individuals_[i].index = i;
            own_records_ = true;
        } else {
            throw std::logic_error("This storage backend does not support "
                                   "changing the population size");
        }
    }

    /// The population leaves no offspring: nobody is left from now on.
    void die_out() {
        set_offspring_records({});
        prepare_offspring_buffer();
        advance();
    }

    /// Swap the offspring buffer to become the current generation.
    void advance() {
        const std::size_t new_N = offspring_size(), old_N = size();
        storage_.swap_buffers();
        if (own_records_) {                    // the size changed, or inherit() was used
            individuals_ = std::move(next_individuals_);
            next_individuals_.clear();
            own_records_ = false;
        }
        // The cache still describes the parents, as it always does until
        // compute_fitness(); keep its mean but match the new size.
        if (new_N != old_N) fitness_cache_.assign(new_N, mean_fitness());
    }

    /// Prepare offspring buffer for sparse backend.
    void prepare_offspring_buffer() {
        if constexpr (requires { storage_.clear_offspring_buffer(); }) {
            storage_.clear_offspring_buffer();
        }
    }

    /// Between these two calls, recombine() and clone() may be called from
    /// several threads at once, for different offspring.  Call the first
    /// after prepare_offspring_buffer(), and the second before inherit() and
    /// mutate().  The recombination policy must be safe to use like that, as
    /// the built-in ones are.
    void begin_parallel_offspring() {
        if constexpr (requires { storage_.begin_parallel_offspring(); })
            storage_.begin_parallel_offspring();
    }
    void end_parallel_offspring() {
        if constexpr (requires { storage_.end_parallel_offspring(); })
            storage_.end_parallel_offspring();
    }

    // ── Statistics helpers ──────────────────────────────────────────────────

    [[nodiscard]] double mean_fitness() const noexcept {
        if (fitness_cache_.empty()) return 0.0;
        double sum = std::accumulate(fitness_cache_.begin(),
                                     fitness_cache_.end(), 0.0);
        return sum / static_cast<double>(fitness_cache_.size());
    }

    [[nodiscard]] std::size_t segregating_sites() const {
        return storage_.count_segregating_sites();
    }

    // ── Quantitative trait computation ──────────────────────────────────────
    /// Evaluate a TraitModel for all individuals, storing results in
    /// Individual::traits.  TraitModel must provide:
    ///   void operator()(const Storage&, const AlleleTable&,
    ///                   Individual&, std::mt19937_64&) const;
    template <typename TraitModel>
    void compute_traits(const TraitModel& model, std::mt19937_64& rng) {
        for (auto& ind : individuals_) {
            model(storage_, allele_table_, ind, rng);
        }
    }

    // ── Sex assignment helper ───────────────────────────────────────────────
    /// Assign sex to all individuals.  If `proportion_male` is in [0,1],
    /// each individual is randomly assigned Male/Female with that bias.
    /// If negative, all are set to Hermaphrodite.
    void assign_sex(double proportion_male, std::mt19937_64& rng) {
        if (proportion_male < 0.0) {
            for (auto& ind : individuals_) ind.sex = Sex::Hermaphrodite;
        } else {
            std::bernoulli_distribution coin(proportion_male);
            for (auto& ind : individuals_) {
                ind.sex = coin(rng) ? Sex::Male : Sex::Female;
            }
        }
    }

private:
    // A gamete when the genome is a single chromosome.
    void recombine_whole(std::size_t parent_ind, std::size_t offspring_hap,
                         std::mt19937_64& rng, std::vector<InheritedSegment>* segments)
    {
        std::size_t h0 = 2 * parent_ind, h1 = h0 + 1;
        bool second;               // the gamete gets h1 at `site`
        SiteIndex site = 0;
        if constexpr (requires { rec_policy_.transmission(std::as_const(storage_), parent_ind,
                                                          std::size_t{}); }) {
            Transmission t =
                rec_policy_.transmission(std::as_const(storage_), parent_ind, std::size_t{0});
            second = detail::second_at_site(t, 0, storage_.num_sites(), rng);
            site = t.site;
        } else {
            second = std::bernoulli_distribution(0.5)(rng);
        }
        constexpr bool suppresses = requires(std::vector<SiteIndex>& b) {
            rec_policy_.suppress(std::as_const(storage_), parent_ind, std::size_t{}, b); };
        if (!segments && site == 0 && !suppresses) {
            if (second) std::swap(h0, h1);
            rec_policy_(storage_, storage_, h0, h1, offspring_hap, rng);
        } else if constexpr (requires { rec_policy_.breakpoints(std::size_t{}, rng); }) {
            std::vector<SiteIndex> bps = rec_policy_.breakpoints(storage_.num_sites(), rng);
            if constexpr (suppresses)
                rec_policy_.suppress(std::as_const(storage_), parent_ind, std::size_t{0}, bps);
            if (detail::starts_with_second(second, site, bps)) std::swap(h0, h1);
            detail::copy_alternating(storage_, storage_, h0, h1, offspring_hap, bps);
            if (segments)
                detail::for_each_segment(bps, 0, storage_.num_sites(), h0, h1,
                                         [&](SiteIndex begin, SiteIndex end, std::size_t hap) {
                    segments->push_back({begin, end, hap});
                });
        } else {
            throw std::logic_error(segments
                ? "This recombination policy has no breakpoints(), so inherited segments are unknown"
                : "This recombination policy has no breakpoints(), so it can bias transmission "
                  "at site 0 only and cannot suppress crossovers");
        }
    }

    Storage                 storage_;
    MutationPolicy          mut_policy_;
    RecombPolicy            rec_policy_;
    FitnessPolicy           fit_policy_;
    AlleleTable&            allele_table_;
    std::shared_ptr<const int> table_usage_;  // lets GC detect shared tables
    std::vector<Individual> individuals_;
    std::vector<Individual> next_individuals_;  // of the offspring, if own_records_
    bool                    own_records_ = false;
    std::vector<Fitness>    fitness_cache_;
};

}  // namespace gensim
