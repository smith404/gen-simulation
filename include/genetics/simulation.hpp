// =============================================================================
// simulation.hpp — Simulation drivers.
//
// Two drivers are provided:
//
// 1. Simulation<PopType>  (original)
//    Lightweight, minimal.  Owns the RNG and generation counter.  Provides
//    a simple run(G, callback) loop.  Kept for backward compatibility.
//
// 2. AdvancedSimulation<PopType, SelectionPolicy>  (new)
//    Full-featured driver that integrates:
//      - Pluggable selection policies (see selection.hpp)
//      - SimulationEvents hooks (see events.hpp)
//      - DemographicSchedule with automatic population resize
//      - Selection on quantitative traits (see quantitative_trait.hpp)
//      - Demes with migration (see migration.hpp)
//      - Optional AncestryTracker (see ancestry.hpp)
//      - Optional tree-sequence recording (see tree_sequence.hpp)
//      - Periodic garbage collection
//      - Early-stop predicates
//
// Both are templated on the Population type which captures the storage
// backend and mutation/recombination/fitness policies.
//
// Thread-safety notes:
//   • Offspring production (steps 2–3) is embarrassingly parallel across
//     individuals.  Each thread needs its own RNG stream.
//   • Mutation (step 4) is per-haplotype and independent if AlleleTable is
//     thread-safe (see allele_table.hpp).
//   • Fitness evaluation (step 1) is read-only and trivially parallel.
// =============================================================================
#pragma once

#include "ancestry.hpp"
#include "demographics.hpp"
#include "life_history.hpp"
#include "events.hpp"
#include "gc.hpp"
#include "mating_system.hpp"
#include "migration.hpp"
#include "population.hpp"
#include "selection.hpp"
#include "tree_sequence.hpp"
#include "types.hpp"

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <functional>
#include <memory>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <string>
#include <vector>

namespace gensim {

// ── Callback type for per-generation reporting ──────────────────────────────
// Receives the generation number and a const reference to the population.
template <typename PopType>
using GenerationCallback = std::function<void(Generation, const PopType&)>;

// ── Simulation ──────────────────────────────────────────────────────────────
template <typename PopType>
class Simulation {
public:
    Simulation(PopType& population, std::uint64_t seed)
        : pop_{population}, rng_{seed}
    {}

    /// Run the simulation for `num_generations` generations, or until nobody
    /// is left.  If a callback is provided, it is invoked at the end of each
    /// generation (after offspring have replaced parents), unless there are none.
    void run(Generation num_generations,
             GenerationCallback<PopType> callback = nullptr)
    {
        for (Generation g = 0; g < num_generations && !extinct(); ++g) {
            step(gen_);
            if (callback && !extinct()) callback(gen_, pop_);
            ++gen_;
        }
    }

    /// Nobody is left: in some generation no individual had positive fitness.
    /// run() stops there.
    [[nodiscard]] bool extinct() const noexcept { return pop_.extinct(); }

    /// Execute a single generation step.  If nobody can reproduce, the
    /// population dies out: it is empty afterwards.
    void step(Generation g) {
        if (extinct()) return;
        const std::size_t N = pop_.offspring_size();

        // ── 1. Fitness evaluation ───────────────────────────────────────────
        pop_.compute_fitness();

        // ── 2–3. Selection & recombination ──────────────────────────────────
        // Prepare offspring buffer (no-op for Dense, clears back for Sparse).
        pop_.prepare_offspring_buffer();

        // Precompute a discrete distribution for parent selection so we don't
        // rebuild it for every individual.  This is O(N) space and O(N) build.
        const auto& fitness = pop_.fitness();
        if (std::none_of(fitness.begin(), fitness.end(), [](Fitness w) { return w > 0.0; })) {
            pop_.die_out();
            return;
        }
        auto parent_dist = make_selector(FitnessProportionate{}, fitness);

        for (std::size_t i = 0; i < N; ++i) {
            // Each offspring needs two haplotypes.  Each comes from one parent's
            // diploid genome, recombined.
            //
            // Parent for haplotype 0 of offspring i:
            std::size_t p0 = parent_dist(rng_);
            pop_.recombine(p0, 2 * i, rng_);

            // Parent for haplotype 1 of offspring i:
            std::size_t p1 = parent_dist(rng_);
            pop_.recombine(p1, 2 * i + 1, rng_);
            pop_.inherit(i, p0, p1, rng_);
        }

        // ── 4. Mutation ─────────────────────────────────────────────────────
        pop_.mutate(g, rng_);

        // ── 5. Advance (swap buffers) ───────────────────────────────────────
        pop_.advance();
    }

    [[nodiscard]] Generation generation() const noexcept { return gen_; }
    [[nodiscard]] PopType& population() noexcept { return pop_; }
    [[nodiscard]] const PopType& population() const noexcept { return pop_; }
    [[nodiscard]] const std::mt19937_64& rng() const noexcept { return rng_; }

    /// Continue from a saved point (see resume_checkpoint()).
    void restore(Generation gen, const std::mt19937_64& rng) {
        gen_ = gen;
        rng_ = rng;
    }

    // For several processor cores, see AdvancedSimulation::set_threads().

private:
    PopType&          pop_;
    std::mt19937_64   rng_;
    Generation        gen_ = 0;
};

// ─────────────────────────────────────────────────────────────────────────────
// AdvancedSimulation — full-featured driver with all the bells and whistles.
// ─────────────────────────────────────────────────────────────────────────────
//
// Template parameters:
//   PopType         — Population<Storage, Mut, Rec, Fit>
//   SelectionPolicy — callable (fitnesses, rng) → index  (default: FitnessProportionate)
//   MatingSystem    — callable (individuals, fitnesses, selection, rng)
//                     → ParentPair  (default: RandomMating).  The form without
//                     `selection` is accepted only with FitnessProportionate.
//
// Features over basic Simulation:
//   • Pluggable selection policy (instead of hardcoded fitness-proportionate)
//   • Pluggable mating system (sex-based, selfing, assortative, etc.)
//   • SimulationEvents hooks (pre/post each phase, early stop)
//   • DemographicSchedule integration (automatic N changes)
//   • Selection on traits, including moving optima and frequency dependence
//   • Demes connected by a migration matrix, with any mating system
//   • Optional AncestryTracker (pedigree recording)
//   • Optional recording of the genealogy of every site, for tskit
//   • Periodic GC for fixed/lost mutations
//   • Cumulative fitness offset tracking from GC
//
template <typename PopType,
          typename SelectionPolicy = FitnessProportionate,
          typename MatingSystem = RandomMating>
class AdvancedSimulation {
public:
    AdvancedSimulation(PopType& population,
                        std::uint64_t seed,
                        SelectionPolicy sel = SelectionPolicy{},
                        MatingSystem mate = MatingSystem{})
        : pop_{population}
        , rng_{seed}
        , sel_policy_{std::move(sel)}
        , mating_{std::move(mate)}
    {}

    // ── Configuration (fluent setters) ──────────────────────────────────────

    /// Attach an event handler bundle.
    AdvancedSimulation& set_events(SimulationEvents<PopType> ev) {
        events_ = std::move(ev);
        return *this;
    }

    /// Attach a demographic schedule.  Event generations count from the start
    /// of the simulation.  The population's size now is taken as its size
    /// before the first event.
    AdvancedSimulation& set_demographics(DemographicSchedule sched) {
        initial_N_  = pop_.size();
        demo_sched_ = std::move(sched);
        dynamics_.reset();
        return *this;
    }

    /// Let the population size follow from fitness instead of a schedule: see
    /// PopulationDynamics.  With demes, each has the capacity and regulates its
    /// own size, from the fitness of the individuals that live there; an empty
    /// deme stays empty.
    AdvancedSimulation& set_dynamics(PopulationDynamics dynamics) {
        dynamics.check();
        dynamics_   = dynamics;
        demo_sched_ = {};
        return *this;
    }

    /// Back to a constant size: that of the population now.
    AdvancedSimulation& clear_dynamics() {
        dynamics_.reset();
        return *this;
    }

    /// Select on quantitative traits.  In every generation, `model` computes the
    /// traits of all individuals (see Population::compute_traits()), and their
    /// fitness is multiplied by the value of `fitness`, which is either
    ///   fitness(individuals, i)          e.g. StabilizingTraitFitness,
    ///   fitness(individuals, i, g)       e.g. MovingOptimumFitness, or has
    ///   fitness.compute_adjustments(individuals)
    ///                                    e.g. FrequencyDependentFitness.
    ///
    /// The built-in trait models use sel_coeff as the effect on the trait, so
    /// the population should normally have NeutralFitness.  Otherwise the
    /// alleles also affect fitness directly.
    template <typename TraitModel, typename TraitFitness>
    AdvancedSimulation& set_trait_selection(TraitModel model, TraitFitness fitness) {
        trait_selection_ = [model = std::move(model), fitness = std::move(fitness)]
                           (PopType& pop, Generation g, std::mt19937_64& rng) {
            pop.compute_traits(model, rng);
            const std::vector<Individual>& inds = pop.individuals();
            std::vector<Fitness> w = pop.fitness();
            if constexpr (requires { fitness.compute_adjustments(inds); }) {
                const auto adjustments = fitness.compute_adjustments(inds);
                for (std::size_t i = 0; i < w.size(); ++i) w[i] *= adjustments[i];
            } else {
                for (std::size_t i = 0; i < w.size(); ++i) {
                    if constexpr (requires { fitness(inds, i, g); }) w[i] *= fitness(inds, i, g);
                    else                                             w[i] *= fitness(inds, i);
                }
            }
            pop.set_fitness(std::move(w));
        };
        return *this;
    }

    /// Divide the population into demes connected by migration.  Each offspring
    /// belongs to the deme of its slot, Individual::deme.  Its parents come from
    /// deme j with probability matrix(deme, j), and are both chosen within that
    /// deme by the mating system and selection policy.
    ///
    /// A deme that is empty, or where nobody can reproduce, sends no migrants;
    /// the others then take its share.  A deme that no such deme sends
    /// offspring to is empty from then on.
    AdvancedSimulation& set_migration(MigrationMatrix matrix) {
        if (matrix.num_demes() == 0 || !matrix.is_valid())
            throw std::invalid_argument("The rows of a migration matrix must be "
                                        "non-negative and sum to 1");
        migration_ = std::move(matrix);
        return *this;
    }

    /// The same, after assigning the individuals to demes.
    AdvancedSimulation& set_migration(const DemeAssignment& demes, MigrationMatrix matrix) {
        if (demes.total_size() != pop_.size() || demes.num_demes() != matrix.num_demes())
            throw std::invalid_argument("The demes do not match the population or the "
                                        "migration matrix");
        set_migration(std::move(matrix));
        for (std::size_t i = 0; i < pop_.size(); ++i)
            pop_.individuals()[i].deme = demes.deme_of(i);
        return *this;
    }

    /// Enable ancestry tracking.
    AdvancedSimulation& enable_ancestry(bool flag = true) {
        if (flag && !tracker_) tracker_.emplace();
        else if (!flag) tracker_.reset();
        return *this;
    }

    /// Let individuals live on from one step to the next: generations then
    /// overlap.  See life_history.hpp.  A survivor keeps its genome, without
    /// new mutations, and its record, a step older; it keeps its place too,
    /// unless the population shrinks below it or its deme has moved.
    ///
    /// Who survives is decided by random numbers of their own, which follow
    /// from `seed` and the generation.  Without survival the results are
    /// those without this call.
    AdvancedSimulation& set_survival(Survival survival, std::uint64_t seed = 0x5eed'a9e5ULL) {
        survival.check();
        survival_ = std::move(survival);
        survival_seed_ = seed;
        return *this;
    }
    [[nodiscard]] const std::optional<Survival>& survival() const noexcept { return survival_; }

    /// Record the genealogy of all sites and the mutations on it, from the next
    /// generation on.  This does not change the results.  See tree_sequence().
    /// `min_edges` is for TreeSequenceRecorder.
    ///
    /// The recombination policy must have breakpoints(), as the built-in ones
    /// do; otherwise the next step throws std::logic_error.
    AdvancedSimulation& enable_tree_sequence(bool flag = true, std::size_t min_edges = 100000) {
        if (!flag) trees_.reset();
        else if (!trees_) trees_.emplace(min_edges);
        return *this;
    }

    /// Set GC interval (0 = disabled).  GC runs after advance().
    AdvancedSimulation& set_gc_interval(Generation interval) {
        gc_interval_ = interval;
        return *this;
    }

    /// Use several processor cores for one simulation: fitness is computed and
    /// offspring are produced on `threads` threads (see hardware_threads()).
    /// 0, as at the start, means the single sequence of random numbers that
    /// every earlier version used.
    ///
    /// With 1 or more, offspring are produced in blocks of kOffspringBlock,
    /// each with random numbers of its own.  The results then differ from those
    /// with 0, but they are the same for every number of threads, 1 included.
    ///
    /// The fitness and recombination policies are called from several threads
    /// at once, for different individuals.  The built-in ones allow that; your
    /// own must not change anything the threads share.  Parents are chosen,
    /// inherit() is called and mutations are made on one thread, as always.
    AdvancedSimulation& set_threads(std::size_t threads) {
        threads_ = threads;
        return *this;
    }
    [[nodiscard]] std::size_t threads() const noexcept { return threads_; }

    /// Offspring that share a sequence of random numbers when set_threads() is
    /// used.  Part of what the results depend on.
    static constexpr std::size_t kOffspringBlock = 128;

    // ── Run ─────────────────────────────────────────────────────────────────

    /// Run for `num_generations` generations, or until should_stop says so or
    /// nobody is left.
    void run(Generation num_generations) {
        for (Generation g = 0; g < num_generations && !extinct(); ++g) {
            step(gen_);
            ++gen_;

            // Early stop check.
            if (events_.should_stop && events_.should_stop(gen_, pop_))
                break;
        }
    }

    /// Nobody is left: the size fell to 0 (see set_dynamics()), or nobody could
    /// reproduce, for lack of positive fitness or of a mate.  The generation
    /// in which that happened counts; run() stops after it.
    [[nodiscard]] bool extinct() const noexcept { return pop_.extinct(); }

    /// Execute a single generation step.  If there are no offspring, the
    /// population is empty afterwards, and the rest of the step and its hooks
    /// are left out.
    void step(Generation g) {
        if (extinct()) return;

        // ── Event: generation start ─────────────────────────────────────────
        if (events_.on_generation_start)
            events_.on_generation_start(g, pop_);

        // ── 1. Fitness evaluation ───────────────────────────────────────────
        pop_.compute_fitness(threads_);
        if (trait_selection_) trait_selection_(pop_, g, rng_);

        if (events_.on_post_fitness)
            events_.on_post_fitness(g, pop_);

        // ── Mutable pre-selection hook ──────────────────────────────────────
        if (events_.on_pre_selection_mut)
            events_.on_pre_selection_mut(g, pop_);

        // ── Overlapping generations: who would live on, and who breeds ──────
        const bool overlap = survival_ && (survival_->active() || survival_->fecundity);
        std::vector<double> chances;
        if (overlap) {
            const auto& w = pop_.fitness();
            const auto& who = pop_.individuals();
            chances.resize(who.size());
            for (std::size_t i = 0; i < who.size(); ++i) chances[i] = survival_->chance_of(who[i], w[i]);
            if (survival_->fecundity) {
                std::vector<Fitness> scaled = w;
                for (std::size_t i = 0; i < who.size(); ++i) scaled[i] *= std::max(0.0, survival_->fecundity(who[i]));
                pop_.set_fitness(std::move(scaled));
            }
        }

        // ── Demographics: set the number of offspring ───────────────────────
        // The current parents produce however many offspring the schedule asks
        // for, so a size change needs no resampling of genotypes.
        // Or the size follows from fitness.
        const auto& fit = pop_.fitness();
        const auto& inds = pop_.individuals();
        if (dynamics_)
            regulate(inds, fit);
        else if (!demo_sched_.empty())
            pop_.set_offspring_size(demo_sched_.size_at(g, initial_N_), rng_);

        // ── 2–3. Selection & recombination ──────────────────────────────────
        // The mating system combines the selection policy with biological
        // constraints (sex, selfing, assortative, etc.).  Where nobody can
        // reproduce, there are no offspring.
        std::function<ParentPair(std::size_t)> next_parents;
        if (pop_.offspring_size() > 0) {
            if (migration_) {
                next_parents = prepare_demes(inds, fit);
            } else {
                try {
                    next_parents = [draw = prepare_mating(inds, fit), this](std::size_t) mutable {
                        return draw(rng_);
                    };
                } catch (const ExtinctionError&) {
                    pop_.set_offspring_records({});
                }
            }
        }
        // Slot i of the next generation is the survivor source[i], or a newborn.
        std::vector<std::size_t> source;
        if (overlap) source = choose_survivors(g, chances);
        const std::size_t N = pop_.offspring_size();
        if (N == 0) {
            pop_.die_out();
            if (trees_) trees_->clear();
            return;
        }
        pop_.prepare_offspring_buffer();

        if (tracker_) tracker_->begin_generation(g);
        std::vector<InheritedSegment> segments[2];
        if (trees_) trees_->begin(pop_, g);
        if (overlap) pop_.begin_overlap();

        if (threads_ > 0) produce_in_blocks(N, next_parents, source);
        else for (std::size_t i = 0; i < N; ++i) {
            if (overlap && source[i] != kNewborn) {
                pop_.copy_genome(source[i], i);
                survived(i, source[i]);
                continue;
            }
            if (overlap) pop_.newborn_record(i);
            ParentPair pair = next_parents(i);
            std::size_t p0 = pair.parent0;
            std::size_t p1 = pair.parent1;

            if (pair.clonal) {
                pop_.clone(p0, i);
                if (trees_)
                    for (std::size_t k = 0; k < 2; ++k)
                        segments[k] = {{0, pop_.storage().num_sites(), 2 * p0 + k}};
            } else {
                for (std::size_t k = 0; k < 2; ++k) {
                    segments[k].clear();
                    pop_.recombine(k ? p1 : p0, 2 * i + k, rng_, trees_ ? &segments[k] : nullptr);
                }
            }
            // What is passed on outside the genome, if the policy does that.
            pop_.inherit(i, p0, pair.clonal ? p0 : p1, rng_);
            if (trees_)
                for (std::size_t k = 0; k < 2; ++k) trees_->add(pop_, 2 * i + k, segments[k]);

            // Record ancestry if tracking is enabled.
            if (tracker_) {
                tracker_->record_birth(i, p0, p1);
            }
        }

        if (events_.on_post_recombination)
            events_.on_post_recombination(g, pop_);

        // ── 4. Mutation ─────────────────────────────────────────────────────
        pop_.mutate(g, rng_);
        // Those who lived on are not born again: they have no new mutations.
        for (std::size_t i = 0; i < source.size(); ++i)
            if (source[i] != kNewborn) pop_.copy_genome(source[i], i);
        if (trees_) trees_->add_mutations(pop_);

        if (events_.on_post_mutation)
            events_.on_post_mutation(g, pop_);

        // ── 5. Advance (swap buffers) ───────────────────────────────────────
        pop_.advance();

        // ── GC (if enabled) ─────────────────────────────────────────────────
        if (gc_interval_ > 0 && (g + 1) % gc_interval_ == 0) {
            auto result = gc_sweep(pop_.storage(), pop_.alleles(), g + 1);
            fitness_offset_ += result.fitness_offset;
            total_lost_ += result.lost_count;
            total_substitutions_.insert(total_substitutions_.end(),
                result.substitutions.begin(), result.substitutions.end());
        }

        // After GC, which resets fixed neutral alleles to the reference: in the
        // genealogy they remain mutations.
        if (trees_) trees_->end(pop_);

        // ── Mutable post-advance hook ───────────────────────────────────────
        if (events_.on_post_advance_mut)
            events_.on_post_advance_mut(g, pop_);

        // ── Event: generation end ───────────────────────────────────────────
        if (events_.on_generation_end)
            events_.on_generation_end(g, pop_);
    }

    // ── Accessors ───────────────────────────────────────────────────────────
    [[nodiscard]] Generation generation() const noexcept { return gen_; }
    [[nodiscard]] PopType& population() noexcept { return pop_; }
    [[nodiscard]] const PopType& population() const noexcept { return pop_; }

    /// Population size before the first event of the demographic schedule.
    [[nodiscard]] std::size_t initial_size() const noexcept { return initial_N_; }

    /// Continue from a saved point (see resume_checkpoint()).  Ancestry records,
    /// the tree sequence and GC totals start afresh.
    void restore(Generation gen, const std::mt19937_64& rng, std::size_t initial_N) {
        gen_       = gen;
        rng_       = rng;
        initial_N_ = initial_N;
        if (tracker_) tracker_->clear();
        if (trees_) trees_->clear();
        fitness_offset_ = 0.0;
        total_lost_     = 0;
        total_substitutions_.clear();
    }

    [[nodiscard]] const SelectionPolicy& selection_policy() const noexcept { return sel_policy_; }
    [[nodiscard]] SelectionPolicy& selection_policy() noexcept { return sel_policy_; }
    [[nodiscard]] MatingSystem& mating_system() noexcept { return mating_; }
    [[nodiscard]] const MatingSystem& mating_system() const noexcept { return mating_; }
    [[nodiscard]] std::mt19937_64& rng() noexcept { return rng_; }
    [[nodiscard]] const std::mt19937_64& rng() const noexcept { return rng_; }

    /// Lost alleles freed by GC so far (stays 0 if the AlleleTable is shared
    /// with another Population; see gc_sweep_shared()).
    [[nodiscard]] std::size_t lost_count() const noexcept { return total_lost_; }

    /// Summed sel_coeff of fixed alleles.  Informational: those alleles are
    /// still in the genotypes, so do not add this to fitness.
    [[nodiscard]] double fitness_offset() const noexcept { return fitness_offset_; }
    [[nodiscard]] const std::vector<Substitution>& substitutions() const noexcept {
        return total_substitutions_;
    }

    /// Access the ancestry tracker (nullptr if not enabled).
    [[nodiscard]] AncestryTracker* ancestry() noexcept {
        return tracker_ ? &(*tracker_) : nullptr;
    }
    [[nodiscard]] const AncestryTracker* ancestry() const noexcept {
        return tracker_ ? &(*tracker_) : nullptr;
    }

    /// The genealogy of the individuals alive now, since enable_tree_sequence().
    /// Valid until the next generation.  Write it with write_trees().
    [[nodiscard]] const TreeSequence& tree_sequence() {
        if (!trees_) throw std::logic_error("Call enable_tree_sequence() before running the simulation");
        if (extinct()) throw std::logic_error("The population is extinct: it has no genealogy");
        return trees_->tree_sequence(pop_, gen_);
    }

    [[nodiscard]] SimulationEvents<PopType>& events() noexcept { return events_; }

private:
    // Callable (rng) → ParentPair for one generation's offspring.
    auto prepare_mating(const std::vector<Individual>& inds,
                        const std::vector<Fitness>& fit)
    {
        if constexpr (requires { mating_.prepare(inds, fit, sel_policy_, rng_); }) {
            return mating_.prepare(inds, fit, sel_policy_, rng_);
        } else if constexpr (requires { mating_(inds, fit, sel_policy_, rng_); }) {
            return [this, &inds, &fit](std::mt19937_64& rng) -> ParentPair {
                return mating_(inds, fit, sel_policy_, rng);
            };
        } else {
            static_assert(std::same_as<SelectionPolicy, FitnessProportionate>,
                "This mating system does not accept a selection policy, so the "
                "policy would be ignored.  Give it an operator()(individuals, "
                "fitnesses, selection, rng).");
            return [this, &inds, &fit](std::mt19937_64& rng) -> ParentPair {
                return mating_(inds, fit, rng);
            };
        }
    }

    static constexpr std::size_t kNewborn = std::numeric_limits<std::size_t>::max();

    /// For every slot of the next generation, the individual that lives on in
    /// it, or kNewborn.  A survivor keeps its slot if that is still there and
    /// still of its deme.  Where nobody can be a parent, the survivors are the
    /// next generation.
    std::vector<std::size_t> choose_survivors(Generation g, const std::vector<double>& chances) {
        const auto& who = pop_.individuals();
        std::mt19937_64 rng(detail::block_seed(survival_seed_, g));
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        std::vector<char> lives(who.size());
        for (std::size_t i = 0; i < who.size(); ++i) lives[i] = unit(rng) < chances[i];     // one number each, whoever lives

        if (pop_.offspring_size() == 0 && !migration_) {
            std::vector<Individual> records;
            std::vector<std::size_t> source;
            for (std::size_t i = 0; i < who.size(); ++i)
                if (lives[i]) { records.push_back(who[i]); source.push_back(i); }
            pop_.set_offspring_records(std::move(records));
            return source;
        }
        const std::size_t N = pop_.offspring_size();
        const auto& next = pop_.offspring_individuals();
        std::vector<std::size_t> source(N, kNewborn);
        for (std::size_t i = 0; i < std::min(N, who.size()); ++i)
            if (lives[i] && next[i].deme == who[i].deme) source[i] = i;
        return source;
    }

    /// Slot `i` is the individual `from`, who lived on: its genome is there.
    void survived(std::size_t i, std::size_t from) {
        pop_.keep_record(from, i);
        if (trees_) {
            std::vector<InheritedSegment> whole;
            for (std::size_t k = 0; k < 2; ++k) {
                whole = {{0, pop_.storage().num_sites(), 2 * from + k}};
                trees_->add(pop_, 2 * i + k, whole);
            }
        }
        if (tracker_) tracker_->record_birth(i, from, from);
    }

    // Offspring made by several threads: see set_threads().
    void produce_in_blocks(std::size_t N, std::function<ParentPair(std::size_t)>& next_parents,
                           const std::vector<std::size_t>& source) {
        auto lives = [&](std::size_t i) { return !source.empty() && source[i] != kNewborn; };
        std::vector<ParentPair> parents(N);
        for (std::size_t i = 0; i < N; ++i) if (!lives(i)) parents[i] = next_parents(i);
        const std::uint64_t seed = rng_();
        std::vector<std::vector<InheritedSegment>> segments(trees_ ? 2 * N : 0);

        pop_.begin_parallel_offspring();
        detail::for_each_block(N, kOffspringBlock, threads_,
                               [&](std::size_t block, std::size_t begin, std::size_t end) {
            std::mt19937_64 rng(detail::block_seed(seed, block));
            for (std::size_t i = begin; i < end; ++i) {
                const ParentPair& pair = parents[i];
                if (lives(i)) {
                    pop_.copy_genome(source[i], i);
                } else if (pair.clonal) {
                    pop_.clone(pair.parent0, i);
                    if (trees_)
                        for (std::size_t k = 0; k < 2; ++k)
                            segments[2 * i + k] = {{0, pop_.storage().num_sites(), 2 * pair.parent0 + k}};
                } else {
                    for (std::size_t k = 0; k < 2; ++k)
                        pop_.recombine(k ? pair.parent1 : pair.parent0, 2 * i + k, rng,
                                       trees_ ? &segments[2 * i + k] : nullptr);
                }
            }
        });
        pop_.end_parallel_offspring();

        for (std::size_t i = 0; i < N; ++i) {
            if (lives(i)) { survived(i, source[i]); continue; }
            if (!source.empty()) pop_.newborn_record(i);
            const ParentPair& pair = parents[i];
            pop_.inherit(i, pair.parent0, pair.clonal ? pair.parent0 : pair.parent1, rng_);
            if (trees_)
                for (std::size_t k = 0; k < 2; ++k) trees_->add(pop_, 2 * i + k, segments[2 * i + k]);
            if (tracker_) tracker_->record_birth(i, pair.parent0, pair.parent1);
        }
    }

    // The number of offspring that follows from fitness, for the population or
    // for every deme, with records taken from the individuals there.
    void regulate(const std::vector<Individual>& inds, const std::vector<Fitness>& fit) {
        if (!migration_) {
            const std::size_t n = dynamics_->next_size(fit, rng_);
            if (n == 0)                 pop_.set_offspring_records({});
            else if (n != inds.size())  pop_.set_offspring_records(detail::resample_records(inds, n, rng_));
            return;
        }
        const std::size_t D = migration_->num_demes();
        std::vector<std::vector<Individual>> members(D);
        std::vector<std::vector<Fitness>>    fitness(D);
        for (std::size_t i = 0; i < inds.size(); ++i) {
            if (inds[i].deme >= D)
                throw std::invalid_argument("Individual::deme is not one of the demes "
                                            "of the migration matrix");
            members[inds[i].deme].push_back(inds[i]);
            fitness[inds[i].deme].push_back(fit[i]);
        }
        std::vector<Individual> next;
        for (std::size_t d = 0; d < D; ++d) {
            const std::size_t n = dynamics_->next_size(fitness[d], rng_);
            if (n == 0) continue;
            std::vector<Individual> records = n == members[d].size()
                ? std::move(members[d]) : detail::resample_records(members[d], n, rng_);
            next.insert(next.end(), std::make_move_iterator(records.begin()),
                        std::make_move_iterator(records.end()));
        }
        pop_.set_offspring_records(std::move(next));
    }

    // Parents of each offspring when there are demes.  Offspring that have no
    // deme to come from are taken off the population's list.  Everything that
    // can fail happens here, before any offspring is produced.
    std::function<ParentPair(std::size_t)>
    prepare_demes(const std::vector<Individual>& inds, const std::vector<Fitness>& fit)
    {
        struct Deme {
            std::vector<std::size_t> members;      // indices in the population
            std::vector<Individual>  inds;
            std::vector<Fitness>     fit;
            std::function<ParentPair(std::mt19937_64&)> draw;
        };
        const std::size_t D = migration_->num_demes();
        auto demes = std::make_shared<std::vector<Deme>>(D);
        auto deme_of = [D](const Individual& ind) {
            if (ind.deme >= D)
                throw std::invalid_argument("Individual::deme is not one of the demes "
                                            "of the migration matrix");
            return ind.deme;
        };
        for (std::size_t i = 0; i < inds.size(); ++i)
            (*demes)[deme_of(inds[i])].members.push_back(i);

        // Demes that send nobody: empty, or found below to have no parents.
        std::vector<bool> barren(D);
        for (std::size_t j = 0; j < D; ++j) barren[j] = (*demes)[j].members.empty();

        // Where each offspring's parents live.  Begun again whenever a deme
        // that was chosen turns out to have no parents.
        const std::vector<Individual>& children = pop_.offspring_individuals();
        std::vector<std::size_t> source, born;         // born: which children, if not all
        for (bool settled = false; !settled;) {
            settled = true;
            source.clear();
            born.clear();
            std::vector<std::optional<std::discrete_distribution<std::size_t>>> sources(D);
            std::vector<bool> orphaned(D, false);
            for (std::size_t k = 0; k < children.size(); ++k) {
                const DemeID d = deme_of(children[k]);
                if (!sources[d] && !orphaned[d]) {
                    std::vector<double> weights(D);
                    double total = 0.0;
                    for (std::size_t j = 0; j < D; ++j)
                        if (!barren[j])
                            total += weights[j] = migration_->get(d, static_cast<DemeID>(j));
                    if (total > 0.0) sources[d].emplace(weights.begin(), weights.end());
                    else             orphaned[d] = true;
                }
                if (orphaned[d]) continue;
                source.push_back((*sources[d])(rng_));
                born.push_back(k);
            }

            std::vector<bool> needed(D, false);
            for (const std::size_t j : source) needed[j] = true;
            for (std::size_t j = 0; j < D; ++j) {
                Deme& deme = (*demes)[j];
                if (!needed[j] || deme.draw) continue;
                if (deme.inds.empty())
                    for (const std::size_t i : deme.members) {
                        deme.inds.push_back(inds[i]);
                        deme.fit.push_back(fit[i]);
                    }
                try {
                    deme.draw = prepare_mating(deme.inds, deme.fit);
                } catch (const ExtinctionError&) {
                    barren[j] = true;
                    settled = false;
                }
            }
        }
        if (born.size() < children.size()) {
            std::vector<Individual> records;
            for (const std::size_t k : born) records.push_back(children[k]);
            pop_.set_offspring_records(std::move(records));
        }

        return [this, demes, source = std::move(source)](std::size_t i) {
            Deme& deme = (*demes)[source[i]];
            ParentPair pair = deme.draw(rng_);
            pair.parent0 = deme.members[pair.parent0];
            pair.parent1 = deme.members[pair.parent1];
            return pair;
        };
    }

    PopType&                       pop_;
    std::mt19937_64                rng_;
    SelectionPolicy                sel_policy_;
    MatingSystem                   mating_;
    Generation                     gen_ = 0;

    SimulationEvents<PopType>      events_;
    DemographicSchedule            demo_sched_;
    std::optional<PopulationDynamics> dynamics_;
    std::size_t                    initial_N_ = 0;  // size before its first event
    std::function<void(PopType&, Generation, std::mt19937_64&)> trait_selection_;
    std::optional<MigrationMatrix> migration_;
    std::optional<Survival>        survival_;
    std::uint64_t                  survival_seed_ = 0;
    std::optional<AncestryTracker> tracker_;
    std::optional<TreeSequenceRecorder<std::remove_cvref_t<
        decltype(std::declval<PopType&>().storage())>>> trees_;
    Generation                     gc_interval_ = 0;
    std::size_t                    threads_ = 0;       // 0: one sequence of random numbers
    double                         fitness_offset_ = 0.0;
    std::size_t                    total_lost_ = 0;
    std::vector<Substitution>      total_substitutions_;
};

}  // namespace gensim
