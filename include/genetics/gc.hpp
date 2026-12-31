// =============================================================================
// gc.hpp — Garbage collection for fixed and lost mutations.
//
// Most mutations are soon lost by drift and a few reach fixation.  A sweep
// deals with both:
//
//   - Lost (freq 0): the allele is in no haplotype.  It is counted and its
//     AlleleTable slot is freed for reuse by a later mutation, which is what
//     keeps the table from growing without bound.
//
//   - Fixed (freq 2N): recorded as a Substitution, once.  Its table entry is
//     kept so the record stays meaningful.  If the allele is neutral, its site
//     is reset to kRefAllele.  If it has an effect (sel_coeff != 0) it STAYS in
//     the genotypes, because removing it would change fitness and trait values.
//
// Only alleles from AlleleTable::new_mutation() are freed or reset; those from
// new_allele() (and finite-alleles states) are permanent.  With the built-in
// fitness and trait models, sweeping does not change simulation results.
//
// Call a sweep every 10–50 generations, after advance(): it looks only at the
// current generation, so alleles present only in the offspring buffer would be
// taken for lost.
//
// Shared tables: when several Populations use one AlleleTable, gc_sweep() on
// one of them handles fixations but frees nothing (lost_checked == false).
// Use gc_sweep_shared() with all of their storages instead.
// =============================================================================
#pragma once

#include "allele_table.hpp"
#include "concepts.hpp"
#include "dense_haplotypes.hpp"
#include "sparse_variants.hpp"
#include "types.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace gensim {

// ── Substitution record ─────────────────────────────────────────────────────
/// Represents a mutation that reached fixation.
struct Substitution {
    AlleleID   allele_id;
    SiteIndex  site;
    Generation fixation_gen;   // generation of the sweep that detected it
};

// ── GC result ───────────────────────────────────────────────────────────────
struct GCResult {
    std::size_t                 lost_count   = 0;   // lost alleles freed by this sweep
    std::size_t                 fixed_count  = 0;   // newly detected fixations
    /// Sum of sel_coeff over newly fixed alleles.  Informational: these alleles
    /// are still in the genotypes, so do NOT add this to fitness.
    double                      fitness_offset = 0.0;
    std::vector<Substitution>   substitutions;      // newly fixed mutations
    bool                        lost_checked = true; // false: table is shared, lost alleles not checked
};

namespace detail {

/// Record a fixed allele.  Returns true if its site should be reset to ref.
inline bool handle_fixation(GCResult& result, AlleleTable& table, AlleleID id,
                            SiteIndex site, Generation gen, bool can_reset)
{
    const bool   known = id < table.size();
    const double s     = known ? table[id].sel_coeff : 0.0;
    const bool   reset = can_reset && known && s == 0.0 &&
                         table.state(id) == AlleleState::Active;

    if (known) table.make_permanent(id);
    if (reset || table.record_retained_fixation(site, id)) {
        result.substitutions.push_back(Substitution{id, site, gen});
        result.fitness_offset += s;
        ++result.fixed_count;
    }
    return reset;
}

/// Detect and process fixed alleles in one storage.
template <typename Storage>
void sweep_fixed(Storage& storage, AlleleTable& table, Generation gen,
                 GCResult& result)
{
    const std::size_t H = storage.num_haplotypes();
    if (H == 0) return;

    if constexpr (std::same_as<Storage, SparseVariants>) {
        std::erase_if(storage.variants(), [&](const Variant& v) {
            const AlleleID first = v.alleles[0];
            for (AlleleID a : v.alleles)
                if (a != first) return false;
            // Monomorphic: drop all-ref records and resettable fixations.
            return first == kRefAllele ||
                   handle_fixation(result, table, first, v.pos, gen, true);
        });
    } else {
        constexpr bool can_reset = PointerAccessStorage<Storage>;
        const std::size_t L = storage.num_sites();
        for (std::size_t s = 0; s < L; ++s) {
            const AlleleID first = storage.get(0, s);
            if (first == kRefAllele) continue;

            bool all_same = true;
            for (std::size_t h = 1; h < H; ++h) {
                if (storage.get(h, s) != first) { all_same = false; break; }
            }
            if (!all_same) continue;

            const bool reset =
                handle_fixation(result, table, first, s, gen, can_reset);
            if constexpr (can_reset) {
                if (reset)
                    for (std::size_t h = 0; h < H; ++h)
                        storage.hap_ptr(h)[s] = kRefAllele;
            }
        }
    }
}

/// Set present[id] for every allele in the current generation.
template <typename Storage>
void mark_present(const Storage& storage, std::vector<std::uint8_t>& present)
{
    auto mark = [&](AlleleID a) { if (a < present.size()) present[a] = 1; };

    if constexpr (std::same_as<Storage, SparseVariants>) {
        for (const auto& v : storage.variants())
            for (AlleleID a : v.alleles) mark(a);
    } else {
        const std::size_t H = storage.num_haplotypes();
        const std::size_t L = storage.num_sites();
        for (std::size_t h = 0; h < H; ++h)
            for (std::size_t s = 0; s < L; ++s) mark(storage.get(h, s));
    }
}

}  // namespace detail

// =============================================================================
// Sweep every storage that uses one shared AlleleTable.
// =============================================================================
/// `storages` must list ALL storages using `table`; an allele found in none of
/// them is treated as lost.  A fixation is reported per storage if neutral;
/// one that is retained is reported once per table.
template <typename Storage>
requires ElementAccessStorage<Storage>
[[nodiscard]] GCResult gc_sweep_shared(const std::vector<Storage*>& storages,
                                       AlleleTable& table,
                                       Generation current_gen)
{
    GCResult result;
    for (Storage* st : storages)
        detail::sweep_fixed(*st, table, current_gen, result);

    std::vector<std::uint8_t> present(table.size(), 0);
    for (const Storage* st : storages) detail::mark_present(*st, present);
    result.lost_count = table.release_absent(present);
    return result;
}

// =============================================================================
// Sweep a single population's storage — any ElementAccessStorage backend.
// =============================================================================
template <typename Storage>
requires ElementAccessStorage<Storage>
[[nodiscard]] GCResult gc_sweep(Storage& storage,
                                AlleleTable& table,
                                Generation current_gen)
{
    if (table.num_populations() <= 1)
        return gc_sweep_shared(std::vector<Storage*>{&storage}, table, current_gen);

    GCResult result;
    result.lost_checked = false;
    detail::sweep_fixed(storage, table, current_gen, result);
    return result;
}

inline GCResult gc_sweep_dense(DenseHaplotypes& storage, AlleleTable& table,
                               Generation current_gen)
{
    return gc_sweep(storage, table, current_gen);
}

inline GCResult gc_sweep_sparse(SparseVariants& storage, AlleleTable& table,
                                Generation current_gen)
{
    return gc_sweep(storage, table, current_gen);
}

}  // namespace gensim
