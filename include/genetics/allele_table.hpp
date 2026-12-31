// =============================================================================
// allele_table.hpp — Global registry that maps AlleleID → metadata.
//
// Two ways to register an allele:
//   new_allele()    permanent ID.  Never reused, never removed by GC.  Use it
//                   for alleles you hold on to or key external data by.
//   new_mutation()  recyclable ID.  Once gc_sweep() finds the allele lost, its
//                   slot may be handed to a later mutation.  The built-in
//                   infinite-alleles mutation policies use this.
// Without GC, no ID is ever reused.
//
// Thread-safety note: registering alleles modifies the table.  If you
// parallelise offspring production across threads, either
//   (a) give each thread a local AlleleTable and merge post-generation, or
//   (b) protect new_allele() / new_mutation() with a mutex.
// The single-threaded path shown here is lock-free.
// =============================================================================
#pragma once

#include "types.hpp"

#include <cstdint>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gensim {

// ── Per-allele metadata ─────────────────────────────────────────────────────
struct AlleleInfo {
    Generation  origin_gen   = 0;       // generation the allele first appeared
    Fitness     sel_coeff    = 0.0;     // selection coefficient (0 = neutral)
    double      dominance_h  = 0.5;    // dominance coefficient (0=recessive, 0.5=codominant, 1=dominant)
    std::string label        = {};     // optional human-readable tag
};

// ── Slot state ──────────────────────────────────────────────────────────────
enum class AlleleState : std::uint8_t {
    Permanent = 0,   // ID is never reused
    Active    = 1,   // recyclable once lost
    Free      = 2    // lost; slot awaits reuse
};

// ── AlleleTable ─────────────────────────────────────────────────────────────
// Stores metadata for every allele ever created.  AlleleID 0 is always the
// reference allele and is inserted in the constructor.
class AlleleTable {
public:
    explicit AlleleTable(std::size_t reserve_hint = 4096) {
        entries_.reserve(reserve_hint);
        // ID 0 = reference / ancestral allele.
        entries_.push_back(AlleleInfo{0, 0.0, 0.5, "ref"});
        states_.push_back(AlleleState::Permanent);
    }

    // ── Create a new allele with a permanent, never-reused ID ───────────────
    [[nodiscard]] AlleleID new_allele(AlleleInfo info) {
        return append(std::move(info), AlleleState::Permanent);
    }

    // ── Create a new allele whose ID may be reused after it is lost ─────────
    [[nodiscard]] AlleleID new_mutation(AlleleInfo info) {
        if (free_.empty()) return append(std::move(info), AlleleState::Active);
        AlleleID id = free_.back();
        free_.pop_back();
        entries_[id] = std::move(info);
        states_[id]  = AlleleState::Active;
        return id;
    }

    /// Make IDs [0, count) valid and permanent, adding neutral entries as
    /// needed.  For models with a fixed set of allele IDs (finite alleles).
    void ensure_permanent(std::size_t count) {
        for (std::size_t i = 0; i < count && i < states_.size(); ++i) {
            if (states_[i] == AlleleState::Free)
                std::erase(free_, static_cast<AlleleID>(i));
            states_[i] = AlleleState::Permanent;
        }
        while (entries_.size() < count) append({}, AlleleState::Permanent);
    }

    // ── Garbage-collection support (see gc.hpp) ─────────────────────────────

    /// Free every Active allele with present[id] == 0; returns how many.
    /// `present` must cover all populations that use this table.
    std::size_t release_absent(const std::vector<std::uint8_t>& present) {
        std::size_t released = 0;
        // Descending, so that the lowest free ID is reused first.
        for (std::size_t i = entries_.size(); i-- > 1;) {
            if (states_[i] != AlleleState::Active) continue;
            if (i >= present.size() || present[i]) continue;
            entries_[i] = AlleleInfo{};
            states_[i]  = AlleleState::Free;
            free_.push_back(static_cast<AlleleID>(i));
            ++released;
        }
        return released;
    }

    /// Keep this allele's metadata for good (e.g. it is a substitution).
    void make_permanent(AlleleID id) {
        if (states_.at(id) == AlleleState::Active)
            states_[id] = AlleleState::Permanent;
    }

    /// Note a fixed allele that stays in the genotypes.  Returns true the
    /// first time a given (site, allele) is seen, so it is reported once.
    bool record_retained_fixation(SiteIndex site, AlleleID id) {
        return retained_.emplace(site, id).second;
    }

    [[nodiscard]] AlleleState state(AlleleID id) const { return states_.at(id); }
    [[nodiscard]] const std::vector<AlleleID>& free_ids() const noexcept { return free_; }
    [[nodiscard]] const std::set<std::pair<SiteIndex, AlleleID>>&
    retained_fixations() const noexcept { return retained_; }

    /// Replace the whole table (used when loading a checkpoint).
    void restore(std::vector<AlleleInfo> entries,
                 std::vector<AlleleState> states,
                 std::vector<AlleleID> free_ids,
                 std::set<std::pair<SiteIndex, AlleleID>> retained)
    {
        bool ok = !entries.empty() && entries.size() == states.size() &&
                  states[0] == AlleleState::Permanent;
        std::vector<std::uint8_t> listed(entries.size(), 0);
        for (AlleleID id : free_ids) {
            ok = ok && id < states.size() && states[id] == AlleleState::Free &&
                 !listed[id];
            if (!ok) break;
            listed[id] = 1;
        }
        if (!ok) throw std::runtime_error("Inconsistent allele table data");
        entries_  = std::move(entries);
        states_   = std::move(states);
        free_     = std::move(free_ids);
        retained_ = std::move(retained);
    }

    // ── Usage tracking ──────────────────────────────────────────────────────
    // Each Population holds a token, so GC can tell when a table is shared and
    // one population alone cannot show that an allele is lost.
    [[nodiscard]] std::shared_ptr<const int> usage_token() const noexcept { return users_.token; }
    [[nodiscard]] std::size_t num_populations() const noexcept {
        return static_cast<std::size_t>(users_.token.use_count() - 1);
    }

    // ── Query (size() counts slots, including free ones) ───────────────────────────────────────────────────────────────
    [[nodiscard]] const AlleleInfo& operator[](AlleleID id) const noexcept {
        return entries_[id];
    }

    [[nodiscard]] AlleleInfo& operator[](AlleleID id) noexcept {
        return entries_[id];
    }

    [[nodiscard]] std::size_t size() const noexcept {
        return entries_.size();
    }

private:
    // Users belong to one table object, so copies start with their own count.
    struct Users {
        std::shared_ptr<const int> token = std::make_shared<const int>(0);
        Users() = default;
        Users(const Users&) : Users() {}
        Users& operator=(const Users&) noexcept { return *this; }
    };

    AlleleID append(AlleleInfo info, AlleleState st) {
        AlleleID id = static_cast<AlleleID>(entries_.size());
        entries_.push_back(std::move(info));
        states_.push_back(st);
        return id;
    }

    std::vector<AlleleInfo>  entries_;
    std::vector<AlleleState> states_;   // parallel to entries_
    std::vector<AlleleID>    free_;     // reusable slots
    std::set<std::pair<SiteIndex, AlleleID>> retained_;
    Users                    users_;
};

}  // namespace gensim
