// =============================================================================
// dense_haplotypes.hpp — Contiguous-memory haplotype storage backend.
//
// Layout: a flat std::vector<AlleleID> of shape (2*N, L) stored in row-major
// order.  Each row is one haploid chromosome; individual i owns rows 2*i and
// 2*i+1.  This layout is cache-friendly for per-haplotype operations
// (recombination, mutation) and allows block copies via std::memcpy.
//
// Double-buffering: two identically-sized buffers are maintained.  Offspring
// are written into the "back" buffer while parents are read from the "front".
// At generation end, swap_buffers() makes the offspring the new parents.
// =============================================================================
#pragma once

#include "types.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>     // std::memcpy
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gensim {

class DenseHaplotypes {
public:
    // ── Construction ────────────────────────────────────────────────────────
    // N = number of diploid individuals, L = number of sites.
    DenseHaplotypes() = default;

    DenseHaplotypes(std::size_t num_individuals, std::size_t num_sites)
        : n_{num_individuals}, back_n_{num_individuals}, l_{num_sites}
    {
        const std::size_t total = 2 * n_ * l_;
        front_.assign(total, kRefAllele);   // all ancestral
        back_.assign(total, kRefAllele);
    }

    // ── HaplotypeStorage concept interface ──────────────────────────────────

    [[nodiscard]] std::size_t num_individuals() const noexcept { return n_; }
    [[nodiscard]] std::size_t num_sites()       const noexcept { return l_; }
    [[nodiscard]] std::size_t num_haplotypes()  const noexcept { return 2 * n_; }

    /// Haplotypes in the BACK (offspring) buffer.  Differs from
    /// num_haplotypes() only while the population size is changing.
    [[nodiscard]] std::size_t num_offspring_haplotypes() const noexcept { return 2 * back_n_; }

    /// Pointer to the first site of haplotype `hap` in the FRONT (parent) buffer.
    [[nodiscard]] const AlleleID* hap_ptr(std::size_t hap) const noexcept {
        assert(hap < 2 * n_);
        return front_.data() + hap * l_;
    }

    [[nodiscard]] AlleleID* hap_ptr(std::size_t hap) {
        assert(hap < 2 * n_);
        if (watch_.active) [[unlikely]] save_original(hap);
        return front_.data() + hap * l_;
    }

    /// Pointer into the BACK (offspring) buffer — used during offspring creation.
    [[nodiscard]] AlleleID* offspring_hap_ptr(std::size_t hap) noexcept {
        assert(hap < 2 * back_n_);
        if (!watch_.written.empty()) watch_.written[hap] = 1;
        return back_.data() + hap * l_;
    }

    [[nodiscard]] const AlleleID* offspring_hap_ptr(std::size_t hap) const noexcept {
        assert(hap < 2 * back_n_);
        return back_.data() + hap * l_;
    }

    /// The genotypes of these individuals only, e.g. a sample.
    [[nodiscard]] DenseHaplotypes select(const std::vector<std::size_t>& individuals) const {
        DenseHaplotypes out(individuals.size(), l_);
        for (std::size_t i = 0; i < individuals.size(); ++i)
            for (std::size_t k = 0; k < 2; ++k)
                std::copy_n(hap_ptr(2 * individuals.at(i) + k), l_, out.hap_ptr(2 * i + k));
        return out;
    }

    // ── Element-access API (satisfies ElementAccessStorage concept) ────────
    // These wrappers provide uniform per-element access so that generic
    // algorithms written against ElementAccessStorage compile for Dense
    // without sacrificing the ability to use raw pointers when needed.

    /// Read allele for haplotype `hap` at site `pos` in the FRONT buffer.
    [[nodiscard]] AlleleID get(std::size_t hap, SiteIndex pos) const noexcept {
        assert(hap < 2 * n_ && pos < l_);
        return front_[hap * l_ + pos];
    }

    /// Read allele for haplotype `hap` at site `pos` in the BACK buffer.
    [[nodiscard]] AlleleID offspring_get(std::size_t hap, SiteIndex pos) const noexcept {
        assert(hap < 2 * back_n_ && pos < l_);
        return back_[hap * l_ + pos];
    }

    /// Write allele for haplotype `hap` at site `pos` in the BACK buffer.
    void offspring_set(std::size_t hap, SiteIndex pos, AlleleID allele) noexcept {
        assert(pos < l_);
        offspring_hap_ptr(hap)[pos] = allele;
    }

    // ── Block copy helpers (used by recombination) ──────────────────────────

    /// Copy a contiguous segment [site_begin, site_end) from a parent haplotype
    /// in the front buffer into an offspring haplotype in the back buffer.
    void copy_segment(std::size_t src_hap, std::size_t dst_hap,
                      std::size_t site_begin, std::size_t site_end)
    {
        assert(site_end <= l_ && site_begin <= site_end);
        const std::size_t len = site_end - site_begin;
        if (len == 0) return;
        std::memcpy(offspring_hap_ptr(dst_hap) + site_begin,
                    std::as_const(*this).hap_ptr(src_hap) + site_begin,
                    len * sizeof(AlleleID));
    }

    // ── Buffer management ───────────────────────────────────────────────────

    /// Set the number of offspring individuals.  Call before writing any.
    void resize_offspring(std::size_t new_n) {
        back_.resize(2 * new_n * l_, kRefAllele);
        back_n_ = new_n;
        if (!watch_.written.empty()) watch_offspring();
    }

    /// Swap front/back so that offspring become the current generation.
    void swap_buffers() {
        stop_watching();
        front_.swap(back_);
        std::swap(n_, back_n_);
        if (back_n_ != n_) resize_offspring(n_);
    }

    // ── Finding changes (used by TreeSequenceRecorder) ──────────────────────
    // Any non-const access to a haplotype counts as a change.  Until the next
    // swap_buffers().

    /// From now on, keep the original of every haplotype in the FRONT buffer
    /// that is changed.
    void watch() {
        watch_.active = true;
        watch_.originals.clear();
    }
    [[nodiscard]] bool watching() const noexcept { return watch_.active; }

    /// Changed haplotypes, and what they were.
    [[nodiscard]] const std::map<std::size_t, std::vector<AlleleID>>& originals() const noexcept {
        return watch_.originals;
    }

    /// From now on, note which haplotypes in the BACK buffer are written to.
    void watch_offspring() { watch_.written.assign(std::max<std::size_t>(2 * back_n_, 1), 0); }
    void forget_written(std::size_t hap) noexcept { watch_.written[hap] = 0; }
    [[nodiscard]] bool is_written(std::size_t hap) const noexcept { return watch_.written[hap]; }

    void stop_watching() noexcept {
        watch_.active = false;
        watch_.originals.clear();
        watch_.written.clear();
    }

    // ── Reset to a new shape; all genotypes become reference ────────────────

    void resize(std::size_t new_n, std::size_t new_l) {
        stop_watching();
        n_ = back_n_ = new_n;
        l_ = new_l;
        const std::size_t total = 2 * n_ * l_;
        front_.assign(total, kRefAllele);
        back_.assign(total, kRefAllele);
    }

    // ── Statistics helpers ──────────────────────────────────────────────────

    /// Count sites carrying more than one allele.  A site where every haplotype
    /// has the same allele is not segregating, even if that allele is derived.
    [[nodiscard]] std::size_t count_segregating_sites() const noexcept {
        std::size_t seg = 0;
        const std::size_t H = 2 * n_;
        // PERF: tiling by small blocks of sites here improves cache behaviour
        // when L is very large (e.g. > 1M).  Left as a loop for clarity.
        for (std::size_t s = 0; s < l_; ++s) {
            for (std::size_t h = 1; h < H; ++h) {
                if (front_[h * l_ + s] != front_[s]) { ++seg; break; }
            }
        }
        return seg;
    }

    /// Return a histogram of allele counts at site `s`.
    [[nodiscard]] std::vector<std::pair<AlleleID, std::size_t>>
    allele_counts(std::size_t site) const {
        assert(site < l_);
        // Small map implemented as sorted vector — fine for low allele counts.
        std::vector<std::pair<AlleleID, std::size_t>> counts;
        const std::size_t H = 2 * n_;
        for (std::size_t h = 0; h < H; ++h) {
            AlleleID a = front_[h * l_ + site];
            auto it = std::find_if(counts.begin(), counts.end(),
                                   [a](auto& p){ return p.first == a; });
            if (it != counts.end()) ++it->second;
            else counts.emplace_back(a, 1);
        }
        return counts;
    }

private:
    void save_original(std::size_t hap) {
        const auto row = front_.begin() + static_cast<std::ptrdiff_t>(hap * l_);
        if (!watch_.originals.contains(hap))
            watch_.originals.emplace(hap, std::vector<AlleleID>(row, row + static_cast<std::ptrdiff_t>(l_)));
    }

    std::size_t n_ = 0;   // diploid individuals (front)
    std::size_t back_n_ = 0;   // offspring individuals (back)
    std::size_t l_ = 0;   // sites
    std::vector<AlleleID> front_;
    std::vector<AlleleID> back_;

    /// A copy of the genotypes starts unwatched, so that putting an old copy
    /// back does not go unnoticed.
    struct Watch {
        bool active = false;
        std::map<std::size_t, std::vector<AlleleID>> originals;
        std::vector<std::uint8_t> written;   // per offspring haplotype, or empty if not watching

        Watch() = default;
        Watch(const Watch&) {}
        Watch(Watch&&) = default;
        Watch& operator=(const Watch&) { return *this = Watch{}; }
        Watch& operator=(Watch&&) = default;
    };
    Watch watch_;
};

}  // namespace gensim
