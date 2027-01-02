// =============================================================================
// regulatory.hpp — Gene regulatory networks as the map from genotype to
// phenotype, after A. Wagner's model (1996).
//
// A network of n genes is a matrix W of n × n numbers: W[i][j] says how much
// the product of gene j switches gene i on (positive) or off (negative).  The
// matrix is in the genome: entry (i, j) is site `first_site + i n + j`, so a
// row, the regulatory region of one gene, is a stretch of neighbouring sites.
// The value of an entry is the `sel_coeff` of the allele there (0 for the
// reference allele), and an individual's matrix is the mean of its two copies.
//
// The phenotype is not read off the genome but develops: starting from the
// state `initial`, the levels of the genes are updated by
//
//     s ← f(W s),      f(x) = 2 / (1 + exp(−steepness x)) − 1,
//
// until they no longer change.  The levels reached, between −1 and 1, are the
// individual's traits.  Development that does not settle within `steps`
// updates leaves NaN in the traits, and NetworkFitness makes such individuals
// unfit.
//
//   RegulatoryNetwork    the trait model, for Population::compute_traits() and
//                        AdvancedSimulation::set_trait_selection()
//   NetworkFitness       fitness falls with the distance of the levels from an
//                        optimum; no fitness without a settled state
//   found_network()      a random network that settles, written into everybody
//   robustness()         share of random single changes of the matrix that
//                        leave the phenotype as it is
//
// One change of the matrix can alter several traits (pleiotropy), and what it
// does depends on the rest of the matrix (epistasis).  Under selection for a
// settled, constant phenotype, robustness rises (canalisation).
//
// Mutate the matrix with DFEMutation{mu, NormalDFE{0, 1}}: every mutation
// puts a new random number in an entry.
// =============================================================================
#pragma once

#include "allele_table.hpp"
#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

namespace gensim {

// ─────────────────────────────────────────────────────────────────────────────
// RegulatoryNetwork — the trait model
// ─────────────────────────────────────────────────────────────────────────────
struct RegulatoryNetwork {
    std::size_t genes      = 0;
    SiteIndex   first_site = 0;          // the matrix takes genes × genes sites from here
    std::vector<double> initial{};       // levels at the start of development; all 1 if empty

    double      steepness = 5.0;
    std::size_t steps     = 100;         // updates allowed
    double      tolerance = 1e-4;        // settled: no level changes by more than this

    using Matrix = std::vector<double>;  // row after row

    [[nodiscard]] std::size_t num_sites() const noexcept { return genes * genes; }

    /// The matrix of individual `ind`: the mean of its two copies.
    template <typename Storage>
    [[nodiscard]] Matrix matrix(const Storage& storage, const AlleleTable& table, std::size_t ind) const {
        if (genes == 0 || first_site + num_sites() > storage.num_sites())
            throw std::out_of_range("The network does not fit into the genome");
        Matrix w(num_sites());
        for (std::size_t k = 0; k < w.size(); ++k) {
            const auto site = static_cast<SiteIndex>(first_site + k);
            const AlleleID a = storage.get(2 * ind, site), b = storage.get(2 * ind + 1, site);
            w[k] = 0.5 * ((a != kRefAllele ? table[a].sel_coeff : 0.0) + (b != kRefAllele ? table[b].sel_coeff : 0.0));
        }
        return w;
    }

    /// The levels that development settles at, if it does.
    [[nodiscard]] std::optional<std::vector<double>> develop(const Matrix& w) const {
        if (w.size() != num_sites()) throw std::invalid_argument("The matrix must have genes × genes entries");
        if (!initial.empty() && initial.size() != genes) throw std::invalid_argument("One initial level per gene is needed");
        std::vector<double> s = initial.empty() ? std::vector<double>(genes, 1.0) : initial, next(genes);
        for (std::size_t t = 0; t < steps; ++t) {
            double moved = 0.0;
            for (std::size_t i = 0; i < genes; ++i) {
                double x = 0.0;
                for (std::size_t j = 0; j < genes; ++j) x += w[i * genes + j] * s[j];
                next[i] = 2.0 / (1.0 + std::exp(-steepness * x)) - 1.0;
                moved = std::max(moved, std::abs(next[i] - s[i]));
            }
            s.swap(next);
            if (moved <= tolerance) return s;
        }
        return std::nullopt;
    }

    /// Trait model: the traits of `ind` become the levels reached, or NaN.
    template <typename Storage>
    void operator()(const Storage& storage, const AlleleTable& table, Individual& ind, std::mt19937_64& /*rng*/) const {
        if (auto levels = develop(matrix(storage, table, ind.index))) ind.traits = std::move(*levels);
        else ind.traits.assign(genes, std::numeric_limits<double>::quiet_NaN());
    }
};

/// Did the development of this individual settle?  After compute_traits().
[[nodiscard]] inline bool settled(const Individual& ind) noexcept {
    return !ind.traits.empty() && std::none_of(ind.traits.begin(), ind.traits.end(), [](double v) { return std::isnan(v); });
}

// ─────────────────────────────────────────────────────────────────────────────
// NetworkFitness — stabilising selection on the levels of all genes.
//
// Fitness is exp(−d / strength), where d is the mean squared difference
// between the levels and the optimum, divided by 4 so that it lies between 0
// (the same) and 1 (all opposite).  An individual whose development did not
// settle has fitness `unsettled`, 0 by default.  With an empty optimum only
// settling counts.
// ─────────────────────────────────────────────────────────────────────────────
struct NetworkFitness {
    std::vector<double> optimum{};
    double strength  = 0.1;
    double unsettled = 0.0;

    [[nodiscard]] Fitness operator()(const std::vector<Individual>& inds, std::size_t ind) const {
        const Individual& who = inds[ind];
        if (!settled(who)) return unsettled;
        if (optimum.empty()) return 1.0;
        if (optimum.size() != who.traits.size()) throw std::invalid_argument("The optimum needs one level per gene");
        double d = 0.0;
        for (std::size_t i = 0; i < optimum.size(); ++i) d += (who.traits[i] - optimum[i]) * (who.traits[i] - optimum[i]);
        return std::exp(-d / (4.0 * double(optimum.size())) / strength);
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Founding and measuring
// ─────────────────────────────────────────────────────────────────────────────

/// Draw random matrices, with a share `density` of the entries not 0 and those
/// normal with mean 0 and variance 1, until one settles; write it into every
/// haplotype of `pop`, as permanent alleles.  Returns the levels it settles at:
/// the natural optimum for NetworkFitness.
template <typename Pop>
std::vector<double> found_network(Pop& pop, const RegulatoryNetwork& network, double density, std::mt19937_64& rng) {
    if (!(density > 0.0 && density <= 1.0)) throw std::invalid_argument("The density must be in (0, 1]");
    if (network.genes == 0 || network.first_site + network.num_sites() > pop.storage().num_sites())
        throw std::out_of_range("The network does not fit into the genome");
    std::uniform_real_distribution<double> chance(0.0, 1.0);
    std::normal_distribution<double> value(0.0, 1.0);
    for (int attempt = 0; attempt < 10000; ++attempt) {
        RegulatoryNetwork::Matrix w(network.num_sites(), 0.0);
        for (double& x : w)
            if (chance(rng) < density) x = value(rng);
        const auto levels = network.develop(w);
        if (!levels) continue;
        for (std::size_t k = 0; k < w.size(); ++k) {
            if (w[k] == 0.0) continue;
            const AlleleID a = pop.alleles().new_allele({0, w[k], 0.5, "network"});
            const auto site = static_cast<SiteIndex>(network.first_site + k);
            for (std::size_t h = 0; h < 2 * pop.size(); ++h) {
                if constexpr (requires { pop.storage().hap_ptr(h); }) pop.storage().hap_ptr(h)[site] = a;
                else pop.storage().set(h, site, a);
            }
        }
        return *levels;
    }
    throw std::runtime_error("No random network settled");
}

/// Share of `trials` random changes of one entry of `w` (to a new normal
/// number) after which development still settles at the same levels, within
/// `same` for every gene.  0 if `w` does not settle.
[[nodiscard]] inline double robustness(const RegulatoryNetwork& network, const RegulatoryNetwork::Matrix& w,
                                       std::size_t trials, std::mt19937_64& rng, double same = 0.1,
                                       bool nonzero_only = true)
{
    const auto levels = network.develop(w);
    if (!levels || trials == 0) return 0.0;
    std::vector<std::size_t> entries;
    for (std::size_t k = 0; k < w.size(); ++k)
        if (!nonzero_only || w[k] != 0.0) entries.push_back(k);
    if (entries.empty()) return 1.0;
    std::normal_distribution<double> value(0.0, 1.0);
    std::uniform_int_distribution<std::size_t> which(0, entries.size() - 1);
    RegulatoryNetwork::Matrix changed = w;
    std::size_t kept = 0;
    for (std::size_t t = 0; t < trials; ++t) {
        const std::size_t k = entries[which(rng)];
        changed[k] = value(rng);
        if (const auto now = network.develop(changed)) {
            bool alike = true;
            for (std::size_t i = 0; i < network.genes; ++i) alike = alike && std::abs((*now)[i] - (*levels)[i]) <= same;
            kept += alike;
        }
        changed[k] = w[k];
    }
    return double(kept) / double(trials);
}

/// Mean robustness of the individuals of `pop`, and the share whose development settles.
struct NetworkSummary {
    double robustness = 0.0;
    double settled    = 0.0;
};

template <typename Pop>
[[nodiscard]] NetworkSummary summarize_networks(const Pop& pop, const RegulatoryNetwork& network, std::size_t trials,
                                                std::mt19937_64& rng)
{
    NetworkSummary out;
    if (pop.size() == 0) return out;
    for (std::size_t i = 0; i < pop.size(); ++i) {
        const auto w = network.matrix(pop.storage(), pop.alleles(), i);
        if (!network.develop(w)) continue;
        out.settled += 1.0;
        out.robustness += robustness(network, w, trials, rng);
    }
    out.robustness = out.settled > 0.0 ? out.robustness / out.settled : 0.0;
    out.settled /= double(pop.size());
    return out;
}

}  // namespace gensim
