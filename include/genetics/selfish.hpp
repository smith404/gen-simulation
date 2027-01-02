// =============================================================================
// selfish.hpp — Genetic elements that are passed on more often than Mendel's
// laws allow.
//
// MeioticDrive   alleles that get more than half of the gametes of a
//                heterozygote
//
// A driver spreads even when it harms its carriers: give its allele a negative
// selection coefficient in the AlleleTable, and the fitness policy does the
// rest.  driver_frequency_after() says what to expect.
//
// MeioticDrive has the transmission() member of a recombination policy
// (recombination_model.hpp).  Use it as
//   Driven<MultiBreakpoint>{{1.0}, drive}             a single chromosome
//   BasicChromosomeRecombination<MeioticDrive>{genome, drive}
// =============================================================================
#pragma once

#include "recombination_model.hpp"
#include "types.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace gensim {

// =============================================================================
// MeioticDrive
//
// A parent with one copy of a driver passes it to `share` of its gametes
// instead of half.  Sites linked to the driver are passed on with it, as far as
// no crossover separates them.  A parent with two different drivers at a site
// passes them on in proportion to their odds, share / (1 - share).
//
// Of several drivers on a chromosome that a parent has one copy of, only the
// one with the share furthest from ½ acts in that parent.
// =============================================================================
struct MeioticDrive {
    struct Driver {
        SiteIndex   site       = 0;     // in the genome
        AlleleID    allele     = 0;
        double      share      = 0.5;   // of the gametes of a heterozygote, from 0 to 1
        std::size_t chromosome = 0;     // that the site is on
    };
    std::vector<Driver> drivers;

    /// Throws std::invalid_argument unless the share is from 0 to 1.
    MeioticDrive& add(SiteIndex site, AlleleID allele, double share, std::size_t chromosome = 0) {
        if (!(share >= 0.0 && share <= 1.0))
            throw std::invalid_argument("MeioticDrive: the share of gametes must be from 0 to 1");
        drivers.push_back({site, allele, share, chromosome});
        return *this;
    }

    /// The share of a driver allele at a site; ½ for any other allele.
    [[nodiscard]] double share_of(SiteIndex site, AlleleID allele) const noexcept {
        for (const Driver& d : drivers)
            if (d.site == site && d.allele == allele) return d.share;
        return 0.5;
    }

    template <typename Storage>
    [[nodiscard]] Transmission transmission(const Storage& parents, std::size_t parent,
                                            std::size_t chromosome) const
    {
        Transmission strongest;
        for (const Driver& d : drivers) {
            if (d.chromosome != chromosome) continue;
            const AlleleID a = parents.get(2 * parent, d.site), b = parents.get(2 * parent + 1, d.site);
            if (a == b || (a != d.allele && b != d.allele)) continue;
            const double ka = share_of(d.site, a), kb = share_of(d.site, b);
            const double odds = ka * (1.0 - kb) + kb * (1.0 - ka);
            const double first = odds > 0.0 ? ka * (1.0 - kb) / odds : 0.5;
            if (std::abs(first - 0.5) > std::abs(strongest.first - 0.5)) strongest = {first, d.site};
        }
        return strongest;
    }
};

/// A recombination policy for a single chromosome, with rules such as
/// MeioticDrive added: Driven<MultiBreakpoint>{{1.0}, drive}.
template <typename Recombination, typename Rules = MeioticDrive>
struct Driven : Recombination, Rules {};

/// The frequency of a driver in the next generation, in a large population
/// with random mating: selection on the individuals, then drive in the
/// heterozygotes.
///   p      frequency now
///   share  of the gametes of a heterozygote that carry the driver
///   s, h   fitness is 1 + s with two copies and 1 + hs with one
[[nodiscard]] inline double driver_frequency_after(double p, double share, double s, double h) noexcept {
    const double q = 1.0 - p;
    const double two = p * p * std::max(1.0 + s, 0.0), one = 2.0 * p * q * std::max(1.0 + h * s, 0.0);
    const double mean = two + one + q * q;
    return mean > 0.0 ? (two + one * share) / mean : 0.0;
}

/// The frequency that a driver settles at, starting from `p`: 1 if it takes
/// over, 0 if it is lost, and in between if its cost holds it back.
[[nodiscard]] inline double driver_equilibrium(double share, double s, double h, double p = 0.01) noexcept {
    for (int g = 0; g < 100000; ++g) {
        const double next = driver_frequency_after(p, share, s, h);
        if (std::abs(next - p) < 1e-14) return next;
        p = next;
    }
    return p;
}

}  // namespace gensim
