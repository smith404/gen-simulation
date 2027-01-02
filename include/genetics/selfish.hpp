// =============================================================================
// selfish.hpp — Genetic elements that are passed on more often than Mendel's
// laws allow.
//
// MeioticDrive   alleles that get more than half of the gametes of a
//                heterozygote
// GeneDrive      alleles that copy themselves onto the other chromosome in
//                the germline of a heterozygote, unless repair makes a
//                resistant allele of it
//
// A driver spreads even when it harms its carriers: give its allele a negative
// selection coefficient in the AlleleTable, and the fitness policy does the
// rest.  driver_frequency_after() says what to expect.
//
// MeioticDrive has the transmission() member of a recombination policy
// (recombination_model.hpp), GeneDrive its convert() member.  Use them as
//   Driven<MultiBreakpoint>{{1.0}, drive}                   a single chromosome
//   Driven<MultiBreakpoint, GeneDrive>{{1.0}, drive}
//   BasicChromosomeRecombination<MeioticDrive>{genome, drive}
// =============================================================================
#pragma once

#include "recombination_model.hpp"
#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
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
using Driven = WithRules<Recombination, Rules>;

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

// =============================================================================
// GeneDrive — a homing drive, as made with CRISPR.
//
// In the germline of a parent with one copy of the drive, the drive cuts the
// allele on the other chromosome with chance `cleavage`.  The cut is repaired
// from the drive, which the gamete then carries (homing), or, with chance
// `resistance`, badly: that makes the `resistant` allele, which the drive
// cannot cut.  Every allele but the drive and the resistant one can be cut.
//
// So a parent with drive and wild type passes on
//   the drive       in  ½ + ½ cleavage (1 - resistance)  of its gametes,
//   resistance      in  ½ cleavage resistance,
//   the wild type   in  ½ (1 - cleavage).
//
// Only the site itself is converted; its neighbours stay as recombination left
// them.  Sites on sex chromosomes are not supported.
// =============================================================================
struct GeneDrive {
    struct Element {
        SiteIndex site       = 0;     // in the genome
        AlleleID  drive      = 0;
        AlleleID  resistant  = 0;     // what faulty repair makes of a cut allele
        double    cleavage   = 1.0;   // chance that the other allele is cut
        double    resistance = 0.0;   // share of the cuts that end as the resistant allele
    };
    std::vector<Element> elements;

    /// Throws std::invalid_argument unless both chances are from 0 to 1 and
    /// the two alleles differ.
    GeneDrive& add(SiteIndex site, AlleleID drive, AlleleID resistant, double cleavage = 1.0,
                   double resistance = 0.0)
    {
        if (!(cleavage >= 0.0 && cleavage <= 1.0) || !(resistance >= 0.0 && resistance <= 1.0))
            throw std::invalid_argument("GeneDrive: the chances must be from 0 to 1");
        if (drive == resistant || drive == kRefAllele)
            throw std::invalid_argument("GeneDrive: the drive needs an allele of its own");
        elements.push_back({site, drive, resistant, cleavage, resistance});
        return *this;
    }

    template <typename Storage>
    void convert(Storage& storage, std::size_t parent, std::size_t offspring_hap,
                 std::mt19937_64& rng) const
    {
        for (const Element& e : elements) {
            const AlleleID a = std::as_const(storage).get(2 * parent, e.site);
            const AlleleID b = std::as_const(storage).get(2 * parent + 1, e.site);
            if ((a == e.drive) == (b == e.drive)) continue;            // not one copy
            if ((a == e.drive ? b : a) == e.resistant) continue;
            if (storage.offspring_get(offspring_hap, e.site) == e.drive) continue;
            const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
            if (u >= e.cleavage) continue;
            storage.offspring_set(offspring_hap, e.site,
                                  u < e.cleavage * (1.0 - e.resistance) ? e.drive : e.resistant);
        }
    }
};

/// Frequencies of the alleles at the site of a gene drive; the rest is wild type.
struct DriveFrequencies {
    double drive = 0.0, resistant = 0.0;
};

/// A drive or resistant allele's effect on fitness, as in the AlleleTable:
/// 1 + s with two copies; a single copy multiplies fitness by 1 + hs.
struct DriveCost {
    double s = 0.0, h = 0.5;
};

/// The frequencies a generation later, in a large population with random
/// mating: selection on the individuals (as MultiplicativeFitness has it), then
/// conversion in the parents with one drive and one wild-type allele.
[[nodiscard]] inline DriveFrequencies gene_drive_after(DriveFrequencies now, double cleavage,
                                                       double resistance, DriveCost drive = {},
                                                       DriveCost resistant = {}) noexcept
{
    const double d = now.drive, r = now.resistant, w = 1.0 - d - r;
    auto one = [](DriveCost c) { return std::max(1.0 + c.h * c.s, 0.0); };
    auto two = [](DriveCost c) { return std::max(1.0 + c.s, 0.0); };
    // Adults, by genotype
    const double dd = d * d * two(drive), rr = r * r * two(resistant), ww = w * w;
    const double dr = 2 * d * r * one(drive) * one(resistant);
    const double dw = 2 * d * w * one(drive), rw = 2 * r * w * one(resistant);
    const double mean = dd + rr + ww + dr + dw + rw;
    if (!(mean > 0.0)) return {};
    return {(dd + dr / 2 + dw * (0.5 + 0.5 * cleavage * (1.0 - resistance))) / mean,
            (rr + dr / 2 + rw / 2 + dw * 0.5 * cleavage * resistance) / mean};
}

}  // namespace gensim
