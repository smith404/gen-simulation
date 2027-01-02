// =============================================================================
// space.hpp — Continuous space: where individuals live, mate and settle.
//
// Individual::position is a place on a Landscape, a rectangle whose edges
// either reflect or join (a torus).
//
//   Dispersal          rules for a recombination policy: a newborn settles
//                      near its mother, and may choose among several places
//                      by what it is like (habitat choice)
//   NearbyMating       mating system: the father lives within a radius of the
//                      mother, nearer ones being more likely if wanted
//   LocalCompetition   fitness falls with the number of neighbours, which
//                      keeps the population spread out
//   scatter()          random places to begin with
//   differences_by_distance()
//                      genetic differences between individuals at different
//                      distances: isolation by distance
//
// Neighbours are found with a grid of cells as wide as the radius, so the cost
// grows with the number of neighbours and not with the population.
// =============================================================================
#pragma once

#include "concepts.hpp"
#include "mating_system.hpp"
#include "selection.hpp"
#include "types.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gensim {

// ─────────────────────────────────────────────────────────────────────────────
// Landscape — a rectangle from (0, 0) to (width, height).
// ─────────────────────────────────────────────────────────────────────────────
struct Landscape {
    double width  = 1.0;
    double height = 1.0;
    bool   torus  = false;   // opposite edges join; otherwise they reflect

    /// The place inside the landscape that a move to `p` ends at.
    [[nodiscard]] Position2D place(Position2D p) const noexcept {
        return {fold(p.x, width), fold(p.y, height)};
    }

    /// Squared distance, the short way round on a torus.
    [[nodiscard]] double distance2(Position2D a, Position2D b) const noexcept {
        double dx = std::abs(a.x - b.x), dy = std::abs(a.y - b.y);
        if (torus) {
            dx = std::min(dx, width - dx);
            dy = std::min(dy, height - dy);
        }
        return dx * dx + dy * dy;
    }

private:
    [[nodiscard]] double fold(double v, double size) const noexcept {
        if (!(size > 0.0) || !std::isfinite(v)) return 0.0;
        if (torus) {
            v = std::fmod(v, size);
            return v < 0.0 ? v + size : v;
        }
        v = std::fmod(std::abs(v), 2.0 * size);
        return v > size ? 2.0 * size - v : v;
    }
};

/// Put everybody at a random place.
inline void scatter(std::vector<Individual>& individuals, const Landscape& land, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> x(0.0, land.width), y(0.0, land.height);
    for (Individual& ind : individuals) ind.position = {x(rng), y(rng)};
}

namespace detail {

/// Who lives within a radius of a place.
class Neighbourhoods {
public:
    Neighbourhoods(const std::vector<Individual>& inds, const Landscape& land, double radius)
        : inds_{inds}, land_{land}, radius2_{radius * radius}
    {
        if (!(radius > 0.0) || !(land.width > 0.0) || !(land.height > 0.0))
            throw std::invalid_argument("The radius and the sides of the landscape must be positive");
        // Cells at least as wide as the radius, and not more of them than individuals.
        const double most = std::max(1.0, std::sqrt(double(inds.size())));
        nx_ = cells(land.width, radius, most);
        ny_ = cells(land.height, radius, most);
        starts_.assign(nx_ * ny_ + 1, 0);
        for (const Individual& ind : inds) ++starts_[cell_of(ind.position) + 1];
        for (std::size_t c = 0; c < nx_ * ny_; ++c) starts_[c + 1] += starts_[c];
        members_.resize(inds.size());
        std::vector<std::size_t> next(starts_.begin(), starts_.end() - 1);
        for (std::size_t i = 0; i < inds.size(); ++i) members_[next[cell_of(inds[i].position)]++] = i;
    }

    /// Call f(j, squared distance) for everybody within the radius of `p`.
    template <typename F>
    void for_each(Position2D p, F&& f) const {
        const std::size_t cx = column(p.x), cy = row(p.y);
        std::size_t xs[3], ys[3];
        const std::size_t n_x = around(cx, nx_, xs), n_y = around(cy, ny_, ys);
        for (std::size_t a = 0; a < n_x; ++a)
            for (std::size_t b = 0; b < n_y; ++b) {
                const std::size_t c = ys[b] * nx_ + xs[a];
                for (std::size_t k = starts_[c]; k < starts_[c + 1]; ++k) {
                    const double d2 = land_.distance2(p, inds_[members_[k]].position);
                    if (d2 <= radius2_) f(members_[k], d2);
                }
            }
    }

private:
    static std::size_t cells(double side, double radius, double most) {
        return static_cast<std::size_t>(std::clamp(std::floor(side / radius), 1.0, most));
    }
    [[nodiscard]] std::size_t column(double x) const noexcept {
        return static_cast<std::size_t>(std::clamp(std::floor(x / land_.width * double(nx_)), 0.0, double(nx_ - 1)));
    }
    [[nodiscard]] std::size_t row(double y) const noexcept {
        return static_cast<std::size_t>(std::clamp(std::floor(y / land_.height * double(ny_)), 0.0, double(ny_ - 1)));
    }
    [[nodiscard]] std::size_t cell_of(Position2D p) const noexcept { return row(p.y) * nx_ + column(p.x); }

    // The cell and those beside it, each once.
    std::size_t around(std::size_t c, std::size_t n, std::size_t out[3]) const noexcept {
        std::size_t count = 0;
        out[count++] = c;
        if (n == 1) return count;
        if (c > 0) out[count++] = c - 1;
        else if (land_.torus && n > 2) out[count++] = n - 1;
        if (c + 1 < n) out[count++] = c + 1;
        else if (land_.torus && n > 2) out[count++] = 0;
        if (land_.torus && n == 2 && count == 1) out[count++] = 1 - c;
        return count;
    }

    const std::vector<Individual>& inds_;
    Landscape land_;
    double radius2_;
    std::size_t nx_ = 1, ny_ = 1;
    std::vector<std::size_t> starts_, members_;
};

}  // namespace detail

// ─────────────────────────────────────────────────────────────────────────────
// Dispersal — a newborn settles near its mother.
//
// Its place is the mother's plus a normal step with standard deviation `sigma`
// in each direction.  With `tries` above 1 and a `habitat`, it looks at that
// many such places and takes the one whose habitat is nearest to what its
// mother is like: `phenotype(mother)`, by default her first trait.  The
// newborn's own traits are not known at birth.
//
// Use as WithRules<MultiBreakpoint, Dispersal>{{1.0}, dispersal} or
// BasicChromosomeRecombination<Dispersal>{genome, dispersal}.
// ─────────────────────────────────────────────────────────────────────────────
struct Dispersal {
    Landscape land{};
    double    sigma = 0.1;

    std::size_t tries = 1;
    std::function<double(Position2D)> habitat{};               // what a place is like
    std::function<double(const Individual&)> phenotype{};      // what suits an individual

    void inherit(Individual& child, const Individual& mother, const Individual& /*father*/,
                 std::mt19937_64& rng) const
    {
        std::normal_distribution<double> step(0.0, sigma);
        auto somewhere = [&] {
            if (!(sigma > 0.0)) return land.place(mother.position);
            const double dx = step(rng), dy = step(rng);
            return land.place({mother.position.x + dx, mother.position.y + dy});
        };
        Position2D best = somewhere();
        if (tries > 1 && habitat) {
            const double wanted = phenotype ? phenotype(mother) : mother.traits.empty() ? 0.0 : mother.traits[0];
            double gap = std::abs(habitat(best) - wanted);
            for (std::size_t k = 1; k < tries; ++k) {
                const Position2D p = somewhere();
                const double g = std::abs(habitat(p) - wanted);
                if (g < gap) { gap = g; best = p; }
            }
        }
        child.position = best;
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// NearbyMating — the father lives within `radius` of the mother.
//
// The selection policy picks the mother.  The father is drawn among the others
// within the radius, in proportion to fitness, and if `sigma` is positive also
// to exp(−d² / 2 sigma²) for distance d.  A mother without such a neighbour
// mates with the nearest individual that can reproduce, or with herself if
// there is none.  Sexes are not looked at.
// ─────────────────────────────────────────────────────────────────────────────
struct NearbyMating {
    Landscape land{};
    double radius  = 0.1;
    double sigma   = 0.0;      // 0: all within the radius alike
    bool   selfing = false;    // may the mother be the father?

    [[nodiscard]] ParentPair
    operator()(const std::vector<Individual>& inds, const std::vector<Fitness>& fitnesses,
               std::mt19937_64& rng) const
    {
        return (*this)(inds, fitnesses, FitnessProportionate{}, rng);
    }

    template <SelectionPolicyConcept Selection>
    [[nodiscard]] ParentPair
    operator()(const std::vector<Individual>& inds, const std::vector<Fitness>& fitnesses,
               const Selection& selection, std::mt19937_64& rng) const
    {
        return prepare(inds, fitnesses, selection, rng)(rng);
    }

    template <SelectionPolicyConcept Selection>
    [[nodiscard]] auto
    prepare(const std::vector<Individual>& inds, const std::vector<Fitness>& fitnesses,
            const Selection& selection, std::mt19937_64& /*rng*/) const
    {
        return [pick = make_selector(selection, fitnesses), near = detail::Neighbourhoods(inds, land, radius),
                &inds, &fitnesses, land = land, sigma = sigma, selfing = selfing,
                found = std::vector<std::pair<std::size_t, double>>{}]
               (std::mt19937_64& rng) mutable -> ParentPair {
            const std::size_t mother = pick(rng);
            const Position2D home = inds[mother].position;
            found.clear();
            double total = 0.0;
            near.for_each(home, [&](std::size_t j, double d2) {
                if ((j == mother && !selfing) || !(fitnesses[j] > 0.0)) return;
                total += fitnesses[j] * (sigma > 0.0 ? std::exp(-d2 / (2.0 * sigma * sigma)) : 1.0);
                found.emplace_back(j, total);
            });
            if (total > 0.0) {
                const double u = std::uniform_real_distribution<double>(0.0, total)(rng);
                const auto it = std::upper_bound(found.begin(), found.end(), u,
                    [](double v, const std::pair<std::size_t, double>& f) { return v < f.second; });
                return {mother, it == found.end() ? found.back().first : it->first};
            }
            std::size_t nearest = mother;
            double least = std::numeric_limits<double>::infinity();
            for (std::size_t j = 0; j < inds.size(); ++j) {
                if (j == mother || !(fitnesses[j] > 0.0)) continue;
                const double d2 = land.distance2(home, inds[j].position);
                if (d2 < least) { least = d2; nearest = j; }
            }
            return {mother, nearest};
        };
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// LocalCompetition — fitness is divided by 1 + neighbours / capacity, where
// the neighbours are the others within `radius`.
//
// Without it, a population whose offspring settle near their mothers gathers
// into clumps.  Apply it before parents are chosen:
//
//   sim.events().on_pre_selection_mut = [=](Generation, Pop& pop) { compete(pop, competition); };
// ─────────────────────────────────────────────────────────────────────────────
struct LocalCompetition {
    Landscape land{};
    double radius   = 0.1;
    double capacity = 10.0;

    [[nodiscard]] std::vector<double> compute_adjustments(const std::vector<Individual>& inds) const {
        if (!(capacity > 0.0)) throw std::invalid_argument("The capacity must be positive");
        std::vector<double> factor(inds.size(), 1.0);
        if (inds.empty()) return factor;
        const detail::Neighbourhoods near(inds, land, radius);
        for (std::size_t i = 0; i < inds.size(); ++i) {
            std::size_t others = 0;
            near.for_each(inds[i].position, [&](std::size_t j, double) { others += j != i; });
            factor[i] = 1.0 / (1.0 + double(others) / capacity);
        }
        return factor;
    }
};

/// Multiply everybody's fitness by what `competition` leaves of it.
template <typename Pop>
void compete(Pop& pop, const LocalCompetition& competition) {
    std::vector<Fitness> w = pop.fitness();
    const std::vector<double> factor = competition.compute_adjustments(pop.individuals());
    for (std::size_t i = 0; i < w.size(); ++i) w[i] *= factor[i];
    pop.set_fitness(std::move(w));
}

// ─────────────────────────────────────────────────────────────────────────────
// Isolation by distance
// ─────────────────────────────────────────────────────────────────────────────
struct DistanceClass {
    double      up_to       = 0.0;    // pairs no further apart than this, and further than the class before
    double      differences = 0.0;    // mean number of sites at which two of their haplotypes differ
    std::size_t pairs       = 0;
};

/// Genetic differences between individuals by the distance between them, from
/// `pairs` random pairs.  `up_to` are the upper limits of the classes, rising;
/// pairs beyond the last are left out.  With isolation by distance the
/// differences rise with the distance.
template <HaplotypeSample Storage>
[[nodiscard]] std::vector<DistanceClass>
differences_by_distance(const Storage& storage, const std::vector<Individual>& individuals, const Landscape& land,
                        const std::vector<double>& up_to, std::size_t pairs, std::mt19937_64& rng)
{
    if (!std::is_sorted(up_to.begin(), up_to.end()))
        throw std::invalid_argument("The limits of the distance classes must rise");
    std::vector<DistanceClass> classes(up_to.size());
    for (std::size_t c = 0; c < up_to.size(); ++c) classes[c].up_to = up_to[c];
    const std::size_t N = individuals.size(), L = storage.num_sites();
    if (N < 2 || classes.empty()) return classes;
    std::uniform_int_distribution<std::size_t> who(0, N - 1), copy(0, 1);
    for (std::size_t k = 0; k < pairs; ++k) {
        const std::size_t i = who(rng);
        std::size_t j = who(rng);
        while (j == i) j = who(rng);
        const double d = std::sqrt(land.distance2(individuals[i].position, individuals[j].position));
        const auto c = std::size_t(std::lower_bound(up_to.begin(), up_to.end(), d) - up_to.begin());
        const std::size_t a = 2 * individuals[i].index + copy(rng), b = 2 * individuals[j].index + copy(rng);
        if (c == classes.size()) continue;
        std::size_t differences = 0;
        for (std::size_t s = 0; s < L; ++s) differences += storage.get(a, static_cast<SiteIndex>(s)) != storage.get(b, static_cast<SiteIndex>(s));
        classes[c].differences += double(differences);
        ++classes[c].pairs;
    }
    for (DistanceClass& c : classes)
        if (c.pairs) c.differences /= double(c.pairs);
    return classes;
}

}  // namespace gensim
