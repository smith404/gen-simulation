// =============================================================================
// test_space.cpp — Checks on continuous space: dispersal, mating with
// neighbours, habitat choice, local competition, isolation by distance.
// No framework needed; exits non-zero on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -o test_space tests/test_space.cpp
//   ./test_space
//
// All seeds are fixed, so results are reproducible.
// =============================================================================
#include "genetics/gensim.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gensim;

static int g_checks = 0, g_failures = 0;

static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_failures; std::printf("FAIL: %s\n", what.c_str()); }
}

static void check_near(double got, double want, double tol, const std::string& what) {
    check(std::abs(got - want) <= tol,
          what + ": got " + std::to_string(got) + ", want " + std::to_string(want) + " +/- " + std::to_string(tol));
}

template <typename Error, typename F>
static bool throws(F f) {
    try { f(); } catch (const Error&) { return true; } catch (...) {}
    return false;
}

struct NoMutation {
    template <typename Storage>
    void operator()(Storage&, AlleleTable&, Generation, std::mt19937_64&) const {}
};

static void put(DenseHaplotypes& s, std::size_t h, std::size_t site, AlleleID a) { s.hap_ptr(h)[site] = a; }
static void put(SparseVariants& s, std::size_t h, std::size_t site, AlleleID a) { s.set(h, site, a); }

// ── The landscape ───────────────────────────────────────────────────────────
static void test_landscape() {
    const Landscape box{10.0, 4.0, false}, ring{10.0, 4.0, true};
    auto at = [](Position2D p, double x, double y) { return std::abs(p.x - x) < 1e-12 && std::abs(p.y - y) < 1e-12; };
    check(at(box.place({3, 1}), 3, 1) && at(box.place({-2, 5}), 2, 3) && at(box.place({12, -1}), 8, 1) &&
          at(box.place({23, 9}), 3, 1) && at(box.place({-21, 0}), 1, 0), "edges reflect");
    check(at(ring.place({3, 1}), 3, 1) && at(ring.place({-2, 5}), 8, 1) && at(ring.place({12, -1}), 2, 3) &&
          at(ring.place({23, 9}), 3, 1), "edges join on a torus");
    check_near(box.distance2({1, 1}, {9, 3}), 68.0, 1e-12, "distance");
    check_near(ring.distance2({1, 1}, {9, 3}), 8.0, 1e-12, "distance the short way round");

    std::mt19937_64 rng(1);
    std::vector<Individual> inds(2000);
    scatter(inds, box, rng);
    double sx = 0, sy = 0;
    bool inside = true;
    for (const Individual& i : inds) {
        sx += i.position.x; sy += i.position.y;
        inside = inside && i.position.x >= 0 && i.position.x <= 10 && i.position.y >= 0 && i.position.y <= 4;
    }
    check(inside, "scattered inside the landscape");
    check_near(sx / 2000, 5.0, 0.3, "scattered evenly, across");
    check_near(sy / 2000, 2.0, 0.15, "scattered evenly, up");

    // Neighbours found with the grid are those found by looking at everybody.
    for (const Landscape& land : {box, ring, Landscape{1.0, 1.0, true}, Landscape{3.0, 1.0, true}})
        for (const double radius : {0.3, 0.45, 1.0, 2.5, 50.0}) {
            std::vector<Individual> some(300);
            scatter(some, land, rng);
            const detail::Neighbourhoods near(some, land, radius);
            bool same = true;
            for (std::size_t i = 0; i < some.size(); ++i) {
                std::multiset<std::size_t> grid, all;
                near.for_each(some[i].position, [&](std::size_t j, double) { grid.insert(j); });
                for (std::size_t j = 0; j < some.size(); ++j)
                    if (land.distance2(some[i].position, some[j].position) <= radius * radius) all.insert(j);
                same = same && grid == all;
            }
            check(same, "neighbours within " + std::to_string(radius) + (land.torus ? " on a torus" : "") + " of width " + std::to_string(land.width));
        }
    check(throws<std::invalid_argument>([&] { detail::Neighbourhoods(inds, box, 0.0); }), "a radius of 0 is refused");
}

// ── Mating with neighbours ──────────────────────────────────────────────────
static void test_mating() {
    std::mt19937_64 rng(2);
    const Landscape land{10.0, 10.0, true};
    std::vector<Individual> inds(1500);
    scatter(inds, land, rng);
    std::vector<Fitness> fit(inds.size(), 1.0);
    for (std::size_t i = 0; i < fit.size(); i += 3) fit[i] = 0.0;            // a third cannot reproduce

    NearbyMating mating{land, 1.0};
    auto distances = [&](const NearbyMating& m, bool& ok) {
        auto draw = m.prepare(inds, fit, FitnessProportionate{}, rng);
        double sum = 0;
        const int n = 20000;
        for (int k = 0; k < n; ++k) {
            const ParentPair pair = draw(rng);
            const double d = std::sqrt(land.distance2(inds[pair.parent0].position, inds[pair.parent1].position));
            ok = ok && d <= m.radius && fit[pair.parent0] > 0 && fit[pair.parent1] > 0 && !pair.clonal &&
                 (m.selfing || pair.parent0 != pair.parent1);
            sum += d;
        }
        return sum / n;
    };
    bool ok = true;
    const double even = distances(mating, ok);
    check(ok, "the father lives within the radius, is not the mother, and both can reproduce");
    check_near(even, 2.0 / 3.0, 0.02, "fathers are spread evenly within the radius");          // mean distance in a disc
    mating.sigma = 0.3;
    const double weighted = distances(mating, ok);
    check(ok && weighted < 0.45, "nearer fathers are more likely with a kernel: " + std::to_string(weighted));
    check_near(weighted, 0.3 * std::sqrt(std::acos(-1.0) / 2.0), 0.03, "mean distance with a kernel");

    // Fitter neighbours father more offspring.
    {
        std::vector<Individual> three(3);
        three[0].position = {5, 5}; three[1].position = {5.1, 5}; three[2].position = {5, 5.1};
        const std::vector<Fitness> w{1.0, 3.0, 1.0};
        auto draw = NearbyMating{land, 1.0}.prepare(three, w, FitnessProportionate{}, rng);
        std::size_t of_first = 0, by_second = 0;
        for (int k = 0; k < 30000; ++k) {
            const ParentPair pair = draw(rng);
            if (pair.parent0 != 0) continue;
            ++of_first;
            by_second += pair.parent1 == 1;
        }
        check_near(double(by_second) / double(of_first), 0.75, 0.02, "fathers in proportion to fitness");
    }

    // Nobody near: the nearest, or herself if she is alone or allowed to.
    {
        std::vector<Individual> far(3);
        far[0].position = {1, 1}; far[1].position = {4, 1}; far[2].position = {1, 9.5};      // 2 is 1.5 from 0 round the edge
        const std::vector<Fitness> w{1.0, 0.0, 0.0}, all{1.0, 1.0, 1.0};
        auto alone = NearbyMating{land, 0.5}.prepare(far, w, FitnessProportionate{}, rng);
        const ParentPair self = alone(rng);
        check(self.parent0 == 0 && self.parent1 == 0, "a mother alone mates with herself");
        auto draw = NearbyMating{land, 0.5}.prepare(far, all, FitnessProportionate{}, rng);
        bool nearest = true;
        for (int k = 0; k < 200; ++k) {
            const ParentPair pair = draw(rng);
            nearest = nearest && pair.parent1 == (pair.parent0 == 0 ? 2u : pair.parent0 == 2 ? 0u : 0u);
        }
        check(nearest, "without a neighbour, the nearest");
        NearbyMating selfer{land, 0.5};
        selfer.selfing = true;
        auto selfs = selfer.prepare(far, all, FitnessProportionate{}, rng);
        bool selfed = true;
        for (int k = 0; k < 200; ++k) { const ParentPair pair = selfs(rng); selfed = selfed && pair.parent0 == pair.parent1; }
        check(selfed, "with selfing allowed, a mother without neighbours selfs");
    }
    check(MatingSystemConcept<NearbyMating>, "NearbyMating is a mating system");
}

// ── Dispersal ───────────────────────────────────────────────────────────────
template <typename Storage>
static void test_dispersal(const std::string& backend) {
    using Rec = WithRules<MultiBreakpoint, Dispersal>;
    using Pop = Population<Storage, NoMutation, Rec, NeutralFitness>;
    const std::size_t N = 3000;

    auto run = [&](const Landscape& land, Dispersal how, double radius, auto&& each) {
        AlleleTable table;
        how.land = land;
        Pop pop(N, 4, {}, Rec{{1.0}, how}, {}, table);
        std::mt19937_64 rng(3);
        scatter(pop.individuals(), land, rng);
        for (std::size_t i = 0; i < N; ++i) {
            const AlleleID a = table.new_allele({Generation(i), 0.0, 0.5, ""});
            put(pop.storage(), 2 * i, 0, a);
            put(pop.storage(), 2 * i + 1, 0, a);
            pop.individuals()[i].traits = {i % 2 ? 8.0 : 2.0};
        }
        const std::vector<Individual> parents = pop.individuals();
        AdvancedSimulation<Pop, FitnessProportionate, NearbyMating> sim(pop, 7, {}, NearbyMating{land, radius});
        sim.run(1);
        for (std::size_t i = 0; i < N; ++i)
            each(pop.individuals()[i], parents[std::size_t(table[pop.storage().get(2 * i, 0)].origin_gen)],
                 parents[std::size_t(table[pop.storage().get(2 * i + 1, 0)].origin_gen)]);
    };

    for (const bool torus : {false, true}) {
        const Landscape land{10.0, 10.0, torus};
        Dispersal how;
        how.sigma = 0.5;
        double squares = 0, mates = 0;
        std::size_t counted = 0;
        bool inside = true, near = true;
        run(land, how, 1.0, [&](const Individual& c, const Individual& m, const Individual& f) {
            inside = inside && c.position.x >= 0 && c.position.x <= 10 && c.position.y >= 0 && c.position.y <= 10;
            near = near && land.distance2(m.position, f.position) <= 1.0 + 1e-12 && m.index != f.index;
            mates += std::sqrt(land.distance2(m.position, f.position));
            // Away from the edges, where a step may have been turned back.
            if (!torus && (m.position.x < 2.5 || m.position.x > 7.5 || m.position.y < 2.5 || m.position.y > 7.5)) return;
            squares += land.distance2(c.position, m.position);
            ++counted;
        });
        const std::string where = backend + (torus ? ", torus" : ", box");
        check(inside, where + ": offspring settle inside the landscape");
        check(near, where + ": parents live within the radius of each other");
        check_near(std::sqrt(squares / double(counted) / 2.0), 0.5, 0.03, where + ": distance from the mother");
        check_near(mates / N, 2.0 / 3.0, 0.03, where + ": distance between the parents");
    }
    {
        Dispersal stay;
        stay.sigma = 0.0;
        bool same = true;
        run(Landscape{10.0, 10.0}, stay, 1.0, [&](const Individual& c, const Individual& m, const Individual&) {
            same = same && c.position.x == m.position.x && c.position.y == m.position.y;
        });
        check(same, backend + ": without dispersal offspring are born where the mother lives");
    }

    // Habitat choice: the habitat is the place across, and offspring of mothers that suit 8 settle further
    // across than those of mothers that suit 2.
    auto choice = [&](std::size_t tries, bool own_measure) {
        Dispersal how;
        how.sigma = 1.5;
        how.tries = tries;
        how.habitat = [](Position2D p) { return p.x; };
        if (own_measure) how.phenotype = [](const Individual& ind) { return 10.0 - ind.traits[0]; };
        double low = 0, high = 0, moved_low = 0, moved_high = 0;
        run(Landscape{10.0, 10.0}, how, 1.0, [&](const Individual& c, const Individual& m, const Individual&) {
            (m.traits[0] > 5 ? high : low) += c.position.x;
            (m.traits[0] > 5 ? moved_high : moved_low) += c.position.x - m.position.x;
        });
        return std::array<double, 2>{(high - low) / (N / 2.0), (moved_high - moved_low) / (N / 2.0)};
    };
    const auto none = choice(1, false), some = choice(6, false), other = choice(6, true);
    check(std::abs(none[1]) < 0.15, backend + ": without a choice offspring settle alike: " + std::to_string(none[1]));
    check(some[1] > 1.5, backend + ": with a choice they settle where it suits their mother: " + std::to_string(some[1]));
    check(other[1] < -1.5, backend + ": by a measure of one's own: " + std::to_string(other[1]));
}

// ── Local competition ───────────────────────────────────────────────────────
static void test_competition() {
    const Landscape land{10.0, 10.0, true};
    {
        std::vector<Individual> inds(4);
        inds[0].position = {1, 1}; inds[1].position = {1.2, 1}; inds[2].position = {1, 1.2}; inds[3].position = {6, 6};
        const auto f = LocalCompetition{land, 0.5, 2.0}.compute_adjustments(inds);
        check(f[0] == 0.5 && f[1] == 0.5 && f[2] == 0.5 && f[3] == 1.0, "fitness falls with the number of neighbours");
        check(throws<std::invalid_argument>([&] { (void)LocalCompetition{land, 0.5, 0.0}.compute_adjustments(inds); }), "a capacity of 0 is refused");
    }
    using Rec = WithRules<MultiBreakpoint, Dispersal>;
    using Pop = Population<DenseHaplotypes, NoMutation, Rec, NeutralFitness>;
    // How unevenly the population is spread: variance over mean of the numbers in a hundred squares,
    // which is 1 for random places.
    auto clumping = [&](bool competition) {
        const std::size_t N = 2000;
        AlleleTable table;
        Dispersal how{land, 0.3};
        Pop pop(N, 4, {}, Rec{{1.0}, how}, {}, table);
        std::mt19937_64 rng(4);
        scatter(pop.individuals(), land, rng);
        AdvancedSimulation<Pop, FitnessProportionate, NearbyMating> sim(pop, 9, {}, NearbyMating{land, 1.0});
        const LocalCompetition c{land, 0.6, 5.0};
        if (competition) sim.events().on_pre_selection_mut = [c](Generation, Pop& p) { compete(p, c); };
        sim.run(60);
        std::vector<double> count(100, 0.0);
        for (const Individual& ind : pop.individuals())
            ++count[std::min<std::size_t>(9, std::size_t(ind.position.y)) * 10 + std::min<std::size_t>(9, std::size_t(ind.position.x))];
        return detail::variance_of(count) / (double(N) / 100.0);
    };
    const double without = clumping(false), with = clumping(true);
    check(without > 3.0, "offspring that settle near their mothers gather in clumps: " + std::to_string(without));
    check(with < without / 3.0 && with < 3.0, "competition with neighbours keeps them apart: " + std::to_string(with));
}

// ── Isolation by distance ───────────────────────────────────────────────────
template <typename Storage>
static void test_isolation(const std::string& backend) {
    using Rec = WithRules<MultiBreakpoint, Dispersal>;
    using Pop = Population<Storage, BernoulliInfiniteAlleles, Rec, NeutralFitness>;
    const Landscape land{40.0, 1.0, false};                       // a long strip
    auto run = [&](double sigma, double radius, std::size_t threads) {
        const std::size_t N = 600;
        AlleleTable table;
        Pop pop(N, 100, BernoulliInfiniteAlleles{2e-5}, Rec{{1.0}, Dispersal{land, sigma}}, {}, table);
        std::mt19937_64 rng(5);
        scatter(pop.individuals(), land, rng);
        AdvancedSimulation<Pop, FitnessProportionate, NearbyMating> sim(pop, 12, {}, NearbyMating{land, radius});
        const LocalCompetition c{land, 1.0, 10.0};
        sim.events().on_pre_selection_mut = [c](Generation, Pop& p) { compete(p, c); };
        if (threads) sim.set_threads(threads);
        sim.run(1500);
        return differences_by_distance(pop.storage(), pop.individuals(), land, {2.0, 10.0, 20.0, 40.0}, 6000, rng);
    };
    const auto local = run(0.3, 1.0, 0), mixed = run(1000.0, 1000.0, 0);
    check(local[0].pairs > 100 && local[3].pairs > 100 && local[0].pairs + local[1].pairs + local[2].pairs + local[3].pairs == 6000,
          backend + ": pairs are sorted by distance");
    check(local[0].differences < 0.75 * local[3].differences && local[1].differences < local[3].differences &&
          local[0].differences < local[1].differences,
          backend + ": neighbours are more alike than those far apart: " + std::to_string(local[0].differences) + ", " +
          std::to_string(local[1].differences) + ", " + std::to_string(local[3].differences));
    check(std::abs(mixed[0].differences / mixed[3].differences - 1.0) < 0.12,
          backend + ": but not when offspring settle anywhere: " + std::to_string(mixed[0].differences) + ", " + std::to_string(mixed[3].differences));
    const auto again = run(0.3, 1.0, 0);
    check(again[0].differences == local[0].differences && again[3].differences == local[3].differences, backend + ": repeatable");
    const auto threads = run(0.3, 1.0, 3), threads_again = run(0.3, 1.0, 3);
    check(threads[0].differences == threads_again[0].differences && threads[0].differences < 0.8 * threads[3].differences,
          backend + ": on several threads: " + std::to_string(threads[0].differences) + ", " + std::to_string(threads[3].differences));

    std::mt19937_64 rng(6);
    AlleleTable table;
    Pop pop(10, 5, BernoulliInfiniteAlleles{0.0}, Rec{{1.0}, Dispersal{land, 1.0}}, {}, table);
    check(throws<std::invalid_argument>([&] { (void)differences_by_distance(pop.storage(), pop.individuals(), land, {3.0, 1.0}, 10, rng); }),
          backend + ": classes must rise");
}

int main() {
    test_landscape();
    test_mating();
    test_dispersal<DenseHaplotypes>("Dense");
    test_dispersal<SparseVariants>("Sparse");
    test_competition();
    test_isolation<DenseHaplotypes>("Dense");
    test_isolation<SparseVariants>("Sparse");

    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
