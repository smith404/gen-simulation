// =============================================================================
// test_life_history.cpp — Checks on overlapping generations: individuals that
// live on, with their age, and what that does to the population.
// No framework needed; exits non-zero on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -pthread -o test_life_history tests/test_life_history.cpp
//   ./test_life_history
//
// All seeds are fixed, so results are reproducible.
// =============================================================================
#include "genetics/gensim.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <random>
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

using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, MultiBreakpoint, NeutralFitness>;

template <typename P>
static std::vector<AlleleID> genotypes(const P& pop) {
    std::vector<AlleleID> all;
    const std::size_t L = pop.storage().num_sites();
    for (std::size_t h = 0; h < 2 * pop.size(); ++h)
        for (SiteIndex s = 0; s < L; ++s) all.push_back(pop.storage().get(h, s));
    return all;
}
static std::vector<AlleleID> row(const Pop& pop, std::size_t ind) {
    std::vector<AlleleID> out(pop.storage().hap_ptr(2 * ind), pop.storage().hap_ptr(2 * ind) + pop.storage().num_sites());
    out.insert(out.end(), pop.storage().hap_ptr(2 * ind + 1), pop.storage().hap_ptr(2 * ind + 1) + pop.storage().num_sites());
    return out;
}

// ── Without survival nothing changes ────────────────────────────────────────
static void test_off() {
    auto run = [](int how) {
        AlleleTable table;
        Pop pop(150, 200, BernoulliInfiniteAlleles{1e-4}, MultiBreakpoint{1.0}, NeutralFitness{}, table);
        AdvancedSimulation<Pop> sim(pop, 7);
        if (how == 1) sim.set_survival(Survival{});
        if (how == 2) { Survival s; s.max_age = 3; sim.set_survival(s); }
        sim.run(60);
        return genotypes(pop);
    };
    const auto plain = run(0);
    check(run(1) == plain && run(2) == plain, "a survival rate of 0 leaves the results as they are");

    AlleleTable table;
    Pop pop(10, 10, BernoulliInfiniteAlleles{0.0}, MultiBreakpoint{1.0}, NeutralFitness{}, table);
    AdvancedSimulation<Pop> sim(pop, 1);
    Survival bad;
    bad.rate = 1.5;
    check(throws<std::invalid_argument>([&] { sim.set_survival(bad); }) && !sim.survival(), "rates outside [0, 1] are refused");
    check_near(mean_age(0.8), 4.0, 1e-12, "expected mean age");
    check_near(generation_time(0.8), 5.0, 1e-12, "expected generation time");
    check_near(overlap_effective_size(100, 0.5), 100 / 0.75, 1e-9, "expected effective size");
    check_near(overlap_diversity(100, 1e-4, 0.5), 0.04 / 1.5, 1e-12, "expected diversity");
    check_near(overlap_diversity(100, 1e-4, 0.0), 0.04, 1e-12, "which is 4 N mu without overlap");
}

// ── Who lives on ────────────────────────────────────────────────────────────
static void test_survivors() {
    AlleleTable table;
    Pop pop(400, 300, BernoulliInfiniteAlleles{1e-3}, MultiBreakpoint{2.0}, NeutralFitness{}, table);
    AdvancedSimulation<Pop> sim(pop, 3);
    Survival life;
    life.rate = 0.7;
    sim.set_survival(life).enable_ancestry();
    for (std::size_t i = 0; i < 400; ++i) pop.individuals()[i].info_fields = {double(i)};
    sim.run(30);

    bool same = true, older = true, newborn = true, recorded = true;
    std::size_t survivors = 0, steps = 0;
    for (int step = 0; step < 20; ++step) {
        std::vector<std::vector<AlleleID>> before;
        std::vector<std::uint16_t> age;
        for (std::size_t i = 0; i < 400; ++i) { before.push_back(row(pop, i)); age.push_back(pop.individuals()[i].age); }
        const Generation g = sim.generation();
        sim.run(1);
        std::map<std::size_t, std::size_t> parent;
        for (const BirthRecord* r : sim.ancestry()->offspring_of_generation(g + 1)) parent[r->offspring.index] = r->parent0.index;
        for (std::size_t i = 0; i < 400; ++i) {
            const Individual& who = pop.individuals()[i];
            if (who.age > 0) {
                ++survivors;
                same = same && row(pop, i) == before[i];                 // also no new mutations
                older = older && who.age == age[i] + 1 && who.index == i;
                recorded = recorded && parent.at(i) == i;
            } else {
                newborn = newborn && row(pop, i) != before[i];           // with this much mutation
            }
        }
        ++steps;
    }
    check(same, "survivors keep their genomes, without new mutations");
    check(older, "and are a step older, in their place");
    check(newborn, "newborns are new");
    check(recorded, "the ancestry says who lived on");
    check_near(double(survivors) / double(400 * steps), 0.7, 0.02, "the share that lives on");

    // Ages are as expected after a while.
    sim.run(100);
    double sum = 0;
    std::size_t young = 0, n = 0;
    for (int k = 0; k < 40; ++k) {
        sim.run(5);
        sum += mean_age(pop.individuals());
        for (const Individual& who : pop.individuals()) { young += who.age == 0; ++n; }
    }
    check_near(sum / 40, mean_age(0.7), 0.15, "mean age");
    check_near(double(young) / double(n), 0.3, 0.02, "share of newborns");

    // Nobody passes the oldest age.
    AlleleTable t2;
    Pop capped(300, 50, BernoulliInfiniteAlleles{0.0}, MultiBreakpoint{1.0}, NeutralFitness{}, t2);
    AdvancedSimulation<Pop> sim2(capped, 4);
    Survival brief;
    brief.rate = 0.95;
    brief.max_age = 3;
    sim2.set_survival(brief);
    std::uint16_t oldest = 0;
    for (int k = 0; k < 50; ++k) {
        sim2.run(1);
        for (const Individual& who : capped.individuals()) oldest = std::max(oldest, who.age);
    }
    check(oldest == 3, "nobody gets older than the oldest age");

    // draw_ages() gives that distribution at once.
    std::vector<Individual> crowd(20000);
    std::mt19937_64 rng(5);
    draw_ages(crowd, 0.7, rng);
    check_near(mean_age(crowd), mean_age(0.7), 0.1, "ages drawn for a start");
    draw_ages(crowd, 0.9, rng, 4);
    check(std::all_of(crowd.begin(), crowd.end(), [](const Individual& w) { return w.age < 4; }), "below the oldest age");
    check(throws<std::invalid_argument>([&] { draw_ages(crowd, 1.0, rng); }), "a rate of 1 has no such ages");
}

// ── Variation ───────────────────────────────────────────────────────────────
static double diversity(double rate, std::uint64_t seed) {
    const std::size_t N = 100, L = 2000;
    const double mu = 5e-5;
    AlleleTable table;
    Pop pop(N, L, BernoulliInfiniteAlleles{mu}, MultiBreakpoint{5.0}, NeutralFitness{}, table);
    AdvancedSimulation<Pop> sim(pop, seed);
    sim.set_gc_interval(50);
    Survival life;
    life.rate = rate;
    sim.set_survival(life);
    sim.run(Generation(double(8 * N) / (1 - rate)));
    double pi = 0;
    for (int k = 0; k < 30; ++k) {
        sim.run(Generation(20 / (1 - rate)));
        pi += compute_pi(pop.storage()) / double(L);
    }
    return pi / 30;
}
static void test_diversity() {
    for (const double rate : {0.0, 0.5, 0.8}) {
        double pi = 0;
        for (std::uint64_t seed = 1; seed <= 6; ++seed) pi += diversity(rate, 40 + seed) / 6;
        const double expected = overlap_diversity(100, 5e-5, rate);
        check_near(pi, expected, 0.12 * expected, "diversity with a survival rate of " + std::to_string(rate));
    }
}

// ── Age and fitness decide ──────────────────────────────────────────────────
static void test_life_histories() {
    // Only those of age 2 and more breed.
    {
        AlleleTable table;
        Pop pop(300, 50, BernoulliInfiniteAlleles{0.0}, MultiBreakpoint{1.0}, NeutralFitness{}, table);
        std::mt19937_64 rng(1);
        draw_ages(pop.individuals(), 0.8, rng);
        AdvancedSimulation<Pop> sim(pop, 8);
        Survival life;
        life.rate = 0.8;
        life.fecundity = [](const Individual& who) { return who.age >= 2 ? 1.0 : 0.0; };
        sim.set_survival(life).enable_ancestry();
        bool adults = true;
        std::size_t births = 0;
        for (int step = 0; step < 30; ++step) {
            std::vector<std::uint16_t> age;
            for (const Individual& who : pop.individuals()) age.push_back(who.age);
            const Generation g = sim.generation();
            sim.run(1);
            for (const BirthRecord* r : sim.ancestry()->offspring_of_generation(g + 1)) {
                if (pop.individuals()[r->offspring.index].age > 0) continue;
                ++births;
                adults = adults && age[r->parent0.index] >= 2 && age[r->parent1.index] >= 2;
            }
        }
        check(births > 1000 && adults && pop.size() == 300, "only those old enough are parents");
    }
    // All too young to breed: the survivors are the next generation, and go on from there.
    {
        AlleleTable table;
        Pop pop(200, 50, BernoulliInfiniteAlleles{0.0}, MultiBreakpoint{1.0}, NeutralFitness{}, table);
        AdvancedSimulation<Pop> sim(pop, 9);
        Survival life;
        life.rate = 0.9;
        life.fecundity = [](const Individual& who) { return who.age >= 1 ? 1.0 : 0.0; };
        sim.set_survival(life);
        sim.run(1);
        const std::size_t left = pop.size();
        check(left > 160 && left < 195 && !sim.extinct(), "without parents the survivors remain");
        check(std::all_of(pop.individuals().begin(), pop.individuals().end(), [](const Individual& w) { return w.age == 1; }),
              "a step older");
        bool numbered = true;
        for (std::size_t i = 0; i < pop.size(); ++i) numbered = numbered && pop.individuals()[i].index == i;
        sim.run(20);
        check(numbered && pop.size() == left && mean_age(pop.individuals()) > 2, "and the population goes on at that size");

        // Nobody survives and nobody breeds: extinct.
        AlleleTable t2;
        Pop gone(50, 10, BernoulliInfiniteAlleles{0.0}, MultiBreakpoint{1.0}, NeutralFitness{}, t2);
        AdvancedSimulation<Pop> sim2(gone, 9);
        Survival none;
        none.fecundity = [](const Individual&) { return 0.0; };
        sim2.set_survival(none);
        sim2.run(3);
        check(sim2.extinct() && gone.size() == 0, "nobody left");
    }
    // Survival that depends on fitness: an allele that shortens life becomes rare, though parents are chosen alike.
    {
        auto frequency = [](bool viability) {
            AlleleTable table;
            const AlleleID frail = table.new_allele({0, -0.4, 0.5, "frail"});
            using Sel = Population<DenseHaplotypes, BernoulliInfiniteAlleles, MultiBreakpoint, MultiplicativeFitness>;
            Sel pop(2000, 20, BernoulliInfiniteAlleles{0.0}, MultiBreakpoint{1.0}, MultiplicativeFitness{}, table);
            for (std::size_t h = 0; h < 4000; h += 2) pop.storage().hap_ptr(h)[5] = frail;
            AdvancedSimulation<Sel> sim(pop, 12);
            Survival life;
            if (viability) life.chance = [](const Individual&, Fitness w) { return 0.9 * w; };
            else life.rate = 0.9 * 0.8;
            // Fitness does not choose the parents here: fecundity undoes it.
            auto undo = std::make_shared<std::vector<double>>(2000, 1.0);
            sim.events().on_post_fitness = [undo](Generation, const Sel& p) {
                for (std::size_t i = 0; i < p.size(); ++i) (*undo)[i] = 1.0 / p.fitness()[i];
            };
            life.fecundity = [undo](const Individual& who) { return (*undo)[who.index]; };
            sim.set_survival(life);
            sim.run(60);
            std::size_t copies = 0;
            for (std::size_t h = 0; h < 4000; ++h) copies += pop.storage().get(h, 5) == frail;
            return double(copies) / 4000;
        };
        const double with = frequency(true), without = frequency(false);
        check(with < 0.2 && std::abs(without - 0.5) < 0.1, "shorter lives select: " + std::to_string(with) + " against " + std::to_string(without));
    }
    // The chance sees the age.
    {
        AlleleTable table;
        Pop pop(500, 10, BernoulliInfiniteAlleles{0.0}, MultiBreakpoint{1.0}, NeutralFitness{}, table);
        AdvancedSimulation<Pop> sim(pop, 13);
        Survival life;
        life.chance = [](const Individual& who, Fitness) { return who.age < 2 ? 1.0 : 0.0; };     // everybody dies at 2
        sim.set_survival(life);
        std::uint16_t oldest = 0;
        std::size_t newborns = 0;
        for (int k = 0; k < 30; ++k) {
            sim.run(1);
            for (const Individual& who : pop.individuals()) oldest = std::max(oldest, who.age);
            if (k % 3 == 2) newborns += std::size_t(std::count_if(pop.individuals().begin(), pop.individuals().end(), [](const Individual& w) { return w.age == 0; }));
        }
        check(oldest == 2 && newborns == 10 * 500, "a chance by age: all live two steps and are then replaced together");
    }
}

// ── With the rest of the library ────────────────────────────────────────────
static void test_together() {
    // Several threads give what one gives; run in pieces as in one go.
    auto run = [](std::size_t threads, bool pieces) {
        AlleleTable table;
        Pop pop(700, 100, BernoulliInfiniteAlleles{1e-4}, MultiBreakpoint{1.0}, NeutralFitness{}, table);
        AdvancedSimulation<Pop> sim(pop, 21);
        Survival life;
        life.rate = 0.6;
        sim.set_survival(life).set_threads(threads);
        if (pieces) { sim.run(7); sim.run(13); } else sim.run(20);
        std::vector<AlleleID> all = genotypes(pop);
        for (const Individual& who : pop.individuals()) all.push_back(who.age);
        return all;
    };
    check(run(1, false) == run(4, false), "the same on one thread and on four");
    check(run(1, false) == run(1, true), "the same in pieces");
    {
        AlleleTable a, b;
        Pop first(100, 50, BernoulliInfiniteAlleles{1e-3}, MultiBreakpoint{1.0}, NeutralFitness{}, a);
        Pop second(100, 50, BernoulliInfiniteAlleles{1e-3}, MultiBreakpoint{1.0}, NeutralFitness{}, b);
        AdvancedSimulation<Pop> s1(first, 21), s2(second, 21);
        Survival life;
        life.rate = 0.6;
        s1.set_survival(life, 1);
        s2.set_survival(life, 2);
        s1.run(10);
        s2.run(10);
        check(genotypes(first) != genotypes(second), "another seed, other survivors");
    }

    // The genealogy follows those who live on.
    {
        AlleleTable table;
        Pop pop(60, 40, BernoulliInfiniteAlleles{2e-3}, MultiBreakpoint{1.0}, NeutralFitness{}, table);
        AdvancedSimulation<Pop> sim(pop, 31);
        Survival life;
        life.rate = 0.7;
        sim.set_survival(life).enable_tree_sequence();
        sim.run(80);
        const TreeSequence& ts = sim.tree_sequence();
        const std::size_t n = ts.nodes.size(), H = 120;
        bool valid = ts.num_samples() == H, same = true;
        for (const auto& e : ts.edges) valid = valid && e.left < e.right && e.parent < e.child && e.child < n;
        std::vector<std::vector<TreeSequence::Mutation>> at(40);
        for (const auto& m : ts.mutations) at[m.site].push_back(m);
        for (SiteIndex site = 0; site < 40; ++site) {
            std::vector<std::uint32_t> parent(n, std::uint32_t(n));
            for (const auto& e : ts.edges) if (e.left <= site && site < e.right) parent[e.child] = e.parent;
            std::vector<AlleleID> state(n, kRefAllele);
            std::vector<std::vector<AlleleID>> here(n);
            for (const auto& m : at[site]) here[m.node].push_back(m.allele);
            for (std::size_t x = 0; x < n; ++x) {
                if (parent[x] < n) state[x] = state[parent[x]];
                if (!here[x].empty()) state[x] = here[x].back();
            }
            for (std::size_t h = 0; h < H; ++h) same = same && state[ts.first_sample() + h] == pop.storage().get(h, site);
        }
        check(valid, "tree sequence with survivors: valid");
        check(same, "tree sequence with survivors: gives the genotypes");
    }

    // Demes keep their sizes, and survivors stay where they are.
    {
        AlleleTable table;
        Pop pop(300, 50, BernoulliInfiniteAlleles{1e-4}, MultiBreakpoint{1.0}, NeutralFitness{}, table);
        AdvancedSimulation<Pop> sim(pop, 41);
        sim.set_migration(DemeAssignment(300, 3), MigrationMatrix::island_model(3, 0.05));
        Survival life;
        life.rate = 0.6;
        sim.set_survival(life);
        bool stay = true;
        std::size_t survivors = 0;
        for (int k = 0; k < 40; ++k) {
            std::vector<DemeID> deme;
            for (const Individual& who : pop.individuals()) deme.push_back(who.deme);
            sim.run(1);
            for (std::size_t i = 0; i < pop.size(); ++i)
                if (pop.individuals()[i].age > 0) { ++survivors; stay = stay && pop.individuals()[i].deme == deme[i]; }
        }
        std::size_t sizes[3] = {0, 0, 0};
        for (const Individual& who : pop.individuals()) ++sizes[who.deme];
        check(stay && sizes[0] == 100 && sizes[1] == 100 && sizes[2] == 100, "demes keep their sizes and their survivors");
        check_near(double(survivors) / (300.0 * 40), 0.6, 0.03, "survival with demes");
    }

    // A population that shrinks loses those beyond its new size; one that grows adds newborns.
    {
        AlleleTable table;
        Pop pop(200, 50, BernoulliInfiniteAlleles{0.0}, MultiBreakpoint{1.0}, NeutralFitness{}, table);
        AdvancedSimulation<Pop> sim(pop, 51);
        DemographicSchedule sched;
        sched.add_size_change(5, 80);
        sched.add_size_change(10, 240);
        sim.set_demographics(sched);
        Survival life;
        life.rate = 0.9;
        sim.set_survival(life);
        sim.run(6);
        const std::size_t small = pop.size();
        sim.run(5);
        std::size_t newborns = 0;
        for (const Individual& who : pop.individuals()) newborns += who.age == 0;
        check(small == 80 && pop.size() == 240 && newborns >= 160, "sizes follow the schedule");
    }

    // Two sexes and what is learned stay with those who live on.
    {
        AlleleTable table;
        using Rec = WithRules<MultiBreakpoint, Learning>;
        using Cult = Population<DenseHaplotypes, BernoulliInfiniteAlleles, Rec, NeutralFitness>;
        Learning learning;
        learning.success = 0.0;                            // nobody learns: only the first generation has the habit
        Cult pop(400, 20, BernoulliInfiniteAlleles{0.0}, Rec{{1.0}, learning}, NeutralFitness{}, table);
        teach(pop.individuals(), 0, [](std::size_t) { return 1.0; });
        for (std::size_t i = 0; i < 400; ++i) pop.individuals()[i].sex = i % 2 ? Sex::Male : Sex::Female;
        AdvancedSimulation<Cult, FitnessProportionate, SexualMating> sim(pop, 61);
        Survival life;
        life.rate = 0.8;
        sim.set_survival(life);
        sim.run(5);
        bool kept = true;
        std::size_t elders = 0;
        for (std::size_t i = 0; i < 400; ++i) {
            const Individual& who = pop.individuals()[i];
            const bool has = !who.info_fields.empty() && who.info_fields[0] == 1.0;
            if (who.age == 5) ++elders;
            kept = kept && has == (who.age == 5) && who.sex == (i % 2 ? Sex::Male : Sex::Female);
        }
        check(kept && elders > 80, "what was learned, and the sex, stay with the survivors");
    }
}

int main() {
    test_off();
    test_survivors();
    test_diversity();
    test_life_histories();
    test_together();
    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
