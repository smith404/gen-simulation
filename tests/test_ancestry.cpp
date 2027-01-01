// =============================================================================
// test_ancestry.cpp — Checks on the recorded pedigree, against the genotypes it
// should explain.  Exits non-zero on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -o test_ancestry tests/test_ancestry.cpp
//   ./test_ancestry
// =============================================================================
#include "genetics/gensim.hpp"

#include <algorithm>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

using namespace gensim;

static int g_checks = 0, g_failures = 0;

static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_failures; std::printf("FAIL: %s\n", what.c_str()); }
}

struct NoMutation {
    template <typename Storage>
    void operator()(Storage&, AlleleTable&, Generation, std::mt19937_64&) const {}
};

// Founder haplotypes carry distinct alleles, so the genotypes show who the
// ancestors were.
template <typename Mating>
static void test_pedigree(const std::string& name) {
    const std::size_t N = 12, L = 30;
    const Generation G = 8;
    AlleleTable table;
    using Pop = Population<DenseHaplotypes, NoMutation, MultiBreakpoint, NeutralFitness>;
    Pop pop(N, L, {}, {2.0}, {}, table);
    for (std::size_t h = 0; h < 2 * N; ++h)
        std::fill_n(pop.storage().hap_ptr(h), L, static_cast<AlleleID>(h + 1));
    for (std::size_t i = 0; i < N; ++i)
        pop.individuals()[i].sex = i % 2 ? Sex::Male : Sex::Female;

    std::vector<DenseHaplotypes> history{pop.storage()};
    AdvancedSimulation<Pop, FitnessProportionate, Mating> sim(pop, 9);
    sim.enable_ancestry();
    SimulationEvents<Pop> events;
    events.on_generation_end = [&](Generation, const Pop& p) { history.push_back(p.storage()); };
    sim.set_events(events);
    sim.run(G);

    const AncestryTracker& a = *sim.ancestry();
    check(a.size() == N * G, name + ": one record per birth");

    bool explained = true, breeders = true;
    for (Generation g = 1; g <= G; ++g) {
        const auto births = a.offspring_of_generation(g);
        std::set<std::size_t> parents;
        for (std::size_t i = 0; i < births.size(); ++i) {
            const BirthRecord& r = *births[i];
            explained = explained && r.offspring == IndividualID{g, i} &&
                        r.parent0.gen == g - 1 && r.parent1.gen == g - 1;
            parents.insert({r.parent0.index, r.parent1.index});
            for (std::size_t s = 0; s < L; ++s)
                for (std::size_t side = 0; side < 2; ++side) {
                    const std::size_t p = side ? r.parent1.index : r.parent0.index;
                    const AlleleID x = history[g].get(2 * i + side, s);
                    explained = explained && (x == history[g - 1].get(2 * p, s) ||
                                              x == history[g - 1].get(2 * p + 1, s));
                }
        }
        breeders = breeders && births.size() == N && a.effective_breeders(g) == parents.size();
    }
    check(explained, name + ": every allele comes from the recorded parent");
    check(breeders, name + ": number of breeders");

    const auto line = a.trace_lineage({G, 3});
    bool chain = line.size() == G + 1 && line.back().gen == 0;
    for (std::size_t k = 0; k + 1 < line.size(); ++k)
        chain = chain && a.find(line[k])->parent0 == line[k + 1];
    check(chain, name + ": maternal line back to the founders");
    check(a.trace_lineage({G, 3}, 2).size() == 3, name + ": limited depth");
    check(!a.find({G + 1, 0}) && !a.find({0, 0}), name + ": no record for others");

    AncestryTracker pruned = a;
    pruned.prune_before(G);
    check(pruned.size() == N && pruned.trace_lineage({G, 3}).size() == 2, name + ": pruned");
}

int main() {
    test_pedigree<RandomMating>("random mating");
    test_pedigree<SexualMating>("two sexes");
    test_pedigree<ClonalMating>("clonal");
    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
