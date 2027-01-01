// =============================================================================
// test_statistics.cpp — Checks the summary statistics against brute-force
// calculations from their definitions, and against theory.  Exits non-zero on
// failure.
//
//   g++ -O2 -std=c++20 -Iinclude -o test_statistics tests/test_statistics.cpp
//   ./test_statistics
//
// All seeds are fixed, so results are reproducible.
// =============================================================================
#include "genetics/gensim.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <numeric>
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
          what + ": got " + std::to_string(got) + ", want " + std::to_string(want));
}

// A backend the library has no special code for, to test the generic versions.
struct GenericStorage : DenseHaplotypes { using DenseHaplotypes::DenseHaplotypes; };

// ── Test data: rows are haplotypes, columns are sites ───────────────────────
using Table = std::vector<std::vector<AlleleID>>;

template <typename Storage>
static Storage load(const Table& t) {
    Storage s(t.size() / 2, t[0].size());
    for (std::size_t h = 0; h < t.size(); ++h)
        for (std::size_t i = 0; i < t[0].size(); ++i)
            if (t[h][i] != kRefAllele) s.offspring_set(h, i, t[h][i]);
    s.swap_buffers();
    return s;
}

// A mix of sites: all reference, fixed derived, two alleles, several alleles
// with and without the reference.
static Table random_table(std::size_t H, std::size_t L, std::mt19937_64& rng) {
    Table t(H, std::vector<AlleleID>(L));
    for (std::size_t i = 0; i < L; ++i) {
        const AlleleID lo = AlleleID(rng() % 2), kinds = AlleleID(1 + rng() % 4);
        for (auto& row : t) row[i] = lo + AlleleID(rng() % kinds);
    }
    return t;
}

// ── Brute force, straight from the definitions ──────────────────────────────
using Haps = std::vector<std::size_t>;

static Haps haps_of(const std::vector<std::size_t>& inds) {
    Haps h;
    for (auto i : inds) { h.push_back(2 * i); h.push_back(2 * i + 1); }
    return h;
}
// Mean differences per pair of distinct haplotypes, over sites [from, to).
static double diff_within(const Table& t, const Haps& hs, std::size_t from, std::size_t to) {
    double d = 0, pairs = 0;
    for (std::size_t a = 0; a < hs.size(); ++a)
        for (std::size_t b = a + 1; b < hs.size(); ++b, ++pairs)
            for (std::size_t i = from; i < to; ++i) d += t[hs[a]][i] != t[hs[b]][i];
    return d / pairs;
}
static double diff_between(const Table& t, const Haps& x, const Haps& y,
                           std::size_t from, std::size_t to) {
    double d = 0;
    for (auto a : x) for (auto b : y)
        for (std::size_t i = from; i < to; ++i) d += t[a][i] != t[b][i];
    return d / double(x.size() * y.size());
}
// 1 - sum p^2, i.e. differences between two draws with replacement.
static double het(const Table& t, const Haps& hs, std::size_t site) {
    return diff_between(t, hs, hs, site, site + 1);
}

template <typename Storage>
static void test_against_brute_force(const std::string& name) {
    std::mt19937_64 rng(11);
    for (int rep = 0; rep < 20; ++rep) {
        const std::size_t N = 9, L = 40;
        const Table t = random_table(2 * N, L, rng);
        const Storage s = load<Storage>(t);
        Haps all(2 * N);
        std::iota(all.begin(), all.end(), std::size_t{0});

        // Diversity
        std::size_t S = 0;
        double H = 0;
        for (std::size_t i = 0; i < L; ++i) {
            S += std::any_of(t.begin(), t.end(), [&](auto& r) { return r[i] != t[0][i]; });
            H += het(t, all, i) / double(L);
        }
        const double pi = diff_within(t, all, 0, L);
        const auto sum = compute_summary(s);
        check(s.count_segregating_sites() == S, name + ": count_segregating_sites");
        check(sum.segregating_sites == S, name + ": summary segregating sites");
        check_near(compute_pi(s), pi, 1e-9, name + ": compute_pi");
        check_near(sum.pi, pi, 1e-9, name + ": summary pi");
        check_near(sum.mean_heterozygosity, H, 1e-9, name + ": heterozygosity");
        check_near(sum.theta_w, compute_theta_w(S, 2 * N), 1e-9, name + ": theta_w");
        check_near(sum.tajimas_d, compute_tajimas_d(pi, compute_theta_w(S, 2 * N), S, 2 * N),
                   1e-9, name + ": Tajima's D");

        // Differentiation between unequal demes of 2, 3 and 4 individuals
        const DemeAssignment demes(std::vector<DemeID>{0, 1, 2, 2, 1, 0, 2, 1, 2});
        const Haps a = haps_of(demes.individuals_in(0)), b = haps_of(demes.individuals_in(1));
        double Hs = 0, Ht = 0;
        for (std::size_t i = 0; i < L; ++i) {
            double hs = 0;
            for (DemeID d = 0; d < 3; ++d)
                hs += het(t, haps_of(demes.individuals_in(d)), i) * double(demes.deme_size(d)) / double(N);
            const double ht = het(t, all, i);
            Hs += hs;
            Ht += ht;
            check_near(nei_gst_site(s, i, demes), ht > 0 ? 1 - hs / ht : 0, 1e-9,
                       name + ": per-site Gst");
            const double w = (diff_within(t, a, i, i + 1) + diff_within(t, b, i, i + 1)) / 2;
            const double x = diff_between(t, a, b, i, i + 1);
            check_near(hudson_fst_site(s, i, demes.individuals_in(0), demes.individuals_in(1)),
                       x > 0 ? 1 - w / x : 0, 1e-9, name + ": per-site Hudson Fst");
        }
        check_near(nei_gst(s, demes), 1 - Hs / Ht, 1e-9, name + ": Gst");
        const double fst = 1 - (diff_within(t, a, 0, L) + diff_within(t, b, 0, L)) / 2 /
                               diff_between(t, a, b, 0, L);
        check_near(hudson_fst(s, demes.individuals_in(0), demes.individuals_in(1)), fst,
                   1e-9, name + ": Hudson Fst");
        check_near(pairwise_fst_matrix(s, demes)[1][0], fst, 1e-9, name + ": Fst matrix");

        // Inbreeding
        double mean = 0;
        for (std::size_t i = 0; i < N; ++i) {
            const double f = 1 - diff_within(t, {2 * i, 2 * i + 1}, 0, L) / pi;
            mean += f / double(N);
            check_near(individual_fis(s, i), f, 1e-9, name + ": individual Fis");
        }
        check_near(mean_fis(s), mean, 1e-9, name + ": mean Fis");

        // LD: squared correlation of "not the baseline allele", over variable sites
        auto indicator = [&](std::size_t i) {
            std::map<AlleleID, int> n;
            for (auto& r : t) ++n[r[i]];
            AlleleID base = t[0][i];
            for (auto& r : t) if (n[r[i]] > n[base]) base = r[i];   // first of any ties
            if (n.count(kRefAllele)) base = kRefAllele;
            std::vector<double> v;
            for (auto& r : t) v.push_back(r[i] != base);
            return v;
        };
        std::map<std::size_t, std::pair<double, std::size_t>> bins;
        for (std::size_t i = 0; i < L; ++i)
            for (std::size_t j = i + 1; j < L; ++j) {
                const auto x = indicator(i), y = indicator(j);
                const double n = double(x.size());
                const double mx = std::accumulate(x.begin(), x.end(), 0.0) / n;
                const double my = std::accumulate(y.begin(), y.end(), 0.0) / n;
                double c = 0;
                for (std::size_t h = 0; h < x.size(); ++h) c += (x[h] - mx) * (y[h] - my) / n;
                const double var = mx * (1 - mx) * my * (1 - my);
                const double r2 = var > 1e-12 ? c * c / var : 0;
                check_near(compute_ld(s, i, j).r_sq, r2, 1e-9, name + ": r2");
                if (var > 1e-12) {
                    auto& bin = bins[(j - i - 1) / 7];
                    bin.first += r2;
                    ++bin.second;
                }
            }
        const auto decay = compute_ld_decay(s, 7);
        check(decay.size() == bins.size(), name + ": number of LD decay bins");
        for (const auto& p : decay) {
            const auto& [total, n] = bins[p.distance / 7 - 1];
            check(p.n_pairs == n, name + ": LD decay pair count");
            check_near(p.mean_r_sq, total / double(n), 1e-9, name + ": LD decay mean r2");
        }
    }
}

// ── Sites without variation must not matter ─────────────────────────────────
static void test_monomorphic_sites_ignored() {
    std::mt19937_64 rng(5);
    const Table t = random_table(20, 10, rng);
    Table padded = t;
    for (auto& row : padded) { row.resize(500, kRefAllele); row[400] = 9; }
    const auto a = load<DenseHaplotypes>(t), b = load<DenseHaplotypes>(padded);
    const DemeAssignment demes(10, 2);
    check_near(nei_gst(b, demes), nei_gst(a, demes), 1e-9, "Gst with invariant sites added");
    check_near(mean_fis(b), mean_fis(a), 1e-9, "Fis with invariant sites added");
    check_near(compute_ld_decay(b, 10)[0].mean_r_sq, compute_ld_decay(a, 10)[0].mean_r_sq,
               1e-9, "LD decay with invariant sites added");
    check(compute_ld_decay(b, 10).size() == 1, "empty LD decay bins are omitted");

    const DenseHaplotypes none(10, 50);
    check(nei_gst(none, demes) == 0 && mean_fis(none) == 0 && compute_pi(none) == 0 &&
          hudson_fst(none, demes.individuals_in(0), demes.individuals_in(1)) == 0 &&
          compute_ld_decay(none).empty(), "a population without variation");
}

// ── Known answers ───────────────────────────────────────────────────────────
static void test_known_values() {
    // Each deme fixed for its own mutation: complete differentiation.
    Table t(20, std::vector<AlleleID>(50, kRefAllele));
    for (std::size_t h = 0; h < 20; ++h) t[h][7] = h < 10 ? 1 : 2;
    const auto s = load<DenseHaplotypes>(t);
    const DemeAssignment demes(10, 2);
    check_near(hudson_fst(s, demes.individuals_in(0), demes.individuals_in(1)), 1, 1e-9,
               "Hudson Fst, demes fixed for different mutations");
    check_near(nei_gst(s, demes), 1, 1e-9, "Gst, demes fixed for different mutations");
    check_near(mean_fis(s), 1, 1e-9, "Fis without heterozygotes");
}

// When a bin has more pairs than the cap, the pairs used must represent the
// whole genome.  Here r2 is 1 in the left half and near 0 in the right half.
static void test_ld_sampling() {
    std::mt19937_64 rng(8);
    Table t(200, std::vector<AlleleID>(400));
    for (std::size_t h = 0; h < t.size(); ++h)
        for (std::size_t i = 0; i < 400; ++i)
            t[h][i] = i < 200 ? AlleleID(h % 2) : AlleleID(rng() % 2);
    const auto s = load<DenseHaplotypes>(t);
    const auto all = compute_ld_decay(s, 20, 0, 0, 1000000);
    const auto some = compute_ld_decay(s, 20, 0, 0, 500);
    for (std::size_t b = 0; b < all.size(); ++b) {
        check(some[b].n_pairs == std::min<std::size_t>(all[b].n_pairs, 500),
              "LD decay pair cap");
        check_near(some[b].mean_r_sq, all[b].mean_r_sq, 0.03, "LD decay with sampled pairs");
    }
}

// ── Theory ──────────────────────────────────────────────────────────────────
struct NoMutation {
    template <typename Storage>
    void operator()(Storage&, AlleleTable&, Generation, std::mt19937_64&) const {}
};

// Half the haplotypes carry allele 1 at each site, in random combinations.
static void fill_half(DenseHaplotypes& s, std::mt19937_64& rng) {
    std::vector<AlleleID> column(s.num_haplotypes());
    for (std::size_t h = 0; h < column.size(); ++h) column[h] = AlleleID(h % 2);
    for (std::size_t i = 0; i < s.num_sites(); ++i) {
        std::shuffle(column.begin(), column.end(), rng);
        for (std::size_t h = 0; h < column.size(); ++h) s.hap_ptr(h)[i] = column[h];
    }
}

// With selfing rate c, Fis tends to c / (2 - c).
static void test_fis_selfing() {
    for (double rate : {0.0, 0.5, 1.0}) {
        double f = 0;
        const int reps = 10;
        for (int r = 0; r < reps; ++r) {
            AlleleTable table;
            (void)table.new_allele({});
            using Pop = Population<DenseHaplotypes, NoMutation, MultiBreakpoint, NeutralFitness>;
            Pop pop(300, 100, {}, {20.0}, {}, table);
            std::mt19937_64 rng(r);
            fill_half(pop.storage(), rng);
            AdvancedSimulation<Pop, FitnessProportionate, SelfingMating>
                sim(pop, 50 + r, {}, {rate});
            sim.run(12);
            f += mean_fis(pop.storage()) / reps;
        }
        check_near(f, rate / (2 - rate), 0.02, "Fis at selfing rate " + std::to_string(rate));
    }
}

// Two isolated populations of N, t generations after a split:
// Fst = 1 - (1 - 1/(2N))^(t-1) with the unbiased within-deme estimate.
static void test_fst_after_split() {
    const std::size_t N = 25, L = 200;
    const Generation T = 20;
    double f = 0;
    const int reps = 60;
    for (int r = 0; r < reps; ++r) {
        AlleleTable table;
        (void)table.new_allele({});
        using Pop = Population<DenseHaplotypes, NoMutation, MultiBreakpoint, NeutralFitness>;
        Table both;
        for (int k = 0; k < 2; ++k) {
            Pop pop(N, L, {}, {20.0}, {}, table);
            std::mt19937_64 rng(2 * r + k);
            fill_half(pop.storage(), rng);
            Simulation<Pop> sim(pop, 900 + 2 * r + k);
            sim.run(T);
            for (std::size_t h = 0; h < 2 * N; ++h)
                both.emplace_back(pop.storage().hap_ptr(h), pop.storage().hap_ptr(h) + L);
        }
        const DemeAssignment demes(2 * N, 2);
        f += hudson_fst(load<DenseHaplotypes>(both), demes.individuals_in(0),
                        demes.individuals_in(1)) / reps;
    }
    check_near(f, 1 - std::pow(1 - 1.0 / (2 * N), double(T - 1)), 0.02, "Fst after a split");
}

// In a long run without GC every site ends up with its reference allele
// replaced; diversity must still be at its equilibrium, and GC must not
// change any of these statistics.
static void test_long_run() {
    using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles,
                           MultiBreakpoint, NeutralFitness>;
    const std::size_t N = 10, L = 200;
    const double u = 1e-3, n = 2 * N, keep = (1 - u) * (1 - u);
    // Chance of identity for two haplotypes: F = keep (1/n + (1 - 1/n) F).
    const double want = double(L) * (1 - keep / n / (1 - keep * (1 - 1 / n)));
    double pi = 0;
    int samples = 0;
    bool same = true;
    for (int r = 0; r < 10; ++r) {
        AlleleTable t1, t2;
        Pop a(N, L, {u}, {1.0}, {}, t1), b(N, L, {u}, {1.0}, {}, t2);
        AdvancedSimulation<Pop> s1(a, r), s2(b, r);
        s2.set_gc_interval(10);
        s1.run(5000);
        s2.run(5000);
        for (int k = 0; k < 100; ++k, ++samples) {
            s1.run(30);
            s2.run(30);
            const auto x = compute_summary(a.storage()), y = compute_summary(b.storage());
            pi += x.pi;
            same = same && x.segregating_sites == y.segregating_sites &&
                   std::abs(x.pi - y.pi) < 1e-9 && std::abs(x.tajimas_d - y.tajimas_d) < 1e-9;
        }
    }
    check_near(pi / samples, want, 0.05 * want, "pi after many substitutions");
    check(same, "GC changed S, pi or Tajima's D");
}

int main() {
    test_against_brute_force<DenseHaplotypes>("Dense");
    test_against_brute_force<SparseVariants>("Sparse");
    test_against_brute_force<GenericStorage>("Generic");
    test_monomorphic_sites_ignored();
    test_known_values();
    test_ld_sampling();
    test_fis_selfing();
    test_fst_after_split();
    test_long_run();

    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
