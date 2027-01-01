// =============================================================================
// test_chromosome.cpp — Checks on the inheritance of autosomes, sex chromosomes
// and mitochondrial DNA.  Exits non-zero on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -o test_chromosome tests/test_chromosome.cpp
//   ./test_chromosome
// =============================================================================
#include "genetics/gensim.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gensim;

static int g_checks = 0, g_failures = 0;

static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_failures; std::printf("FAIL: %s\n", what.c_str()); }
}

template <typename F>
static bool rejected(F f) {
    try { f(); } catch (const std::invalid_argument&) { return true; }
    return false;
}

enum : std::size_t { kAuto, kX, kY, kMito };
constexpr std::size_t kSites = 20;

static GenomeSpec genome() {
    auto g = GenomeSpec::uniform_autosomes(1, kSites, 0.05);
    g.add_sex_chromosomes(kSites, kSites, 0.05).add_mitochondrial(kSites);
    return g;
}

// Alleles name the founder haplotype they come from: h + 1.
static void label_founders(MultiChromGenome& g, const std::vector<Sex>& sex) {
    auto fill = [&](std::size_t h, std::size_t c) {
        for (std::size_t s = 0; s < kSites; ++s)
            g.offspring_set(h, c, s, static_cast<AlleleID>(h + 1));
    };
    for (std::size_t i = 0; i < sex.size(); ++i) {
        fill(2 * i, kAuto); fill(2 * i + 1, kAuto);
        fill(2 * i, kX);
        fill(sex[i] == Sex::Female ? 2 * i + 1 : 2 * i, kX);
        if (sex[i] == Sex::Male) fill(2 * i + 1, kY);
        fill(2 * i, kMito);
    }
    g.swap_buffers();
}

// Follow every chromosome for many generations against an independent record of
// the paternal and maternal lines.
static void test_lineages() {
    const std::size_t N = 40;
    std::mt19937_64 rng(5);
    std::vector<Sex> sex(N);
    for (std::size_t i = 0; i < N; ++i) sex[i] = i % 2 ? Sex::Male : Sex::Female;

    MultiChromGenome g(N, genome());
    label_founders(g, sex);
    std::vector<AlleleID> y(N), mito(N);      // expected, by line of descent
    for (std::size_t i = 0; i < N; ++i) {
        y[i]    = sex[i] == Sex::Male ? static_cast<AlleleID>(2 * i + 2) : kRefAllele;
        mito[i] = static_cast<AlleleID>(2 * i + 1);
    }

    bool y_ok = true, mito_ok = true, x_ok = true, auto_ok = true, empty_ok = true;
    for (int gen = 0; gen < 30; ++gen) {
        std::vector<std::size_t> mothers, fathers;
        for (std::size_t i = 0; i < N; ++i)
            (sex[i] == Sex::Male ? fathers : mothers).push_back(i);
        const auto parents = g;               // a copy, to compare with
        std::vector<Sex> child(N);
        std::vector<AlleleID> y2(N), mito2(N);
        std::vector<std::size_t> ma(N), pa(N);
        for (std::size_t i = 0; i < N; ++i) {
            ma[i] = mothers[rng() % mothers.size()];
            pa[i] = fathers[rng() % fathers.size()];
            child[i] = i < 2 ? (i ? Sex::Male : Sex::Female)
                             : (rng() % 2 ? Sex::Male : Sex::Female);
            g.reproduce(ma[i], pa[i], i, child[i], rng);
            y2[i]    = child[i] == Sex::Male ? y[pa[i]] : kRefAllele;
            mito2[i] = mito[ma[i]];
        }
        g.swap_buffers();
        sex = child; y = y2; mito = mito2;

        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t s = 0; s < kSites; ++s) {
                const bool male = sex[i] == Sex::Male;
                auto from = [&](std::size_t c, std::size_t hap, std::size_t p) {
                    const AlleleID a = g.get(hap, c, s);
                    return a == parents.get(2 * p, c, s) || a == parents.get(2 * p + 1, c, s);
                };
                y_ok     &= g.get(2 * i + 1, kY, s) == y[i];
                mito_ok  &= g.get(2 * i, kMito, s) == mito[i];
                x_ok     &= from(kX, 2 * i, ma[i]) && g.get(2 * i, kX, s) != kRefAllele;
                if (!male) x_ok &= g.get(2 * i + 1, kX, s) == parents.get(2 * pa[i], kX, s);
                auto_ok  &= from(kAuto, 2 * i, ma[i]) && from(kAuto, 2 * i + 1, pa[i]);
                empty_ok &= g.get(2 * i, kY, s) == kRefAllele &&
                            g.get(2 * i + 1, kMito, s) == kRefAllele &&
                            (!male || g.get(2 * i + 1, kX, s) == kRefAllele);
            }
    }
    check(y_ok,     "Y follows the paternal line to sons only");
    check(mito_ok,  "mtDNA follows the maternal line");
    check(x_ok,     "X comes from the mother, and to daughters also from the father");
    check(auto_ok,  "autosomes come from both parents");
    check(empty_ok, "slots without a copy hold the reference");
}

// Both copies are transmitted equally often, chromosomes independently.
static void test_segregation() {
    auto spec = GenomeSpec::uniform_autosomes(2, 2, 0.0);
    spec.add_sex_chromosomes(2, 2);
    const int n = 20000;
    MultiChromGenome g(2, spec);              // 0 is the mother, 1 the father
    for (std::size_t c = 0; c < 3; ++c)
        for (std::size_t s = 0; s < 2; ++s) g.offspring_set(1, c, s, 1);
    g.swap_buffers();
    std::mt19937_64 rng(8);
    int a = 0, b = 0, x = 0, same = 0;
    for (int k = 0; k < n; ++k) {
        g.meiosis(0, 0, Sex::Female, Sex::Male, true, rng);
        const auto& st = g.storage();
        const bool ga = st.offspring_get(0, 0), gb = st.offspring_get(0, 2),
                   gx = st.offspring_get(0, 4);
        a += ga; b += gb; x += gx; same += ga == gb;
    }
    auto half = [&](int k) { return std::abs(k - n / 2) < 5 * std::sqrt(n / 4.0); };
    check(half(a) && half(b), "autosomal copies segregate 1:1");
    check(half(x),            "a mother's X copies segregate 1:1");
    check(half(same),         "chromosomes assort independently");
}

static void test_errors() {
    std::mt19937_64 rng(1);
    MultiChromGenome g(2, genome());
    check(rejected([&] { g.meiosis(0, 1, Sex::Female, Sex::Male, true, rng); }),  "maternal gamete in the paternal slot");
    check(rejected([&] { g.meiosis(0, 0, Sex::Male, Sex::Male, true, rng); }),    "a male mother");
    check(rejected([&] { g.meiosis(0, 0, Sex::Hermaphrodite, Sex::Male, true, rng); }), "a hermaphrodite parent with sex chromosomes");
    check(rejected([&] { g.reproduce(0, 1, 0, Sex::Hermaphrodite, rng); }),       "hermaphrodite offspring with sex chromosomes");

    MultiChromGenome h(2, GenomeSpec::uniform_autosomes(2, 5).add_mitochondrial(3));
    check(!rejected([&] { h.meiosis(0, 0, Sex::Hermaphrodite, Sex::Hermaphrodite, true, rng);
                          h.meiosis(0, 1, Sex::Hermaphrodite, Sex::Hermaphrodite, false, rng); }),
          "hermaphrodites without sex chromosomes are fine");
}

int main() {
    test_lineages();
    test_segregation();
    test_errors();
    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
