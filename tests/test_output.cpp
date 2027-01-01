// =============================================================================
// test_output.cpp — Checks on the export formats.  Exits non-zero on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -o test_output tests/test_output.cpp
//   ./test_output
// =============================================================================
#include "genetics/gensim.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace gensim;

static int g_checks = 0, g_failures = 0;

static void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_failures; std::printf("FAIL: %s\n", what.c_str()); }
}

static std::vector<std::string> split(const std::string& text, char sep) {
    std::vector<std::string> out;
    std::istringstream is(text);
    for (std::string part; std::getline(is, part, sep);) out.push_back(part);
    return out;
}

// Three individuals, five sites:
//   0 reference only   1 one allele   2 five alleles   3 fixed   4 two alleles
struct Example {
    AlleleTable     table;
    DenseHaplotypes g{3, 5};

    Example() {
        for (int a = 1; a <= 9; ++a)
            (void)table.new_allele({0, a == 9 ? -0.25 : 0.0, a == 9 ? 0.1 : 0.5, a == 1 ? "odd; =name" : ""});
        const AlleleID rows[6][5] = {{0, 1, 2, 7, 0}, {0, 0, 3, 7, 8}, {0, 1, 4, 7, 9},
                                     {0, 1, 5, 7, 0}, {0, 0, 6, 7, 8}, {0, 0, 0, 7, 8}};
        for (std::size_t h = 0; h < 6; ++h)
            for (std::size_t s = 0; s < 5; ++s) g.offspring_set(h, s, rows[h][s]);
        g.swap_buffers();
    }
};

// ── VCF ─────────────────────────────────────────────────────────────────────
static void test_vcf() {
    Example e;
    std::ostringstream os;
    write_vcf(os, e.g, e.table, {}, {"a", "b"});
    std::vector<std::string> header, body;
    for (const auto& line : split(os.str(), '\n')) (line[0] == '#' ? header : body).push_back(line);

    check(header.front() == "##fileformat=VCFv4.2", "VCF: version first");
    check(header.back() == "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ta\tb\tind2", "VCF: columns");
    auto declared = [&](const std::string& start) {
        return std::any_of(header.begin(), header.end(),
                           [&](const std::string& h) { return h.rfind(start, 0) == 0; });
    };
    check(declared("##INFO=<ID=AID,") && declared("##INFO=<ID=LABEL,") && declared("##FORMAT=<ID=GT,") &&
          declared("##INFO=<ID=S,") && declared("##INFO=<ID=DOM,"),
          "VCF: fields are declared");
    check(declared("##ALT=<ID=A5,") && declared("##ALT=<ID=A6,") && !declared("##ALT=<ID=A4,"),
          "VCF: symbolic alleles are declared");

    const std::vector<std::string> expected = {
        "chr1\t2\t.\tA\tT\t.\t.\tAID=1;LABEL=odd%3B%20%3Dname\tGT\t1|0\t1|1\t0|0",
        "chr1\t3\t.\tA\tT,C,G,<A5>,<A6>\t.\t.\tAID=2,3,4,5,6\tGT\t1|2\t3|4\t5|0",
        "chr1\t4\t.\tA\tT\t.\t.\tAID=7\tGT\t1|1\t1|1\t1|1",
        "chr1\t5\t.\tA\tT,C\t.\t.\tAID=8,9;S=0,-0.25;DOM=0.5,0.1\tGT\t0|1\t2|0\t1|1"};
    check(body == expected, "VCF: records\n" + os.str());

    std::ostringstream un;
    VCFOptions opts;
    opts.phased = false;
    write_vcf(un, e.g, e.table, opts);
    check(un.str().find("\t1/2\t3/4\t5/0") != std::string::npos, "VCF: unphased");
    check(!write_vcf_file("/nonexistent/x.vcf", e.g, e.table), "VCF: an unwritable file is reported");
}

// ── Other formats ───────────────────────────────────────────────────────────
static void test_ms() {
    Example e;
    std::ostringstream os;
    write_ms(os, e.g, "gensim");
    os << 0.5;                                     // the stream's format is unchanged
    check(os.str() == "gensim 6 1\n0 0 0\n\n//\nsegsites: 3\n"
                      "positions: 0.200000 0.400000 0.800000\n"
                      "110\n011\n111\n110\n011\n001\n0.5", "ms\n" + os.str());

    DenseHaplotypes none(2, 5);
    std::ostringstream empty;
    write_ms(empty, none);
    check(empty.str() == "gensim 4 1\n0 0 0\n\n//\nsegsites: 0\n", "ms without variation");

    DenseHaplotypes big(1, 3000000);
    for (std::size_t s : {1999998u, 1999999u}) big.offspring_set(0, s, 1);
    big.swap_buffers();
    std::ostringstream close;
    write_ms(close, big);
    const auto p = split(split(close.str(), '\n')[5], ' ');
    check(p.size() == 3 && p[1] != p[2], "ms: neighbouring sites have different positions");
}

static std::string slurp(const std::string& path) {
    std::ifstream in(path);
    return {std::istreambuf_iterator<char>(in), {}};
}

static void test_files() {
    Example e;
    std::vector<Individual> inds(3);
    inds[0].sex = Sex::Male;
    inds[1].sex = Sex::Female;
    const std::string base = (std::filesystem::temp_directory_path() / "gensim_test_output").string();

    check(write_plink(base, e.g, inds), "PLINK: written");
    check(slurp(base + ".ped") == "FAM1 ind0 0 0 1 -9 1 1 2 1 2 2 2 2 1 2\n"
                                  "FAM1 ind1 0 0 2 -9 1 1 2 2 2 2 2 2 2 1\n"
                                  "FAM1 ind2 0 0 0 -9 1 1 1 1 2 1 2 2 2 2\n", "PLINK: .ped");
    check(split(slurp(base + ".map"), '\n')[4] == "1\tsnp4\t0\t5", "PLINK: .map");

    check(write_eigenstrat(base, e.g, inds), "EIGENSTRAT: written");
    check(slurp(base + ".geno") == "222\n102\n001\n000\n110\n", "EIGENSTRAT: .geno counts the reference");
    check(split(slurp(base + ".snp"), '\n')[1] == "snp1\t1\t0.0\t2\tA\tT", "EIGENSTRAT: .snp");
    check(slurp(base + ".ind") == "ind0\tM\tPop1\nind1\tF\tPop1\nind2\tU\tPop1\n", "EIGENSTRAT: .ind");

    for (std::size_t i = 0; i < 3; ++i) inds[i].deme = static_cast<DemeID>(i / 2);
    check(write_plink(base, e.g, inds) && write_eigenstrat(base, e.g, inds), "with demes");
    check(slurp(base + ".ped").find("\nPop2 ind2 ") != std::string::npos, "PLINK: deme as family");
    check(slurp(base + ".ind") == "ind0\tM\tPop1\nind1\tF\tPop1\nind2\tU\tPop2\n", "EIGENSTRAT: demes");

    std::ostringstream m;
    write_genotype_matrix(m, e.g);
    check(m.str() == "0\t1\t2\t2\t1\n0\t2\t2\t2\t1\n0\t0\t1\t2\t2\n", "genotype matrix");

    for (const char* ext : {".ped", ".map", ".geno", ".snp", ".ind"}) std::filesystem::remove(base + ext);
    check(!write_ms_file("/nonexistent/x", e.g) && !write_plink("/nonexistent/x", e.g) &&
          !write_eigenstrat("/nonexistent/x", e.g), "unwritable files are reported");
}

int main() {
    test_vcf();
    test_ms();
    test_files();
    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
