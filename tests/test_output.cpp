// =============================================================================
// test_output.cpp — Checks on the export formats.  Exits non-zero on failure.
//
//   g++ -O2 -std=c++20 -Iinclude -o test_output tests/test_output.cpp
//   ./test_output
// =============================================================================
#include "genetics/gensim.hpp"

#include <algorithm>
#include <cstdio>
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
            (void)table.new_allele({0, 0.0, 0.5, a == 1 ? "odd; =name" : ""});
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
    check(declared("##INFO=<ID=AID,") && declared("##INFO=<ID=LABEL,") && declared("##FORMAT=<ID=GT,"),
          "VCF: fields are declared");
    check(declared("##ALT=<ID=A5,") && declared("##ALT=<ID=A6,") && !declared("##ALT=<ID=A4,"),
          "VCF: symbolic alleles are declared");

    const std::vector<std::string> expected = {
        "chr1\t2\t.\tA\tT\t.\t.\tAID=1;LABEL=odd%3B%20%3Dname\tGT\t1|0\t1|1\t0|0",
        "chr1\t3\t.\tA\tT,C,G,<A5>,<A6>\t.\t.\tAID=2,3,4,5,6\tGT\t1|2\t3|4\t5|0",
        "chr1\t4\t.\tA\tT\t.\t.\tAID=7\tGT\t1|1\t1|1\t1|1",
        "chr1\t5\t.\tA\tT,C\t.\t.\tAID=8,9\tGT\t0|1\t2|0\t1|1"};
    check(body == expected, "VCF: records\n" + os.str());

    std::ostringstream un;
    VCFOptions opts;
    opts.phased = false;
    write_vcf(un, e.g, e.table, opts);
    check(un.str().find("\t1/2\t3/4\t5/0") != std::string::npos, "VCF: unphased");
    check(!write_vcf_file("/nonexistent/x.vcf", e.g, e.table), "VCF: an unwritable file is reported");
}

int main() {
    test_vcf();
    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
