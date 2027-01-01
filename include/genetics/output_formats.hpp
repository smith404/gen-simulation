// =============================================================================
// output_formats.hpp — Standard file format export for interoperability.
//
// Exports simulation genotype data in standard formats used by downstream
// population genetics analysis tools:
//
//   VCF (Variant Call Format)  — GATK, bcftools, PLINK, etc.
//   MS format                  — ms, msprime, analysis pipelines
//   PED / MAP                  — PLINK
//   EIGENSTRAT .geno/.snp/.ind — SmartPCA, EIGENSOFT
//
// All exporters work with DenseHaplotypes and the AlleleTable to translate
// allele IDs to biallelic genotypes (ref/alt).  Multi-allelic sites are
// handled where the format supports it.
// =============================================================================
#pragma once

#include "allele_table.hpp"
#include "dense_haplotypes.hpp"
#include "types.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace gensim {

// ─────────────────────────────────────────────────────────────────────────────
// VCF Export
// ─────────────────────────────────────────────────────────────────────────────

/// Options for VCF output.
struct VCFOptions {
    std::string contig_name = "chr1";     // CHROM column
    std::string source      = "gensim";   // ##source header
    bool        phased      = true;       // use '|' (phased) vs '/' (unphased)
    std::size_t ploidy      = 2;          // always 2 for diploid
};

namespace detail {

/// Distinct non-reference alleles at a site, in order of first appearance.
[[nodiscard]] inline std::vector<AlleleID>
alt_alleles_at(const DenseHaplotypes& storage, std::size_t site) {
    std::vector<AlleleID> alts;
    for (std::size_t h = 0; h < storage.num_haplotypes(); ++h) {
        const AlleleID a = storage.get(h, site);
        if (a != kRefAllele && std::find(alts.begin(), alts.end(), a) == alts.end())
            alts.push_back(a);
    }
    return alts;
}

/// Percent-encode characters that have a meaning in a VCF INFO field.
[[nodiscard]] inline std::string vcf_escape(const std::string& text) {
    static const char* hex = "0123456789ABCDEF";
    std::string out;
    for (const char c : text) {
        const auto u = static_cast<unsigned char>(c);
        if (u <= ' ' || u == 127 || std::string(":;=%,").find(c) != std::string::npos) {
            out += '%';
            out += hex[u >> 4];
            out += hex[u & 15];
        } else {
            out += c;
        }
    }
    return out;
}

}  // namespace detail

/// Write genotype data in VCF 4.2 format.
///
/// Only sites with at least one non-reference allele are written.
///
/// The simulator has no nucleotides, so the bases are placeholders: REF is
/// always A, and the alleles at a site are T, C and G in order of appearance.
/// Any further ones are written as <A17>, where 17 is the AlleleID.  INFO/AID
/// gives the AlleleID of every ALT allele, and INFO/LABEL their labels if any.
/// INFO/S and INFO/DOM give selection and dominance coefficients at sites where
/// any allele is not neutral.
inline void write_vcf(std::ostream& out,
                       const DenseHaplotypes& storage,
                       const AlleleTable& table,
                       const VCFOptions& opts = {},
                       const std::vector<std::string>& sample_names = {})
{
    static const char* const kBases[] = {"T", "C", "G"};
    const std::size_t N = storage.num_individuals();
    const std::size_t L = storage.num_sites();
    const char sep = opts.phased ? '|' : '/';

    std::vector<std::vector<AlleleID>> alts(L);
    for (std::size_t site = 0; site < L; ++site)
        alts[site] = detail::alt_alleles_at(storage, site);

    // ── Header ──────────────────────────────────────────────────────────────
    out << "##fileformat=VCFv4.2\n";
    out << "##source=" << opts.source << "\n";
    out << "##contig=<ID=" << opts.contig_name << ",length=" << L << ">\n";
    out << "##INFO=<ID=AID,Number=A,Type=Integer,Description=\"Simulated allele ID; "
           "the bases are placeholders\">\n";
    out << "##INFO=<ID=LABEL,Number=A,Type=String,Description=\"Allele label\">\n";
    out << "##INFO=<ID=S,Number=A,Type=Float,Description=\"Selection coefficient\">\n";
    out << "##INFO=<ID=DOM,Number=A,Type=Float,Description=\"Dominance coefficient\">\n";
    std::vector<AlleleID> symbolic;
    for (const auto& site : alts)
        if (site.size() > 3) symbolic.insert(symbolic.end(), site.begin() + 3, site.end());
    std::sort(symbolic.begin(), symbolic.end());
    symbolic.erase(std::unique(symbolic.begin(), symbolic.end()), symbolic.end());
    for (const AlleleID a : symbolic)
        out << "##ALT=<ID=A" << a << ",Description=\"Simulated allele " << a << "\">\n";
    out << "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n";
    out << "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT";

    for (std::size_t i = 0; i < N; ++i) {
        if (i < sample_names.size())
            out << '\t' << sample_names[i];
        else
            out << "\tind" << i;
    }
    out << '\n';

    // ── Data lines ──────────────────────────────────────────────────────────
    for (std::size_t site = 0; site < L; ++site) {
        const auto& alt = alts[site];
        if (alt.empty()) continue;

        // CHROM POS ID REF
        out << opts.contig_name << '\t' << (site + 1) << "\t.\tA\t";

        // ALT
        for (std::size_t a = 0; a < alt.size(); ++a) {
            if (a > 0) out << ',';
            if (a < 3) out << kBases[a];
            else       out << "<A" << alt[a] << '>';
        }

        // QUAL FILTER INFO FORMAT
        out << "\t.\t.\tAID=";
        for (std::size_t a = 0; a < alt.size(); ++a) out << (a ? "," : "") << alt[a];
        if (std::any_of(alt.begin(), alt.end(),
                        [&](AlleleID a) { return !table[a].label.empty(); })) {
            out << ";LABEL=";
            for (std::size_t a = 0; a < alt.size(); ++a) {
                const auto& label = table[alt[a]].label;
                out << (a ? "," : "") << (label.empty() ? "." : detail::vcf_escape(label));
            }
        }
        if (std::any_of(alt.begin(), alt.end(),
                        [&](AlleleID a) { return table[a].sel_coeff != 0.0; })) {
            std::ostringstream numbers;            // not in the format set on `out`
            numbers << ";S=";
            for (std::size_t a = 0; a < alt.size(); ++a)
                numbers << (a ? "," : "") << table[alt[a]].sel_coeff;
            numbers << ";DOM=";
            for (std::size_t a = 0; a < alt.size(); ++a)
                numbers << (a ? "," : "") << table[alt[a]].dominance_h;
            out << numbers.str();
        }
        out << "\tGT";

        auto index = [&](AlleleID a) {
            return a == kRefAllele ? 0
                 : std::find(alt.begin(), alt.end(), a) - alt.begin() + 1;
        };
        for (std::size_t i = 0; i < N; ++i)
            out << '\t' << index(storage.get(2 * i, site))
                << sep  << index(storage.get(2 * i + 1, site));
        out << '\n';
    }
}

/// Write VCF to a file.
inline bool write_vcf_file(const std::string& filename,
                            const DenseHaplotypes& storage,
                            const AlleleTable& table,
                            const VCFOptions& opts = {},
                            const std::vector<std::string>& sample_names = {})
{
    std::ofstream ofs(filename);
    if (!ofs) return false;
    write_vcf(ofs, storage, table, opts, sample_names);
    return static_cast<bool>(ofs.flush());
}

// ─────────────────────────────────────────────────────────────────────────────
// MS Format Export
// ─────────────────────────────────────────────────────────────────────────────
// The MS format (from Hudson's ms program) is widely used in population
// genetics for exchanging haplotype data.
//
// Format:
//   <command line> <number of haplotypes> 1
//   0 0 0                                      (ms prints its random seeds here)
//
//   //
//   segsites: <S>
//   positions: <p1> <p2> ... <pS>
//   <haplotype 1: 0s and 1s>
//   <haplotype 2: 0s and 1s>
//   ...
//
// Only sites where haplotypes differ in this respect are written:
// 0 = reference, 1 = any other allele.  Positions are site / L.
inline void write_ms(std::ostream& out,
                      const DenseHaplotypes& storage,
                      const std::string& command_line = "gensim")
{
    const std::size_t H = storage.num_haplotypes();
    const std::size_t L = storage.num_sites();

    // Find segregating sites.
    std::vector<std::size_t> seg_sites;
    for (std::size_t s = 0; s < L; ++s) {
        std::size_t derived = 0;
        for (std::size_t h = 0; h < H; ++h) derived += storage.get(h, s) != kRefAllele;
        if (derived > 0 && derived < H) seg_sites.push_back(s);
    }

    // Header.
    out << command_line << ' ' << H << " 1\n0 0 0\n\n";
    out << "//\n";
    out << "segsites: " << seg_sites.size() << "\n";

    if (!seg_sites.empty()) {
        // Enough digits to keep neighbouring sites apart.
        int digits = 6;
        for (std::size_t x = 100000; x < L; x *= 10) ++digits;
        std::ostringstream positions;              // leaves the format of `out` alone
        positions << std::fixed << std::setprecision(digits);
        for (auto s : seg_sites)
            positions << ' ' << (static_cast<double>(s) / static_cast<double>(L));
        out << "positions:" << positions.str();
        out << '\n';

        // Haplotype lines.
        for (std::size_t h = 0; h < H; ++h) {
            for (auto s : seg_sites) {
                AlleleID a = storage.get(h, s);
                out << (a != kRefAllele ? '1' : '0');
            }
            out << '\n';
        }
    }
}

/// Write MS format to a file.
inline bool write_ms_file(const std::string& filename,
                           const DenseHaplotypes& storage,
                           const std::string& command_line = "gensim")
{
    std::ofstream ofs(filename);
    if (!ofs) return false;
    write_ms(ofs, storage, command_line);
    return static_cast<bool>(ofs.flush());
}

// ─────────────────────────────────────────────────────────────────────────────
// PLINK PED/MAP Export
// ─────────────────────────────────────────────────────────────────────────────
// PED file: one line per individual
//   FID IID PAT MAT SEX PHENO G1_A1 G1_A2 G2_A1 G2_A2 ...
// MAP file: one line per marker
//   CHR SNP_ID GENDIST BP_POS

/// Write PLINK PED file.  Individuals that belong to a deme get the family ID
/// Pop1, Pop2, … for it, and the others `family_id`.
inline void write_ped(std::ostream& out,
                       const DenseHaplotypes& storage,
                       const std::vector<Individual>& inds = {},
                       const std::string& family_id = "FAM1")
{
    const std::size_t N = storage.num_individuals();
    const std::size_t L = storage.num_sites();

    for (std::size_t i = 0; i < N; ++i) {
        // FID IID PAT MAT SEX PHENO
        if (i < inds.size() && inds[i].deme != kNoDeme)
            out << "Pop" << inds[i].deme + 1;
        else
            out << family_id;
        out << ' ' << "ind" << i << ' '
            << "0 0 ";   // PAT MAT unknown

        // Sex: 1=male, 2=female, 0=unknown
        int sex_code = 0;
        if (i < inds.size()) {
            if (inds[i].sex == Sex::Male) sex_code = 1;
            else if (inds[i].sex == Sex::Female) sex_code = 2;
        }
        out << sex_code << " -9";  // phenotype unknown

        // Genotypes: space-separated pairs.
        for (std::size_t s = 0; s < L; ++s) {
            AlleleID a0 = storage.get(2 * i, s);
            AlleleID a1 = storage.get(2 * i + 1, s);
            // Encode as 1 (ref) or 2 (alt) for PLINK.
            char c0 = (a0 == kRefAllele) ? '1' : '2';
            char c1 = (a1 == kRefAllele) ? '1' : '2';
            out << ' ' << c0 << ' ' << c1;
        }
        out << '\n';
    }
}

/// Write PLINK MAP file.
inline void write_map(std::ostream& out,
                       std::size_t num_sites,
                       const std::string& chrom = "1")
{
    for (std::size_t s = 0; s < num_sites; ++s) {
        out << chrom << '\t'
            << "snp" << s << '\t'
            << "0\t"              // genetic distance
            << (s + 1) << '\n';   // base-pair position
    }
}

/// Write paired PED and MAP files.
inline bool write_plink(const std::string& basename,
                         const DenseHaplotypes& storage,
                         const std::vector<Individual>& inds = {})
{
    std::ofstream ped(basename + ".ped");
    std::ofstream map(basename + ".map");
    if (!ped || !map) return false;
    write_ped(ped, storage, inds);
    write_map(map, storage.num_sites());
    return ped.flush() && map.flush();
}

// ─────────────────────────────────────────────────────────────────────────────
// EIGENSTRAT .geno/.snp/.ind Export
// ─────────────────────────────────────────────────────────────────────────────
// Used by SmartPCA and EIGENSOFT for PCA of population structure.
//
// .geno: N characters per line (one per individual), S lines (one per SNP)
//   number of copies of the reference allele, the first one in the .snp file:
//   2 = homozygous ref, 1 = heterozygous, 0 = homozygous alt, 9 = missing
// .snp: SNP info (one per line)
// .ind: individual info (one per line), with the deme as population label
// The bases are placeholders: A = reference, T = any other allele.

inline bool write_eigenstrat(const std::string& basename,
                              const DenseHaplotypes& storage,
                              const std::vector<Individual>& inds = {})
{
    const std::size_t N = storage.num_individuals();
    const std::size_t L = storage.num_sites();

    // .geno file
    {
        std::ofstream geno(basename + ".geno");
        if (!geno) return false;
        for (std::size_t s = 0; s < L; ++s) {
            for (std::size_t i = 0; i < N; ++i) {
                AlleleID a0 = storage.get(2 * i, s);
                AlleleID a1 = storage.get(2 * i + 1, s);
                geno << (a0 == kRefAllele) + (a1 == kRefAllele);
            }
            geno << '\n';
        }
        if (!geno.flush()) return false;
    }

    // .snp file
    {
        std::ofstream snp(basename + ".snp");
        if (!snp) return false;
        for (std::size_t s = 0; s < L; ++s) {
            snp << "snp" << s << "\t1\t0.0\t" << (s + 1) << "\tA\tT\n";
        }
        if (!snp.flush()) return false;
    }

    // .ind file
    {
        std::ofstream ind(basename + ".ind");
        if (!ind) return false;
        for (std::size_t i = 0; i < N; ++i) {
            std::string sex_str = "U";
            if (i < inds.size()) {
                if (inds[i].sex == Sex::Male) sex_str = "M";
                else if (inds[i].sex == Sex::Female) sex_str = "F";
            }
            const bool deme = i < inds.size() && inds[i].deme != kNoDeme;
            ind << "ind" << i << "\t" << sex_str << "\tPop" << (deme ? inds[i].deme + 1 : 1) << "\n";
        }
        if (!ind.flush()) return false;
    }
    return true;
}

// ─────────────────────────────────────────────────────────────────────────────
// Genotype matrix export (plain text, for quick analysis).
// ─────────────────────────────────────────────────────────────────────────────
// Rows = individuals, columns = sites.
// Values = number of non-reference alleles (0, 1, or 2).
inline void write_genotype_matrix(std::ostream& out,
                                   const DenseHaplotypes& storage)
{
    const std::size_t N = storage.num_individuals();
    const std::size_t L = storage.num_sites();

    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t s = 0; s < L; ++s) {
            if (s > 0) out << '\t';
            AlleleID a0 = storage.get(2 * i, s);
            AlleleID a1 = storage.get(2 * i + 1, s);
            int count = (a0 != kRefAllele ? 1 : 0) +
                        (a1 != kRefAllele ? 1 : 0);
            out << count;
        }
        out << '\n';
    }
}

}  // namespace gensim
