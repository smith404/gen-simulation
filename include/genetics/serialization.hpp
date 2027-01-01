// =============================================================================
// serialization.hpp — Checkpoint / restore for simulations.
//
// Save and load simulation state to/from binary files so that long-running
// simulations can be:
//   - Paused and resumed
//   - Forked (save, then run two variants from the same checkpoint)
//   - Reproduced deterministically (save state + RNG)
//
// Format is a simple binary dump — not portable across architectures or
// compiler versions (due to std::mt19937_64 state).  For portable I/O,
// users should implement VCF, PLINK, or tree-sequence output.
//
// Supported:
//   - DenseHaplotypes (bulk binary)
//   - SparseVariants (length-prefixed variant list)
//   - AlleleTable (entry-by-entry)
//   - RNG state (std::mt19937_64 via operator<</>>)
//   - Individual records: sex, deme, age, position, traits
//
// To save and continue a running simulation, use save_checkpoint(path, sim)
// and resume_checkpoint(path, sim).  Loading throws std::runtime_error if the
// file is truncated or inconsistent.
// =============================================================================
#pragma once

#include "allele_table.hpp"
#include "dense_haplotypes.hpp"
#include "sparse_variants.hpp"
#include "types.hpp"

#include <concepts>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace gensim {

// ── Magic number and version for file identification ────────────────────────
inline constexpr std::uint32_t kCheckpointMagic   = 0x47454E53;  // "GENS"
inline constexpr std::uint32_t kCheckpointVersion = 3;  // 2: allele slot states, 3: individuals

// ── Low-level binary I/O helpers ────────────────────────────────────────────

namespace detail {

template <typename T>
void write_pod(std::ostream& os, const T& val) {
    os.write(reinterpret_cast<const char*>(&val), sizeof(T));
}

template <typename T>
void read_pod(std::istream& is, T& val) {
    is.read(reinterpret_cast<char*>(&val), sizeof(T));
}

inline void write_string(std::ostream& os, const std::string& s) {
    std::uint32_t len = static_cast<std::uint32_t>(s.size());
    write_pod(os, len);
    os.write(s.data(), len);
}

inline std::string read_string(std::istream& is) {
    std::uint32_t len = 0;
    read_pod(is, len);
    if (!is) throw std::runtime_error("Truncated checkpoint data");
    std::string s(len, '\0');
    is.read(s.data(), len);
    return s;
}

inline void require_good(const std::istream& is) {
    if (!is) throw std::runtime_error("Truncated checkpoint data");
}

}  // namespace detail

// ── AlleleTable serialization ───────────────────────────────────────────────

inline void save_allele_table(std::ostream& os, const AlleleTable& table) {
    std::uint64_t n = table.size();
    detail::write_pod(os, n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto& info = table[static_cast<AlleleID>(i)];
        detail::write_pod(os, info.origin_gen);
        detail::write_pod(os, info.sel_coeff);
        detail::write_pod(os, info.dominance_h);
        detail::write_string(os, info.label);
        detail::write_pod(os, table.state(static_cast<AlleleID>(i)));
    }

    std::uint64_t nfree = table.free_ids().size();
    detail::write_pod(os, nfree);
    for (AlleleID id : table.free_ids()) detail::write_pod(os, id);

    std::uint64_t nret = table.retained_fixations().size();
    detail::write_pod(os, nret);
    for (const auto& [site, id] : table.retained_fixations()) {
        detail::write_pod(os, site);
        detail::write_pod(os, id);
    }
}

/// Replaces the contents of `table`.  Version 1 data has no slot states, so
/// its alleles are all loaded as permanent.
inline void load_allele_table(std::istream& is, AlleleTable& table,
                              std::uint32_t version = kCheckpointVersion) {
    auto check = [&is] {
        if (!is) throw std::runtime_error("Truncated allele table data");
    };
    std::vector<AlleleInfo>  entries;
    std::vector<AlleleState> states;
    std::vector<AlleleID>    free_ids;
    std::set<std::pair<SiteIndex, AlleleID>> retained;

    std::uint64_t n = 0;
    detail::read_pod(is, n);
    check();
    for (std::uint64_t i = 0; i < n; ++i) {
        AlleleInfo  info;
        AlleleState state = AlleleState::Permanent;
        detail::read_pod(is, info.origin_gen);
        detail::read_pod(is, info.sel_coeff);
        detail::read_pod(is, info.dominance_h);
        check();
        info.label = detail::read_string(is);
        if (version >= 2) detail::read_pod(is, state);
        check();
        entries.push_back(std::move(info));
        states.push_back(state);
    }

    if (version >= 2) {
        std::uint64_t count = 0;
        detail::read_pod(is, count);
        check();
        for (std::uint64_t i = 0; i < count; ++i) {
            AlleleID id;
            detail::read_pod(is, id);
            check();
            free_ids.push_back(id);
        }
        detail::read_pod(is, count);
        check();
        for (std::uint64_t i = 0; i < count; ++i) {
            SiteIndex site;
            AlleleID  id;
            detail::read_pod(is, site);
            detail::read_pod(is, id);
            check();
            retained.emplace(site, id);
        }
    }
    table.restore(std::move(entries), std::move(states),
                  std::move(free_ids), std::move(retained));
}

// ── DenseHaplotypes serialization ───────────────────────────────────────────

inline void save_dense(std::ostream& os, const DenseHaplotypes& storage) {
    std::uint64_t N = storage.num_individuals();
    std::uint64_t L = storage.num_sites();
    detail::write_pod(os, N);
    detail::write_pod(os, L);

    // Write front buffer (current generation) row by row.
    const std::size_t H = storage.num_haplotypes();
    for (std::size_t h = 0; h < H; ++h) {
        os.write(reinterpret_cast<const char*>(storage.hap_ptr(h)),
                 static_cast<std::streamsize>(L * sizeof(AlleleID)));
    }
}

inline DenseHaplotypes load_dense(std::istream& is) {
    std::uint64_t N = 0, L = 0;
    detail::read_pod(is, N);
    detail::read_pod(is, L);
    detail::require_good(is);

    DenseHaplotypes storage(static_cast<std::size_t>(N),
                             static_cast<std::size_t>(L));
    const std::size_t H = 2 * static_cast<std::size_t>(N);
    for (std::size_t h = 0; h < H; ++h) {
        is.read(reinterpret_cast<char*>(storage.hap_ptr(h)),
                static_cast<std::streamsize>(L * sizeof(AlleleID)));
        detail::require_good(is);
    }
    return storage;
}

// ── SparseVariants serialization ────────────────────────────────────────────

inline void save_sparse(std::ostream& os, const SparseVariants& storage) {
    std::uint64_t N = storage.num_individuals();
    std::uint64_t L = storage.num_sites();
    detail::write_pod(os, N);
    detail::write_pod(os, L);

    const auto& vars = storage.variants();
    std::uint64_t nvar = vars.size();
    detail::write_pod(os, nvar);

    for (auto& v : vars) {
        detail::write_pod(os, v.pos);
        // Write alleles vector.
        std::uint64_t na = v.alleles.size();
        detail::write_pod(os, na);
        os.write(reinterpret_cast<const char*>(v.alleles.data()),
                 static_cast<std::streamsize>(na * sizeof(AlleleID)));
    }
}

inline SparseVariants load_sparse(std::istream& is) {
    std::uint64_t N = 0, L = 0;
    detail::read_pod(is, N);
    detail::read_pod(is, L);

    SparseVariants storage(static_cast<std::size_t>(N),
                            static_cast<std::size_t>(L));

    std::uint64_t nvar = 0;
    detail::read_pod(is, nvar);
    detail::require_good(is);

    auto& vars = storage.variants();
    for (std::uint64_t i = 0; i < nvar; ++i) {
        Variant& v = vars.emplace_back();
        detail::read_pod(is, v.pos);
        std::uint64_t na = 0;
        detail::read_pod(is, na);
        detail::require_good(is);
        if (na != 2 * N || v.pos >= L || (i > 0 && v.pos <= vars[i - 1].pos))
            throw std::runtime_error("Inconsistent sparse genotype data");
        v.alleles.resize(static_cast<std::size_t>(na));
        is.read(reinterpret_cast<char*>(v.alleles.data()),
                static_cast<std::streamsize>(na * sizeof(AlleleID)));
        detail::require_good(is);
    }
    return storage;
}

// ── RNG state serialization ─────────────────────────────────────────────────

inline void save_rng(std::ostream& os, const std::mt19937_64& rng) {
    os << rng << '\n';
}

inline void load_rng(std::istream& is, std::mt19937_64& rng) {
    is >> rng;
    detail::require_good(is);
}

// ── Individual records ──────────────────────────────────────────────────────

inline void save_individuals(std::ostream& os, const std::vector<Individual>& inds) {
    auto write_doubles = [&os](const std::vector<double>& v) {
        detail::write_pod(os, static_cast<std::uint64_t>(v.size()));
        for (double x : v) detail::write_pod(os, x);
    };
    detail::write_pod(os, static_cast<std::uint64_t>(inds.size()));
    for (const auto& ind : inds) {
        detail::write_pod(os, ind.sex);
        detail::write_pod(os, ind.age);
        detail::write_pod(os, ind.position);
        detail::write_pod(os, ind.deme);
        write_doubles(ind.traits);
        write_doubles(ind.info_fields);
    }
}

inline std::vector<Individual> load_individuals(std::istream& is) {
    auto read_count = [&is] {
        std::uint64_t n = 0;
        detail::read_pod(is, n);
        detail::require_good(is);
        return n;
    };
    auto read_doubles = [&](std::vector<double>& v) {
        for (std::uint64_t n = read_count(); n > 0; --n) {
            detail::read_pod(is, v.emplace_back());
            detail::require_good(is);
        }
    };
    std::vector<Individual> inds;
    for (std::uint64_t n = read_count(); n > 0; --n) {
        Individual& ind = inds.emplace_back();
        ind.index = inds.size() - 1;
        detail::read_pod(is, ind.sex);
        detail::read_pod(is, ind.age);
        detail::read_pod(is, ind.position);
        detail::read_pod(is, ind.deme);
        detail::require_good(is);
        read_doubles(ind.traits);
        read_doubles(ind.info_fields);
    }
    return inds;
}

// ── Full checkpoint (Dense backend) ─────────────────────────────────────────

struct CheckpointHeader {
    std::uint32_t magic   = kCheckpointMagic;
    std::uint32_t version = kCheckpointVersion;
    Generation    gen     = 0;
    std::uint8_t  backend = 0;   // 0 = Dense, 1 = Sparse
};

namespace detail {

inline void save_storage(std::ostream& os, const DenseHaplotypes& s) { save_dense(os, s); }
inline void save_storage(std::ostream& os, const SparseVariants& s)  { save_sparse(os, s); }

template <typename Storage>
void write_checkpoint(const std::string& path, Generation gen,
                      const Storage& storage, const AlleleTable& table,
                      const std::mt19937_64& rng,
                      const std::vector<Individual>& inds, std::uint64_t initial_N)
{
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open checkpoint file for writing: " + path);

    CheckpointHeader hdr;
    hdr.gen     = gen;
    hdr.backend = std::same_as<Storage, DenseHaplotypes> ? 0 : 1;
    write_pod(ofs, hdr);
    save_allele_table(ofs, table);
    save_storage(ofs, storage);
    save_rng(ofs, rng);
    save_individuals(ofs, inds);
    write_pod(ofs, initial_N);
    ofs.close();
    if (!ofs) throw std::runtime_error("Error writing checkpoint file: " + path);
}

}  // namespace detail

/// Save genotypes, alleles and RNG state to a binary file.  Individual records
/// are not included; save_checkpoint(path, sim) saves everything.
inline void save_checkpoint(const std::string& path, Generation gen,
                            const DenseHaplotypes& storage,
                            const AlleleTable& table, const std::mt19937_64& rng)
{
    detail::write_checkpoint(path, gen, storage, table, rng, {}, 0);
}

inline void save_checkpoint(const std::string& path, Generation gen,
                            const SparseVariants& storage,
                            const AlleleTable& table, const std::mt19937_64& rng)
{
    detail::write_checkpoint(path, gen, storage, table, rng, {}, 0);
}

/// Save a running simulation (either driver), between generations.
template <typename Sim>
requires requires(const Sim& s) { s.population().storage(); s.rng(); }
void save_checkpoint(const std::string& path, const Sim& sim)
{
    std::uint64_t initial_N = 0;
    if constexpr (requires { sim.initial_size(); }) initial_N = sim.initial_size();
    const auto& pop = sim.population();
    detail::write_checkpoint(path, sim.generation(), pop.storage(), pop.alleles(),
                             sim.rng(), pop.individuals(), initial_N);
}

/// Read the checkpoint header to determine backend type and generation.
inline CheckpointHeader read_checkpoint_header(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open checkpoint file: " + path);

    CheckpointHeader hdr;
    detail::read_pod(ifs, hdr);
    if (!ifs || hdr.magic != kCheckpointMagic)
        throw std::runtime_error("Invalid checkpoint file (bad magic)");
    if (hdr.version < 1 || hdr.version > kCheckpointVersion)
        throw std::runtime_error("Unsupported checkpoint version");
    return hdr;
}

namespace detail {

/// Open a checkpoint and read everything up to the genotypes.
inline CheckpointHeader open_checkpoint(std::ifstream& ifs, const std::string& path,
                                        std::uint8_t backend, AlleleTable& table)
{
    const CheckpointHeader hdr = read_checkpoint_header(path);
    if (hdr.backend != backend)
        throw std::runtime_error(backend == 0 ? "Checkpoint is not Dense backend"
                                              : "Checkpoint is not Sparse backend");
    ifs.open(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open checkpoint file: " + path);
    ifs.seekg(sizeof(CheckpointHeader));
    load_allele_table(ifs, table, hdr.version);
    return hdr;
}

}  // namespace detail

/// Load a Dense checkpoint.  Returns {generation, storage, rng_state}.
/// If loading fails, `table` is unchanged.
struct DenseCheckpoint {
    Generation      gen;
    DenseHaplotypes storage;
    std::mt19937_64 rng;
};

inline DenseCheckpoint load_checkpoint_dense(const std::string& path,
                                               AlleleTable& table)
{
    std::ifstream ifs;
    AlleleTable loaded;
    DenseCheckpoint cp;
    cp.gen     = detail::open_checkpoint(ifs, path, 0, loaded).gen;
    cp.storage = load_dense(ifs);
    load_rng(ifs, cp.rng);
    table = std::move(loaded);
    return cp;
}

/// Load a Sparse checkpoint.
struct SparseCheckpoint {
    Generation      gen;
    SparseVariants  storage;
    std::mt19937_64 rng;
};

inline SparseCheckpoint load_checkpoint_sparse(const std::string& path,
                                                  AlleleTable& table)
{
    std::ifstream ifs;
    AlleleTable loaded;
    SparseCheckpoint cp;
    cp.gen     = detail::open_checkpoint(ifs, path, 1, loaded).gen;
    cp.storage = load_sparse(ifs);
    load_rng(ifs, cp.rng);
    table = std::move(loaded);
    return cp;
}

/// Continue a saved simulation: loads genotypes, alleles, individual records,
/// RNG state and generation into `sim`, which must have been set up with the
/// same policies, schedule and hooks as the one saved (these are not stored).
/// The run then proceeds exactly as the original would have.  If loading
/// fails, `sim` is unchanged.
template <typename Sim>
requires requires(Sim& s) { s.population().storage(); s.rng(); }
void resume_checkpoint(const std::string& path, Sim& sim)
{
    auto& pop = sim.population();
    using Storage = std::remove_cvref_t<decltype(pop.storage())>;
    constexpr bool dense = std::same_as<Storage, DenseHaplotypes>;
    static_assert(dense || std::same_as<Storage, SparseVariants>);

    std::ifstream ifs;
    AlleleTable loaded;
    const auto hdr = detail::open_checkpoint(ifs, path, dense ? 0 : 1, loaded);
    Storage storage;
    if constexpr (dense) storage = load_dense(ifs);
    else                 storage = load_sparse(ifs);
    std::mt19937_64 rng;
    load_rng(ifs, rng);

    std::vector<Individual> inds;
    std::uint64_t initial_N = 0;
    if (hdr.version >= 3) {
        ifs.get();                       // newline after the RNG state
        inds = load_individuals(ifs);
        detail::read_pod(ifs, initial_N);
        detail::require_good(ifs);
    }
    if (!inds.empty() && inds.size() != storage.num_individuals())
        throw std::runtime_error("Inconsistent checkpoint: individual records");
    if (initial_N == 0) initial_N = storage.num_individuals();

    pop.alleles() = std::move(loaded);
    pop.restore(std::move(storage), std::move(inds));
    if constexpr (requires { sim.initial_size(); }) sim.restore(hdr.gen, rng, initial_N);
    else                                            sim.restore(hdr.gen, rng);
}

}  // namespace gensim
