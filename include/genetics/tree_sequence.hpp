// =============================================================================
// tree_sequence.hpp — The full genealogy of a simulation, for tskit.
//
//   TreeSequence          — nodes, edges and mutations, with simplification
//   TreeSequenceRecorder  — fills one during a simulation
//   write_trees           — saves it as a .trees file
//
// Usage:
//
//   sim.enable_tree_sequence();
//   sim.run(10000);
//   write_trees("out.trees", sim.tree_sequence());
//
// and in Python:
//
//   import tskit
//   ts = tskit.load("out.trees")
//
// A node is one haplotype of one individual.  An edge says that a node (child)
// inherited the sites [left, right) from another one (parent).  Only what
// matters for the individuals alive now is kept: simplify() drops all other
// nodes, with the algorithm of Kelleher et al. (2018), PLoS Comput Biol 14:
// e1006581.  The founders are kept where lineages have not coalesced and also
// above common ancestors, so that older ancestry can be added with msprime
// ("recapitation").
// =============================================================================
#pragma once

#include "concepts.hpp"
#include "dense_haplotypes.hpp"
#include "recombination_model.hpp"
#include "sparse_variants.hpp"
#include "types.hpp"

#include <algorithm>
#include <bit>
#include <concepts>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <map>
#include <numeric>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace gensim {

// ── TreeSequence ────────────────────────────────────────────────────────────
struct TreeSequence {
    using NodeID = std::uint32_t;

    struct Node {
        Generation birth = 0;
        DemeID     deme  = kNoDeme;
        bool       founder = false;      // alive when recording started
    };
    struct Edge {
        SiteIndex left, right;           // [left, right)
        NodeID    parent, child;
    };
    struct Mutation {
        SiteIndex  site;
        NodeID     node;                 // the first haplotype that has it
        AlleleID   allele;               // the new state
        Generation birth;
        double     sel_coeff, dominance_h;
    };

    std::size_t           num_sites = 0;
    std::vector<Node>     nodes;         // oldest first; the last ones are the samples
    std::vector<Edge>     edges;
    std::vector<Mutation> mutations;     // oldest first
    std::vector<Sex>      sexes;         // of the individuals alive now

    /// Haplotypes alive now: haplotype h of the population is node
    /// first_sample() + h.
    [[nodiscard]] std::size_t num_samples() const noexcept { return 2 * sexes.size(); }
    [[nodiscard]] std::size_t first_sample() const noexcept { return nodes.size() - num_samples(); }

    /// Keep only these individuals, e.g. a sample, and their ancestry.
    void select(const std::vector<std::size_t>& individuals) {
        constexpr NodeID kGone = std::numeric_limits<NodeID>::max();
        const std::size_t first = first_sample();
        std::vector<NodeID> id(nodes.size(), kGone);
        std::iota(id.begin(), id.begin() + static_cast<std::ptrdiff_t>(first), NodeID{0});
        std::vector<Node> kept(nodes.begin(), nodes.begin() + static_cast<std::ptrdiff_t>(first));
        std::vector<Sex> sex;
        for (const std::size_t i : individuals) {
            sex.push_back(sexes.at(i));
            for (std::size_t x = first + 2 * i; x < first + 2 * i + 2; ++x) {
                if (id[x] != kGone) throw std::invalid_argument("An individual was selected twice");
                id[x] = static_cast<NodeID>(kept.size());
                kept.push_back(nodes[x]);
            }
        }
        std::erase_if(edges, [&](const Edge& e) { return id[e.child] == kGone; });
        std::erase_if(mutations, [&](const Mutation& m) { return id[m.node] == kGone; });
        for (Edge& e : edges) e.child = id[e.child];
        for (Mutation& m : mutations) m.node = id[m.node];
        nodes = std::move(kept);
        sexes = std::move(sex);
        simplify();
    }

    /// Remove everything that is not part of the ancestry of the samples.
    void simplify() {
        const std::size_t n = nodes.size();

        // Edges by parent.
        std::vector<std::size_t> start(n + 1, 0);
        for (const Edge& e : edges) ++start[e.parent + 1];
        std::partial_sum(start.begin(), start.end(), start.begin());
        std::vector<Edge> by_parent(edges.size());
        {
            auto next = start;
            for (const Edge& e : edges) by_parent[next[e.parent]++] = e;
        }

        // ancestry[u]: for stretches of the genome that samples inherited from
        // u, the node that represents it in the output.  New numbers are given
        // from the youngest node to the oldest, and reversed at the end.
        struct Segment { SiteIndex left, right; NodeID node; };
        std::vector<std::vector<Segment>> ancestry(n);
        std::vector<Node> kept;
        std::vector<Edge> out;
        std::vector<Segment> queue, active;
        std::vector<Edge> found;

        for (std::size_t u = n; u-- > 0;) {
            auto& mine = ancestry[u];
            if (u >= first_sample()) {
                mine.push_back({0, num_sites, static_cast<NodeID>(kept.size())});
                kept.push_back(nodes[u]);
                continue;
            }
            queue.clear();
            for (std::size_t k = start[u]; k < start[u + 1]; ++k) {
                const Edge& e = by_parent[k];
                for (const Segment& x : ancestry[e.child])
                    if (x.left < e.right && e.left < x.right)
                        queue.push_back({std::max(x.left, e.left), std::min(x.right, e.right), x.node});
            }
            if (queue.empty()) continue;
            std::sort(queue.begin(), queue.end(),
                      [](const Segment& a, const Segment& b) { return a.left < b.left; });

            // Sweep along the genome over the lineages that meet in u.
            constexpr NodeID kNone = std::numeric_limits<NodeID>::max();
            NodeID self = kNone;
            found.clear();
            active.clear();
            auto next = queue.begin();
            SiteIndex left = 0;
            while (next != queue.end() || !active.empty()) {
                if (active.empty()) left = next->left;
                for (; next != queue.end() && next->left == left; ++next) active.push_back(*next);
                SiteIndex right = next == queue.end() ? num_sites : next->left;
                for (const Segment& x : active) right = std::min(right, x.right);

                NodeID node = active.front().node;
                if (active.size() > 1 || nodes[u].founder) {
                    if (self == kNone) {
                        self = static_cast<NodeID>(kept.size());
                        kept.push_back(nodes[u]);
                    }
                    for (const Segment& x : active) found.push_back({left, right, self, x.node});
                    node = self;
                }
                if (!mine.empty() && mine.back().right == left && mine.back().node == node)
                    mine.back().right = right;
                else
                    mine.push_back({left, right, node});
                std::erase_if(active, [right](const Segment& x) { return x.right == right; });
                left = right;
            }

            // Join neighbouring pieces.
            std::sort(found.begin(), found.end(), [](const Edge& a, const Edge& b) {
                return a.child != b.child ? a.child < b.child : a.left < b.left;
            });
            const std::size_t first = out.size();
            for (const Edge& e : found) {
                if (out.size() > first && out.back().child == e.child && out.back().right == e.left)
                    out.back().right = e.right;
                else
                    out.push_back(e);
            }
        }

        const auto renumber = [last = kept.size() - 1](NodeID x) { return static_cast<NodeID>(last - x); };
        std::vector<Mutation> changed;
        for (Mutation m : mutations) {
            const auto& a = ancestry[m.node];
            auto it = std::upper_bound(a.begin(), a.end(), m.site,
                                       [](SiteIndex s, const Segment& x) { return s < x.left; });
            if (it == a.begin() || (--it)->right <= m.site) continue;
            m.node = renumber(it->node);
            changed.push_back(m);
        }
        for (Edge& e : out) {
            e.parent = renumber(e.parent);
            e.child  = renumber(e.child);
        }
        std::reverse(kept.begin(), kept.end());
        nodes     = std::move(kept);
        edges     = std::move(out);
        mutations = std::move(changed);
    }
};

// ── TreeSequenceRecorder ────────────────────────────────────────────────────
/// Used by AdvancedSimulation.  For a hand-written generation loop, call per
/// generation g:
///   begin(pop, g)           before producing offspring,
///   add(pop, h, segments)   for offspring haplotypes h = 0, 1, 2, … in order,
///                           with the segments from Population::recombine(),
///   add_mutations(pop)      after Population::mutate(),
///   end(pop)                after Population::advance().
template <typename Storage>
class TreeSequenceRecorder {
public:
    /// Simplifies whenever the number of edges has tripled, but not before it
    /// exceeds `min_edges`.  This affects memory and time, not the result.
    explicit TreeSequenceRecorder(std::size_t min_edges = 100000)
        : min_edges_{min_edges}, limit_{min_edges} {}

    /// Changes made to the genotypes since the last generation, e.g. by a hook,
    /// are recorded as mutations.
    template <typename Pop>
    void begin(Pop& pop, Generation g) {
        sync(pop, g);
        // Drop what an unfinished generation has left behind.
        ts_.nodes.resize(num_nodes_);
        ts_.edges.resize(num_edges_);
        const std::size_t H = 2 * pop.offspring_size();
        if (ts_.nodes.size() + H > std::size_t{std::numeric_limits<std::int32_t>::max()})
            throw std::length_error("Too many nodes in the tree sequence");
        for (std::size_t h = 0; h < H; ++h)
            ts_.nodes.push_back({g + 1, pop.offspring_individuals()[h / 2].deme, false});
        if constexpr (kWatches) pop.storage().watch_offspring();
    }

    template <typename Pop>
    void add(Pop& pop, std::size_t offspring_hap, const std::vector<InheritedSegment>& segments) {
        // From here on, only mutation writes to it.  What a policy with convert()
        // has written to the gamete counts as mutation too.
        if constexpr (kWatches && !requires(std::mt19937_64& rng) {
                          pop.recomb_policy().convert(pop.storage(), std::size_t{}, std::size_t{}, rng); })
            pop.storage().forget_written(offspring_hap);
        for (const InheritedSegment& x : segments)
            ts_.edges.push_back({x.begin, x.end,
                                 static_cast<NodeID>(first_parent_ + x.parent_hap),
                                 static_cast<NodeID>(num_nodes_ + offspring_hap)});
    }

    /// A mutation is where an offspring differs from what it has inherited.
    template <typename Pop>
    void add_mutations(const Pop& pop) {
        const Storage& s = pop.storage();
        for (std::size_t k = num_edges_; k < ts_.edges.size(); ++k) {
            const auto& e = ts_.edges[k];
            const std::size_t parent = e.parent - first_parent_, child = e.child - num_nodes_;
            if constexpr (kWatches)
                if (!s.is_written(child)) continue;
            auto compare = [&](SiteIndex site, AlleleID was, AlleleID is) {
                if (was != is) add_mutation(pop, site, e.child, is);
            };
            if constexpr (PointerAccessStorage<Storage>) {
                compare_rows(s.hap_ptr(parent), s.offspring_hap_ptr(child), e.left, e.right, compare);
            } else if constexpr (std::same_as<Storage, SparseVariants>) {
                compare_variants(s.variants(), s.back_variants(), e.left, e.right,
                                 [&](SiteIndex site, const Variant* was, const Variant* is) {
                    compare(site, was ? was->alleles[parent] : kRefAllele,
                                  is  ? is->alleles[child]   : kRefAllele);
                });
            } else {
                for (SiteIndex site = e.left; site < e.right; ++site)
                    compare(site, s.get(parent, site), s.offspring_get(child, site));
            }
        }
    }

    template <typename Pop>
    void end(Pop& pop) {
        first_parent_  = num_nodes_;
        set_samples(pop);
        commit(pop);
        if (ts_.edges.size() > limit_) simplify();
    }

    /// The genealogy of the individuals alive now, simplified.
    template <typename Pop>
    [[nodiscard]] const TreeSequence& tree_sequence(Pop& pop, Generation now) {
        sync(pop, now);
        ts_.nodes.resize(num_nodes_);
        ts_.edges.resize(num_edges_);
        set_samples(pop);
        simplify();
        return ts_;
    }

    /// Forget everything; recording restarts with the next generation.
    void clear() { *this = TreeSequenceRecorder(min_edges_); }

private:
    using NodeID = TreeSequence::NodeID;

    // DenseHaplotypes reports what has changed, so that unchanged genotypes need
    // not be compared.  For other storage, a copy is kept:
    static constexpr bool kWatches = std::same_as<Storage, DenseHaplotypes>;

    // Sparse: the variants.  Otherwise: all rows.
    using Genotypes = std::conditional_t<std::same_as<Storage, SparseVariants>,
                                         std::vector<Variant>, std::vector<AlleleID>>;

    template <typename Pop>
    void sync(Pop& pop, Generation now) {
        const Storage& s = pop.storage();
        const bool start = !started_;
        const std::size_t H = s.num_haplotypes(), L = s.num_sites();
        if (!started_) {
            // Founders; their alleles are mutations of the reference.
            ts_ = {};
            ts_.num_sites = L;
            for (std::size_t h = 0; h < H; ++h)
                ts_.nodes.push_back({now, pop.individuals()[h / 2].deme, true});
            first_parent_ = num_edges_ = num_mutations_ = 0;
            num_nodes_ = H;
            if constexpr (!kWatches && !std::same_as<Storage, SparseVariants>)
                known_.assign(H * L, kRefAllele);
            started_ = true;
        }
        bool same = first_parent_ + H == num_nodes_ && L == ts_.num_sites;
        if constexpr (kWatches) same = same && (start || s.watching());
        if (!same)
            throw std::logic_error("The population was replaced while recording a tree sequence");

        ts_.mutations.resize(num_mutations_);
        auto compare = [&](std::size_t h, SiteIndex site, AlleleID was, AlleleID is) {
            if (was != is) add_mutation(pop, site, static_cast<NodeID>(first_parent_ + h), is);
        };
        if constexpr (std::same_as<Storage, SparseVariants>) {
            compare_variants(known_, s.variants(), 0, L,
                             [&](SiteIndex site, const Variant* was, const Variant* is) {
                for (std::size_t h = 0; h < H; ++h)
                    compare(h, site, was ? was->alleles[h] : kRefAllele, is ? is->alleles[h] : kRefAllele);
            });
        } else if constexpr (kWatches) {
            if (start)
                for (std::size_t h = 0; h < H; ++h)
                    for (SiteIndex site = 0; site < L; ++site) compare(h, site, kRefAllele, s.get(h, site));
            else
                for (const auto& [h, row] : s.originals())
                    compare_rows(row.data(), s.hap_ptr(h), 0, L,
                                 [&, h = h](SiteIndex site, AlleleID was, AlleleID is) { compare(h, site, was, is); });
        } else {
            for (std::size_t h = 0; h < H; ++h)
                for (SiteIndex site = 0; site < L; ++site) compare(h, site, known_[h * L + site], s.get(h, site));
        }
        if (start || ts_.mutations.size() != num_mutations_) commit(pop);
    }

    template <typename Pop>
    void add_mutation(const Pop& pop, SiteIndex site, NodeID node, AlleleID allele) {
        const AlleleTable& table = pop.alleles();
        const bool known = allele != kRefAllele && allele < table.size();
        ts_.mutations.push_back({site, node, allele, ts_.nodes[node].birth,
                                 known ? table[allele].sel_coeff : 0.0,
                                 known ? table[allele].dominance_h : 0.5});
    }

    template <typename Pop>
    void set_samples(const Pop& pop) {
        ts_.sexes.clear();
        for (const Individual& ind : pop.individuals()) ts_.sexes.push_back(ind.sex);
    }

    template <typename Pop>
    void commit(Pop& pop) {
        num_nodes_     = ts_.nodes.size();
        num_edges_     = ts_.edges.size();
        num_mutations_ = ts_.mutations.size();
        [[maybe_unused]] const Storage& s = pop.storage();
        [[maybe_unused]] const std::size_t H = s.num_haplotypes(), L = s.num_sites();
        if constexpr (kWatches) {
            pop.storage().watch();
        } else if constexpr (std::same_as<Storage, SparseVariants>) {
            known_ = s.variants();
        } else {
            known_.resize(H * L);
            for (std::size_t h = 0; h < H; ++h)
                for (SiteIndex site = 0; site < L; ++site) known_[h * L + site] = s.get(h, site);
        }
    }

    void simplify() {
        ts_.simplify();
        first_parent_  = ts_.first_sample();
        num_nodes_     = ts_.nodes.size();
        num_edges_     = ts_.edges.size();
        num_mutations_ = ts_.mutations.size();
        limit_ = std::max(min_edges_, 3 * num_edges_);
    }

    /// f(site, a, b) at least where the rows differ.
    template <typename F>
    static void compare_rows(const AlleleID* a, const AlleleID* b, SiteIndex begin, SiteIndex end, F f) {
        constexpr SiteIndex kBlock = 64;       // most blocks are equal: skip them quickly
        for (; begin < end; begin += std::min(kBlock, end - begin)) {
            const SiteIndex n = std::min(kBlock, end - begin);
            if (std::memcmp(a + begin, b + begin, n * sizeof(AlleleID)) == 0) continue;
            for (SiteIndex s = begin; s < begin + n; ++s) f(s, a[s], b[s]);
        }
    }

    /// f(site, variant in a or nullptr, variant in b or nullptr)
    template <typename F>
    static void compare_variants(const std::vector<Variant>& a, const std::vector<Variant>& b,
                                 SiteIndex begin, SiteIndex end, F f) {
        auto from = [begin](const std::vector<Variant>& v) {
            return std::lower_bound(v.begin(), v.end(), begin,
                                    [](const Variant& x, SiteIndex s) { return x.pos < s; });
        };
        auto i = from(a), j = from(b);
        for (;;) {
            const SiteIndex s = std::min(i == a.end() ? end : i->pos, j == b.end() ? end : j->pos);
            if (s >= end) break;
            const Variant* x = i != a.end() && i->pos == s ? &*i++ : nullptr;
            const Variant* y = j != b.end() && j->pos == s ? &*j++ : nullptr;
            f(s, x, y);
        }
    }

    TreeSequence ts_;
    bool         started_ = false;
    Genotypes    known_;                 // of the individuals alive, as recorded
    std::size_t  first_parent_ = 0;      // node of haplotype 0
    std::size_t  num_nodes_ = 0, num_edges_ = 0, num_mutations_ = 0;   // without an unfinished generation
    std::size_t  min_edges_, limit_;     // simplify when there are more than limit_
};

// ── Output ──────────────────────────────────────────────────────────────────
namespace detail {

/// Writes the "kastore" container: named arrays, the basis of .trees files.
/// https://kastore.readthedocs.io/en/latest/specification.html
class Kastore {
public:
    void put(const std::string& key, const std::string& text) { put(key, std::vector<std::uint8_t>(text.begin(), text.end())); }
    /// Texts about the whole file are signed, for historical reasons.
    void put_signed(const std::string& key, const std::string& text) { put(key, std::vector<std::int8_t>(text.begin(), text.end())); }

    template <typename T>
    void put(const std::string& key, const std::vector<T>& values) {
        Item& item = items_[key];
        item.type = std::same_as<T, std::int8_t> ? 0 : std::same_as<T, std::uint8_t> ? 1 : std::same_as<T, std::int32_t> ? 4
                  : std::same_as<T, std::uint32_t> ? 5 : std::same_as<T, std::uint64_t> ? 7 : 9;
        static_assert(std::same_as<T, std::int8_t> || std::same_as<T, std::uint8_t> || std::same_as<T, std::int32_t> ||
                      std::same_as<T, std::uint32_t> || std::same_as<T, std::uint64_t> ||
                      std::same_as<T, double>);
        item.length = values.size();
        item.bytes.resize(values.size() * sizeof(T));
        if (!values.empty()) std::memcpy(item.bytes.data(), values.data(), item.bytes.size());
    }

    /// One string per row, stored end to end with offsets.
    void put_rows(const std::string& key, const std::vector<std::string>& rows) {
        std::string all;
        std::vector<std::uint64_t> offset{0};
        for (const auto& r : rows) {
            all += r;
            offset.push_back(all.size());
        }
        put(key, all);
        put(key + "_offset", offset);
    }

    /// A hash of the contents, in the form of a UUID.
    [[nodiscard]] std::string uuid() const {
        std::string out;
        for (std::uint64_t seed : {0xcbf29ce484222325ULL, 0x9ae16a3b2f90404fULL}) {
            for (const auto& [key, item] : items_)
                for (const char c : item.bytes)
                    seed = (seed ^ static_cast<unsigned char>(c)) * 0x100000001b3ULL;
            for (int k = 60; k >= 0; k -= 4) out += "0123456789abcdef"[seed >> k & 15];
        }
        out[12] = '4';                       // version and variant
        out[16] = '8';
        for (const std::size_t k : {20, 16, 12, 8}) out.insert(k, "-");
        return out;
    }

    void write(std::ostream& os) const {
        static_assert(std::endian::native == std::endian::little,
                      ".trees files can only be written on little-endian machines");
        auto aligned = [](std::uint64_t x) { return (x + 7) / 8 * 8; };
        std::uint64_t keys = 64 + 64 * items_.size(), data = keys;
        for (const auto& [key, item] : items_) data += key.size();
        std::uint64_t size = data;
        for (const auto& [key, item] : items_) size = aligned(size) + item.bytes.size();

        std::string head("\211KAS\r\n\032\n", 8);
        auto add = [&head](auto x) { head.append(reinterpret_cast<const char*>(&x), sizeof x); };
        add(std::uint16_t{1});                                  // version 1.0
        add(std::uint16_t{0});
        add(static_cast<std::uint32_t>(items_.size()));
        add(size);
        head.resize(64, '\0');
        for (const auto& [key, item] : items_) {
            data = aligned(data);
            const std::size_t begin = head.size();
            add(std::uint64_t{item.type});
            add(keys);
            add(std::uint64_t{key.size()});
            add(data);
            add(std::uint64_t{item.length});
            head.resize(begin + 64, '\0');
            keys += key.size();
            data += item.bytes.size();
        }
        for (const auto& [key, item] : items_) head += key;
        os.write(head.data(), static_cast<std::streamsize>(head.size()));
        std::uint64_t at = head.size();
        for (const auto& [key, item] : items_) {
            os.write("\0\0\0\0\0\0\0", static_cast<std::streamsize>(aligned(at) - at));
            os.write(item.bytes.data(), static_cast<std::streamsize>(item.bytes.size()));
            at = aligned(at) + item.bytes.size();
        }
    }

private:
    struct Item { std::uint8_t type = 0; std::uint64_t length = 0; std::vector<char> bytes; };
    std::map<std::string, Item> items_;      // the format wants them sorted
};

}  // namespace detail

/// Write a simplified tree sequence in the format of tskit (.trees).
///
/// - The samples come first: node h is haplotype h of the population, so
///   individual i has nodes 2i and 2i+1.
/// - Time is in generations before the present.
/// - Positions are site indices.
/// - Alleles are AlleleIDs as text, with "0" for the reference.  The metadata of
///   a mutation has its selection (s) and dominance (h) coefficients, and that of
///   an individual its sex.
/// - Demes are populations.
/// - Parts of the genome that an individual has no copy of, such as the Y of a
///   female, are missing data.
inline void write_trees(std::ostream& os, const TreeSequence& ts) {
    using NodeID = TreeSequence::NodeID;
    const std::size_t n = ts.nodes.size(), S = ts.num_samples(), first = ts.first_sample();
    if (S == 0 || ts.num_sites == 0) throw std::invalid_argument("The tree sequence is empty");

    // Samples first, then from the youngest to the oldest.
    auto id = [&](NodeID x) { return static_cast<std::int32_t>(x >= first ? x - first : n - 1 - x); };
    const Generation now = ts.nodes.back().birth;
    auto age = [now](Generation birth) { return static_cast<double>(now - birth); };

    std::vector<double>        time(n);
    std::vector<std::uint32_t> flags(n, 0);
    std::vector<std::int32_t>  population(n), individual(n, -1);
    std::size_t populations = 1;
    for (std::size_t x = 0; x < n; ++x) {
        const auto& node = ts.nodes[x];
        const auto  k    = static_cast<std::size_t>(id(static_cast<NodeID>(x)));
        const DemeID d   = node.deme == kNoDeme ? 0 : node.deme;
        time[k]       = age(node.birth);
        population[k] = static_cast<std::int32_t>(d);
        populations   = std::max<std::size_t>(populations, std::size_t{d} + 1);
        if (k < S) {
            flags[k]      = 1;
            individual[k] = static_cast<std::int32_t>(k / 2);
        }
    }

    // Edges: youngest parents first, then by parent, child and position.
    struct Edge { double left, right; std::int32_t parent, child; };
    std::vector<Edge> edges;
    edges.reserve(ts.edges.size());
    for (const auto& e : ts.edges)
        edges.push_back({double(e.left), double(e.right), id(e.parent), id(e.child)});
    auto t = [&](std::int32_t x) { return time[static_cast<std::size_t>(x)]; };
    std::sort(edges.begin(), edges.end(), [&](const Edge& a, const Edge& b) {
        if (t(a.parent) != t(b.parent)) return t(a.parent) < t(b.parent);
        if (a.parent != b.parent) return a.parent < b.parent;
        return a.child != b.child ? a.child < b.child : a.left < b.left;
    });
    std::vector<double> left, right;
    std::vector<std::int32_t> parent, child, insertion(edges.size()), removal;
    for (const Edge& e : edges) {
        left.push_back(e.left);
        right.push_back(e.right);
        parent.push_back(e.parent);
        child.push_back(e.child);
    }
    std::iota(insertion.begin(), insertion.end(), 0);
    removal = insertion;
    auto edge = [&](std::int32_t k) -> const Edge& { return edges[static_cast<std::size_t>(k)]; };
    std::sort(insertion.begin(), insertion.end(), [&](auto a, auto b) {
        return edge(a).left != edge(b).left ? edge(a).left < edge(b).left : a < b;
    });
    std::sort(removal.begin(), removal.end(), [&](auto a, auto b) {
        return edge(a).right != edge(b).right ? edge(a).right < edge(b).right : a > b;
    });

    // Mutations by site, oldest first.
    std::vector<std::size_t> order(ts.mutations.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        const auto& x = ts.mutations[a];
        const auto& y = ts.mutations[b];
        return x.site != y.site ? x.site < y.site : x.birth < y.birth;
    });
    // For the parent of a mutation: the nearest one above it in the tree there.
    std::vector<std::size_t> by_child(edges.size());
    std::iota(by_child.begin(), by_child.end(), std::size_t{0});
    std::sort(by_child.begin(), by_child.end(), [&](std::size_t a, std::size_t b) {
        return edges[a].child != edges[b].child ? edges[a].child < edges[b].child
                                                : edges[a].left < edges[b].left;
    });
    auto parent_at = [&](std::int32_t x, double site) -> std::int32_t {
        auto it = std::upper_bound(by_child.begin(), by_child.end(), std::pair{x, site},
                                   [&](const auto& key, std::size_t k) {
            return key.first != edges[k].child ? key.first < edges[k].child : key.second < edges[k].left;
        });
        if (it == by_child.begin()) return -1;
        const Edge& e = edges[*--it];
        return e.child == x && site < e.right ? e.parent : -1;
    };
    std::vector<double> position, mutation_time;
    std::vector<std::int32_t> site, node, above;
    std::vector<std::string> ancestral, derived, mutation_metadata;
    std::map<std::int32_t, std::int32_t> latest;       // at this site, by node
    for (const std::size_t k : order) {
        const auto& m = ts.mutations[k];
        if (position.empty() || position.back() != double(m.site)) {
            position.push_back(double(m.site));
            ancestral.push_back(std::to_string(kRefAllele));
            latest.clear();
        }
        const std::int32_t where = id(m.node);
        std::int32_t up = -1;
        if (!latest.empty())
            for (std::int32_t x = where; x != -1 && up == -1; x = parent_at(x, double(m.site)))
                if (const auto it = latest.find(x); it != latest.end()) up = it->second;
        latest[where] = static_cast<std::int32_t>(site.size());
        above.push_back(up);
        site.push_back(static_cast<std::int32_t>(position.size() - 1));
        node.push_back(where);
        mutation_time.push_back(age(m.birth));
        derived.push_back(std::to_string(m.allele));
        std::ostringstream text;
        text.precision(17);
        text << "{\"s\":" << m.sel_coeff << ",\"h\":" << m.dominance_h << "}";
        mutation_metadata.push_back(text.str());
    }

    detail::Kastore file;
    const std::string json = "{\"codec\":\"json\"}";
    const std::vector<double> no_numbers;
    const std::vector<std::int32_t> no_ids;
    auto rows = [](std::size_t count) { return std::vector<std::string>(count); };
    file.put("sequence_length", std::vector<double>{double(ts.num_sites)});
    file.put_signed("time_units", std::string("generations"));
    file.put_signed("metadata", std::string());
    file.put_signed("metadata_schema", std::string());

    std::vector<std::string> sexes;
    for (const Sex s : ts.sexes)
        sexes.push_back(s == Sex::Female ? "{\"sex\":\"female\"}" : s == Sex::Male
                                         ? "{\"sex\":\"male\"}" : "{\"sex\":\"hermaphrodite\"}");
    file.put("individuals/flags", std::vector<std::uint32_t>(ts.sexes.size(), 0));
    file.put("individuals/location", no_numbers);
    file.put("individuals/location_offset", std::vector<std::uint64_t>(ts.sexes.size() + 1, 0));
    file.put("individuals/parents", no_ids);
    file.put("individuals/parents_offset", std::vector<std::uint64_t>(ts.sexes.size() + 1, 0));
    file.put_rows("individuals/metadata", sexes);
    file.put("individuals/metadata_schema", json);

    file.put("nodes/time", time);
    file.put("nodes/flags", flags);
    file.put("nodes/population", population);
    file.put("nodes/individual", individual);
    file.put_rows("nodes/metadata", rows(n));
    file.put("nodes/metadata_schema", std::string());

    file.put("edges/left", left);
    file.put("edges/right", right);
    file.put("edges/parent", parent);
    file.put("edges/child", child);
    file.put_rows("edges/metadata", rows(edges.size()));
    file.put("edges/metadata_schema", std::string());
    file.put("indexes/edge_insertion_order", insertion);
    file.put("indexes/edge_removal_order", removal);

    for (const char* key : {"left", "right", "time"}) file.put(std::string("migrations/") + key, no_numbers);
    for (const char* key : {"node", "source", "dest"}) file.put(std::string("migrations/") + key, no_ids);
    file.put_rows("migrations/metadata", {});
    file.put("migrations/metadata_schema", std::string());

    file.put("sites/position", position);
    file.put_rows("sites/ancestral_state", ancestral);
    file.put_rows("sites/metadata", rows(position.size()));
    file.put("sites/metadata_schema", std::string());

    file.put("mutations/site", site);
    file.put("mutations/node", node);
    file.put("mutations/parent", above);
    file.put("mutations/time", mutation_time);
    file.put_rows("mutations/derived_state", derived);
    file.put_rows("mutations/metadata", mutation_metadata);
    file.put("mutations/metadata_schema", json);

    std::vector<std::string> names;
    for (std::size_t d = 0; d < populations; ++d)
        names.push_back("{\"name\":\"pop_" + std::to_string(d) + "\",\"description\":\"\"}");
    file.put_rows("populations/metadata", names);
    file.put("populations/metadata_schema", json);
    file.put_rows("provenances/timestamp", {});
    file.put_rows("provenances/record", {});

    file.put_signed("uuid", file.uuid());
    file.put_signed("format/name", "tskit.trees");
    file.put("format/version", std::vector<std::uint32_t>{12, 7});
    file.write(os);
}

/// The same to a file.  Returns false if it cannot be written.
inline bool write_trees(const std::string& filename, const TreeSequence& ts) {
    std::ofstream ofs(filename, std::ios::binary);
    if (!ofs) return false;
    write_trees(ofs, ts);
    return static_cast<bool>(ofs.flush());
}

}  // namespace gensim
