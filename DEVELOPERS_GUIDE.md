# gensim Developer's Guide

A comprehensive reference for developers extending, integrating, or contributing to the **gensim** forward-in-time diploid population genetics simulation library.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Build & Toolchain](#2-build--toolchain)
3. [Core Type System](#3-core-type-system)
4. [C++20 Concepts — The Contract Layer](#4-c20-concepts--the-contract-layer)
5. [Allele Registry](#5-allele-registry)
6. [Storage Backends](#6-storage-backends)
7. [Distribution of Fitness Effects (DFE)](#7-distribution-of-fitness-effects-dfe)
8. [Mutation Policies](#8-mutation-policies)
9. [Recombination Policies](#9-recombination-policies)
10. [Fitness Policies](#10-fitness-policies)
11. [Selection Policies](#11-selection-policies)
12. [Mating System Policies](#12-mating-system-policies)
13. [Multi-Chromosome Genomes](#13-multi-chromosome-genomes)
14. [Quantitative Trait Models](#14-quantitative-trait-models)
15. [Variable Mutation Rate Maps](#15-variable-mutation-rate-maps)
16. [Population Container](#16-population-container)
17. [Simulation Drivers](#17-simulation-drivers)
18. [Event / Hook System](#18-event--hook-system)
19. [Demographics](#19-demographics)
20. [Migration & Demes](#20-migration--demes)
21. [Statistics](#21-statistics)
22. [Linkage Disequilibrium](#22-linkage-disequilibrium)
23. [Population Differentiation (Fst)](#23-population-differentiation-fst)
24. [Garbage Collection](#24-garbage-collection)
25. [Ancestry Tracking](#25-ancestry-tracking)
26. [Serialization / Checkpointing](#26-serialization--checkpointing)
27. [Output Formats](#27-output-formats)
28. [Writing Custom Policies](#28-writing-custom-policies)
29. [Performance Considerations](#29-performance-considerations)
30. [Thread Safety](#30-thread-safety)
31. [Extending the Library](#31-extending-the-library)
32. [Troubleshooting & Common Pitfalls](#32-troubleshooting--common-pitfalls)
33. [The Web App](#33-the-web-app)

---

## 1. Architecture Overview

gensim is a **header-only C++20 library** that uses **compile-time polymorphism** throughout — no virtual functions in the hot path.  Every configurable aspect (storage, mutation, recombination, fitness, selection, mating) is a template parameter or lightweight policy object.

```mermaid
flowchart TD
    user["Your program<br>chooses policies, builds a population, runs it"]
    sim["Simulation / AdvancedSimulation<br>the generation loop"]
    pop["Population"]
    store["Storage<br>DenseHaplotypes, SparseVariants or your own"]
    table["AlleleTable<br>effect, dominance and origin of every allele"]
    opts["Options of AdvancedSimulation<br>selection, mating system, demographic schedule,<br>demes and migration, hooks, pedigree and tree sequence,<br>garbage collection"]
    policies["Policies of the population<br>mutation, recombination, fitness"]
    analysis["Analysis and output<br>statistics, LD, Fst, traits, VCF, PLINK, checkpoints"]

    user --> sim --> pop --> store
    pop --> table
    opts -.-> sim
    policies -.-> pop
    store --> analysis
    table --> analysis
```

### Key design principles

| Principle | How it manifests |
|-----------|-----------------|
| **Zero-cost abstraction** | Policy objects are structs with `operator()` — fully inlined. No vtable. |
| **Double-buffered storage** | Parents (front buffer, read-only) ↔ Offspring (back buffer, write-only). `swap_buffers()` is O(1). |
| **Concept-gated generics** | Every pluggable interface has a C++20 concept. Custom types that satisfy the concept are automatically usable. |
| **Composability** | Mix and match any combination of storage × mutation × recombination × fitness × selection × mating policies. |
| **Shared allele table** | `AlleleTable` is passed by reference, enabling multi-population scenarios (migration, metapopulations). |

### Headers by layer

Each layer uses only the ones above it, and headers within a layer may use each other.

| Layer | Headers |
|-------|---------|
| Basics | `types`, `concepts`, `parallel`, `allele_table` |
| Genotype storage | `dense_haplotypes`, `sparse_variants` |
| Models | `dfe`, `mutation_model`, `mutation_rate_map`, `recombination_model`, `fitness_model`, `selection`, `mating_system`, `quantitative_trait`, `chromosome` |
| Population | `population` |
| Simulation | `demographics`, `migration`, `ancestry`, `tree_sequence`, `gc`, `events`, `simulation` |
| Analysis and files | `statistics`, `ld`, `fst`, `output_formats`, `serialization` |

All headers are included by **`gensim.hpp`** for single-include convenience.

---

## 2. Build & Toolchain

### Requirements

- **Language standard**: C++20
- **No external dependencies**
- **Header-only** — nothing to link

### Compiler support

| Compiler | Minimum version | Command |
|----------|----------------|---------|
| MSVC (not covered by CI) | 2022 (v19.30+) | `cl /O2 /std:c++20 /EHsc /Iinclude src\main.cpp /Fe:gensim.exe` |
| GCC | 12+ | `g++ -O3 -std=c++20 -Iinclude -pthread -o gensim src/main.cpp` |
| Clang | 15+ | `clang++ -O3 -std=c++20 -Iinclude -pthread -o gensim src/main.cpp` |

### Tests

```bash
for t in tests/test_*.cpp; do
    n=$(basename "$t" .cpp)
    g++ -O2 -std=c++20 -Iinclude -pthread -o "$n" "$t" && ./"$n" || echo "FAILED: $n"
done
```

| Program | Checks |
|---------|--------|
| `test_inheritance` | Mendelian and biased transmission, meiotic drive and gene drives against their expectations, inversions, inheritance outside the genome, cultural transmission, neutral diversity against theory, selection policies with every mating system, cloning versus selfing |
| `test_chromosome` | X, Y and mitochondrial DNA along lines of descent and in simulations, drift, fitness, exports |
| `test_demographics` | Population-size schedules; genotypes, mutation, sexes and drift while the size changes; size that follows from fitness, mutational meltdown |
| `test_space` | The landscape and its edges, neighbours against a search of everybody, distances between mates and from the mother, habitat choice, clumping with and without competition, isolation by distance |
| `test_epistasis` | Fitness of single individuals with one and several pairs; the two-locus expectation; simulations against it with and without recombination; a fitness valley |
| `test_life_history` | Overlapping generations: survivors keep genome, record and place; ages; diversity against the expectation; fecundity and survival by age and fitness; with threads, tree sequences, demes, changing size, learning |
| `test_niche` | An environment per deme and per grid cell; frequency and environment against the expected course, with its overshoot; demes and places of their own |
| `test_epigenetics` | Share and age of marks against the expectation; marks at their sites only; two kinds at once; a trait that follows a swinging optimum; marks first and mutations later when the optimum stays |
| `test_regulatory` | Development by hand, pleiotropy and epistasis in a small network, the matrix in the genome, founders, robustness rising under selection and not without |
| `test_coevolution` | Who infects whom; fitness by hand; frequencies in both populations against the expectation; cycles and the parasites' lag; a rare host's advantage; gene for gene with and without costs |
| `test_migration` | Where parents come from, for every mating system; Fst against theory; empty demes, checkpoints |
| `test_statistics` | Statistics against brute-force calculations and theory |
| `test_traits` | Variance components and heritability against theory and simulated offspring; trait fitness |
| `test_ancestry` | The recorded pedigree against the genotypes |
| `test_tree_sequence` | Recorded genealogies and mutations reproduce the genotypes exactly; coalescence times |
| `test_output` | The exact contents of every export format |
| `test_core` | Monogamy, extinction, zero rates, mixture DFEs, checkpoints |
| `test_parallel` | Simulations on several threads: the same results for every number of threads, with every option; Mendelian transmission |
| `test_app` | The web app (§33): statistics, theory, planned events and splits, large populations, exact repetition of saved runs, the ready-made models, tables as CSV, TSV and JSON, HTTP server |

Run `test_app` from the root of the repository. GitHub Actions (`.github/workflows/tests.yml`) builds the demo, the complete programs in the README and all tests with GCC and Clang, with warnings as errors, on every pull request. New files named `tests/test_*.cpp` are included automatically.

ThreadSanitizer reports a race on `signgam` inside `lgamma`, called by `std::poisson_distribution`. It is harmless: nothing reads that variable.

### VS Code IntelliSense

If the C/C++ extension reports errors on concepts, set `"cppStandard": "c++20"` and add `"${workspaceFolder}/include"` to `includePath` in `.vscode/c_cpp_properties.json`.

---

## 3. Core Type System

**Header:** `types.hpp`

All fundamental types are centralised here so that width changes propagate automatically.

### Type aliases

| Alias | Underlying type | Purpose |
|-------|----------------|---------|
| `AlleleID` | `uint32_t` | Lightweight integer tag for alleles |
| `SiteIndex` | `size_t` | Position along the genome |
| `Generation` | `uint64_t` | Generation counter |
| `Fitness` | `double` | Individual fitness value |
| `DemeID` | `uint32_t` | Subpopulation identifier |
| `ChromosomeID` | `uint32_t` | Chromosome identifier |
| `TraitValue` | `double` | Quantitative trait phenotype value |

### Sentinel constants

| Constant | Value | Meaning |
|----------|-------|---------|
| `kNoAllele` | `AlleleID::max()` | Uninitialised / missing allele |
| `kRefAllele` | `0` | Ancestral / reference allele |
| `kNoDeme` | `DemeID::max()` | Single-population mode (no deme assignment) |

### Enumerations

```cpp
enum class Sex : uint8_t { Female = 0, Male = 1, Hermaphrodite = 2 };
enum class ChromosomeType : uint8_t { Autosome = 0, X = 1, Y = 2, Mitochondrial = 3 };
```

### Structs

**`Position2D`** — 2D spatial coordinate for landscape simulations:
```cpp
struct Position2D { double x = 0.0; double y = 0.0; };
```

**`Individual`** — per-individual metadata record:
```cpp
struct Individual {
    size_t      index    = 0;               // haplotypes at 2*index, 2*index+1
    Sex         sex      = Sex::Hermaphrodite;
    uint16_t    age      = 0;               // 0 = newborn
    Position2D  position {};
    DemeID      deme     = kNoDeme;
    std::vector<TraitValue> traits;         // filled by trait models
    std::vector<double>     info_fields;    // arbitrary per-individual data
};
```

`Individual` lives in `types.hpp` (rather than `population.hpp`) so that mating systems, trait models, and output formatters can use it without circular includes.

---

## 4. C++20 Concepts — The Contract Layer

**Header:** `concepts.hpp` (core), `mating_system.hpp` (MatingSystemConcept)

Every pluggable interface is formalised as a C++20 concept, providing:
- **Documentation** — the required API surface is machine-readable
- **Diagnostics** — template errors become short, actionable messages
- **Extensibility** — third-party types satisfying a concept work automatically

### Concept reference

#### `HaplotypeStorage<S>`

The minimal interface every storage backend must satisfy.

```cpp
template <typename S>
concept HaplotypeStorage = requires(S s, const S cs, size_t idx, SiteIndex site) {
    { cs.num_individuals() } -> std::convertible_to<size_t>;
    { cs.num_sites()       } -> std::convertible_to<size_t>;
    { cs.num_haplotypes()  } -> std::convertible_to<size_t>;
    { s.copy_segment(idx, idx, site, site) };              // front → back block copy
    { s.swap_buffers() };                                   // O(1) swap
    { cs.count_segregating_sites() } -> std::convertible_to<size_t>;
};
```

#### `PointerAccessStorage<S>`

Extends `HaplotypeStorage` with contiguous per-haplotype memory access. Enables `memcpy`-based block copies and direct array iteration.

```cpp
template <typename S>
concept PointerAccessStorage = HaplotypeStorage<S> &&
    requires(S s, const S cs, size_t hap) {
        { cs.hap_ptr(hap)          } -> std::same_as<const AlleleID*>;
        { s.hap_ptr(hap)           } -> std::same_as<AlleleID*>;
        { s.offspring_hap_ptr(hap) } -> std::same_as<AlleleID*>;
    };
```

#### `ResizableOffspringStorage<S>`

Needed only if the population size changes: `resize_offspring(n)` and `num_offspring_haplotypes()`. Both built-in backends satisfy this.

#### `ElementAccessStorage<S>`

Extends `HaplotypeStorage` with per-element get/set. Both built-in backends satisfy this.

```cpp
template <typename S>
concept ElementAccessStorage = HaplotypeStorage<S> &&
    requires(S s, const S cs, size_t hap, SiteIndex site, AlleleID a) {
        { cs.get(hap, site)             } -> std::convertible_to<AlleleID>;
        { cs.offspring_get(hap, site)   } -> std::convertible_to<AlleleID>;
        { s.offspring_set(hap, site, a) };
    };
```

#### `HaplotypeSample<S>`

What the statistics and LD functions need: `num_sites()`, `num_haplotypes()`, `get()` and `count_segregating_sites()`. Every `ElementAccessStorage` is one, and so is `ChromosomeCopies`, which may hold an odd number of haplotypes.

#### Policy concepts

| Concept | Signature pattern |
|---------|-------------------|
| `MutationPolicyFor<M, S>` | `m(storage&, table&, gen, rng)` |
| `RecombinationPolicyFor<R, S>` | `r(parents, offspring, h0, h1, offspring_hap, rng)` |
| `FitnessPolicyFor<F, S>` | `f(storage, ind_idx, table) → Fitness` |
| `SelectionPolicyConcept<SP>` | `sp(fitnesses, rng) → size_t` |
| `MatingSystemConcept<MS>` | `ms(individuals, fitnesses, rng) → ParentPair` |
| `DFEConcept<D>` | `d(rng) → double` |

---

## 5. Allele Registry

**Header:** `allele_table.hpp`

The `AlleleTable` is the genome-wide registry that maps `AlleleID` → metadata. It is **shared by reference** across populations, enabling migration scenarios.

### AlleleInfo

```cpp
struct AlleleInfo {
    Generation origin_gen = 0;     // generation the mutation arose
    Fitness    sel_coeff  = 0.0;   // selection coefficient s
    double     dominance_h = 0.5;  // dominance coefficient h
    std::string label;             // optional human-readable label
};
```

### AlleleTable API

```cpp
class AlleleTable {
public:
    AlleleTable(size_t reserve_hint = 4096);

    AlleleID new_allele(AlleleInfo info);     // permanent ID, never reused
    AlleleID new_mutation(AlleleInfo info);   // ID may be reused once GC finds it lost
    void ensure_permanent(size_t count);      // make IDs [0, count) valid and permanent
    AlleleInfo&       operator[](AlleleID);   // O(1) lookup (mutable)
    const AlleleInfo& operator[](AlleleID) const;
    size_t size() const noexcept;
};
```

**Important**: `AlleleID 0` is pre-inserted as the reference allele with `sel_coeff = 0`. New alleles get successive IDs starting from 1, except that `new_mutation()` first reuses slots freed by GC. `size()` counts slots, including free ones.

**ID reuse**: with GC enabled, an ID from `new_mutation()` (used by the built-in infinite-alleles policies) can refer to a different mutation after the original is lost. Use `new_allele()` for alleles you track by ID or key external data by, such as `MultiTraitAdditiveModel::set_effects()`.

**Thread-safety**: Not thread-safe by default. For parallel mutation, either use a mutex or give each thread a local table and merge afterward.

---

## 6. Storage Backends

### DenseHaplotypes

**Header:** `dense_haplotypes.hpp`

A flat `std::vector<AlleleID>` of shape `(2N, L)` in row-major order. Every cell stores an allele (even reference alleles). Best when L is moderate or the mutation rate is high.

```cpp
class DenseHaplotypes {
public:
    DenseHaplotypes(size_t num_individuals, size_t num_sites);

    // Size queries
    size_t num_individuals() const;     // N
    size_t num_sites() const;           // L
    size_t num_haplotypes() const;      // 2N
    size_t num_offspring_haplotypes() const;  // differs while N is changing

    // Element access (front buffer = parents)
    AlleleID  get(size_t hap, SiteIndex pos) const;
    AlleleID* hap_ptr(size_t hap);                        // raw row pointer
    const AlleleID* hap_ptr(size_t hap) const;

    // Element access (back buffer = offspring)
    AlleleID  offspring_get(size_t hap, SiteIndex pos) const;
    void      offspring_set(size_t hap, SiteIndex pos, AlleleID a);
    AlleleID* offspring_hap_ptr(size_t hap);

    // Block copy (front → back)
    void copy_segment(size_t src_hap, size_t dst_hap,
                      SiteIndex begin, SiteIndex end);    // uses memcpy

    // Lifecycle
    void swap_buffers();                                  // O(1) unless N changed
    void resize_offspring(size_t new_n);                  // set offspring count
    void resize(size_t new_n, size_t new_l);

    // Statistics
    size_t count_segregating_sites() const;   // sites with more than one allele
    std::vector<std::pair<AlleleID, size_t>> allele_counts(SiteIndex site) const;
};
```

**Satisfies:** `PointerAccessStorage` ∧ `ElementAccessStorage`

**Memory:** `2 × 2N × L × sizeof(AlleleID)` = `16NL` bytes (two buffers).

### SparseVariants

**Header:** `sparse_variants.hpp`

Stores only non-reference sites. Each `Variant` holds a position and a vector of alleles for all haplotypes at that site.

```cpp
struct Variant {
    SiteIndex pos;
    std::vector<AlleleID> alleles;  // length 2N, one per haplotype
};

class SparseVariants {
public:
    SparseVariants(size_t num_individuals, size_t num_sites);

    // Element access: O(log V) per call (binary search)
    AlleleID get(size_t hap, SiteIndex pos) const;
    void     set(size_t hap, SiteIndex pos, AlleleID a);
    AlleleID offspring_get(size_t hap, SiteIndex pos) const;
    void     offspring_set(size_t hap, SiteIndex pos, AlleleID a);

    void copy_segment(size_t src, size_t dst, SiteIndex begin, SiteIndex end);
    void clear_offspring_buffer();
    void swap_buffers();        // swap + clear back
    void resize_offspring(size_t new_n);
    size_t num_offspring_haplotypes() const;

    const std::vector<Variant>& variants() const;   // front buffer
    size_t count_segregating_sites() const;
};
```

**Satisfies:** `ElementAccessStorage` (but **not** `PointerAccessStorage` — no contiguous per-haplotype memory)

**Memory:** Proportional to number of segregating sites, not L.

### Choosing a backend

| Scenario | Recommended | Why |
|----------|-------------|-----|
| High μ, large L | `DenseHaplotypes` | amortised O(1) access, memcpy recombination |
| Low μ, large L, few segregating sites | `SparseVariants` | memory ∝ V instead of L |
| Need `hap_ptr()` for external tools | `DenseHaplotypes` | only Dense has contiguous rows |
| Custom | Implement `HaplotypeStorage` | any type satisfying the concept works |

---

## 7. Distribution of Fitness Effects (DFE)

**Header:** `dfe.hpp`

DFEs generate the selection coefficient `s` for each new mutation. They are used by `DFEMutation`, `RegionalDFEMutation`, and anywhere a random `s` is needed.

### Concrete DFE types

| Type | Constructor | Distribution |
|------|-------------|--------------|
| `FixedDFE` | `FixedDFE{s}` | Point mass at `s` |
| `ExponentialDFE` | `ExponentialDFE{mean_s}` | Exponential with sign from `mean_s` |
| `GammaDFE` | `GammaDFE{mean_s, shape}` | Gamma(shape, \|mean_s\|/shape) with sign from `mean_s`; `shape < 1` = leptokurtic |
| `NormalDFE` | `NormalDFE{mean_s, stddev}` | Normal(mean_s, stddev²) |
| `UniformDFE` | `UniformDFE{lo, hi}` | Uniform on [lo, hi] |
| `MixtureDFE` | `MixtureDFE{components}` | Weighted mixture of any of the above |

All satisfy `DFEConcept`: `d(rng) → double`.

### Type-erased variant

```cpp
using DFEVariant = std::variant<FixedDFE, ExponentialDFE, GammaDFE,
                                NormalDFE, UniformDFE, MixtureDFE>;

// Draw from variant:
double s = draw_s(dfe_variant, rng);  // dispatched via std::visit
```

### Example: mixture DFE

```cpp
// 70% neutral, 20% slightly deleterious, 10% strongly deleterious
MixtureDFE dfe{{
    {0.7, FixedDFE{0.0}},
    {0.2, NormalDFE{-0.001, 0.0005}},
    {0.1, GammaDFE{-0.05, 0.3}}
}};
DFEMutation mut{1e-5, dfe, 0.5};   // usable in any DFE-based mutation policy
```

---

## 8. Mutation Policies

**Headers:** `mutation_model.hpp`, `mutation_rate_map.hpp`

Mutation policies apply new mutations to the offspring back buffer after recombination. All provide overloads for both `DenseHaplotypes` and `SparseVariants`.

### Standard mutation policies (`mutation_model.hpp`)

| Policy | Fields | Description |
|--------|--------|-------------|
| `BernoulliInfiniteAlleles` | `mu = 1e-5` | Each mutation creates a new unique `AlleleID`. Poisson-scattered. |
| `BernoulliFiniteAlleles` | `mu = 1e-5`, `K = 4` | Draws allele from {0..K−1}, ensuring change. |
| `DFEMutation` | `mu`, `dfe` (DFEVariant), `default_h = 0.5` | Infinite-alleles + DFE-drawn `sel_coeff` per mutation. |

**Signature:** `operator()(Storage&, AlleleTable&, Generation, mt19937_64&) const`

### Advanced mutation policies (`mutation_rate_map.hpp`)

| Policy | Fields | Description |
|--------|--------|-------------|
| `MappedMutation` | `rate_map` (MutationRateMap) | Neutral infinite-alleles mutation with variable per-site rates. |
| `RegionalDFEMutation` | `rate_map`, `type_map` (MutationTypeMap) | The same with a DFE and dominance per region; sites in no region mutate neutrally. Different DFEs for different genomic regions (exons, introns, regulatory). |

### Epigenetic marks (`epigenetics.hpp`)

`Epimutation<Base>` runs the mutation policy `Base` and then, at the sites in `sites`, adds and removes marks:

| Member | Meaning |
|---|---|
| `base` | The mutation policy for the DNA |
| `sites` | The sites that can be marked |
| `rate` | Chance per generation that an unmarked copy is marked |
| `loss` | Chance per generation that a mark is lost |
| `lifetime` | Generations after which a mark is removed; 0 for never |
| `effect`, `dominance` | `sel_coeff` and `dominance_h` of a mark: what the fitness and trait models use |
| `label` | Label of the marks in the allele table, `"epimark"`; give each kind its own |

```cpp
Epimutation<DFEMutation> mut;
mut.base = DFEMutation{1e-5, NormalDFE{0.0, 0.5}, 0.5};
mut.sites = {0, 1, 2, 3, 4};
mut.rate = 0.02;  mut.lifetime = 8;  mut.effect = 0.25;
```

- **A mark is an allele.** It is stored in the genotypes, inherited and recombined like a mutation; nothing in the storage changes. Its age is `gen − origin_gen` of its allele, so marks made in different generations are different alleles, and statistics count them as such. Use `pop.mutation_policy().is_mark(allele)` and `share_marked(storage)` to count marks as one kind. Ask the policy that the population holds: it is a copy of the one you gave.
- **The allele table stays small.** With a lifetime there are `lifetime + 1` alleles, used in turn: a mark made in generation g is gone after g + lifetime. Without one there is a single allele.
- **To begin with marks**, write `pop.mutation_policy().allele_for(table, gen)` into the genotypes.
- **Mutations at the same sites.** A copy that carries a mutation at a site for marks is left alone.
- **Several kinds**, for instance with opposite effects: `Epimutation<Epimutation<Base>>`, with different `sites` and `label`.
- **Expectation.** `mark_share_expected(rate, loss, lifetime)` is the share of marked copies where nothing selects. A mark lasts `lifetime` generations, or 1/`loss`, or (1 − (1 − loss)^lifetime)/loss with both; an unmarked copy waits 1/`rate`.
- **What to expect with selection.** With an optimum that swings (`MovingOptimumFitness`), the trait follows it far better than with mutations alone, and mean fitness is higher if the swings are wide; with narrower swings the variation that marks add can offset the gain. When the optimum moves and stays, marks respond within a few generations and mutations with the same effect replace most of them later, if the marks alone do not reach the optimum. `test_epigenetics` shows both.
- Tree sequences record a new mark, and its removal, as mutations. After a checkpoint the marks are found again by their label.
- Cost: one pass over the offspring for every site in `sites`.

### Performance: Poisson-scattered mutations

All policies use the Poisson approximation: instead of testing each of the L sites with probability μ, draw `k ~ Poisson(μ·L)` mutations per haplotype and place them at random sites. This makes the mutation step **O(μ·L·2N)** instead of **O(L·2N)** — a huge speedup when μ·L ≪ L.

---

## 9. Recombination Policies

**Header:** `recombination_model.hpp`

Recombination policies produce one offspring haplotype by copying alternating segments from two parental haplotypes.

### RecombinationMap

```cpp
struct RecombinationMap {
    std::vector<SiteIndex> endpoints;   // segment boundaries, sorted
    std::vector<double>    rates;       // per-segment recombination rate

    static RecombinationMap uniform(size_t L, double rate);
    double total_map_length() const;
    std::vector<double> cumulative_weights() const;
};
```

### Policies

| Policy | Fields | Description |
|--------|--------|-------------|
| `SingleCrossover` | — | One uniform random breakpoint in [1, L−1]. Uses `memcpy` for Dense. |
| `MultiBreakpoint` | `expected_breakpoints = 1.0` | Poisson-distributed number of crossovers at uniform positions. |
| `MappedCrossover` | `rmap` (RecombinationMap) | Variable rates along the genome — models hotspots and coldspots. |

**Signature:** `operator()(const Storage&, Storage&, hap0, hap1, offspring_hap, mt19937_64&) const`

Policies start copying from `hap0`. `Population::recombine()` randomises which parental haplotype is passed first, so that both are transmitted equally often at every site. If you call a policy directly, you must do the same.

The built-in policies also have `breakpoints(num_sites, rng)`, the sorted sites where copying switches to the other haplotype. `Population::recombine()` uses it when asked for the `InheritedSegment`s, i.e. which parental haplotype each part of a gamete came from. Give your own policy this function if you need them.

For several chromosomes, use `ChromosomeRecombination` ([section 13](#13-multi-chromosome-genomes)).

### Biased transmission

A policy can change the chance that each of a parent's two haplotypes is passed on, for meiotic drive and gene drives. Give it the member

```cpp
Transmission transmission(const Storage& parents, size_t parent, size_t chromosome) const;

struct Transmission {
    double    first = 0.5;   // chance that the gamete carries haplotype 2 * parent at `site`
    SiteIndex site  = 0;     // site in the genome, on the chromosome asked about
};
```

It is asked once for every chromosome of every gamete and can read the parent's genotype. The chance applies at `site`; crossovers are placed as always, so other sites follow as far as they are linked to it. A policy without the member, or one that returns `{}`, is fair, and gives the same results as before draw for draw.

```cpp
// Heterozygotes pass the driver at site 500 to 90% of their gametes.
struct Drive : MultiBreakpoint {
    AlleleID driver;
    Transmission transmission(const DenseHaplotypes& g, size_t parent, size_t) const {
        const bool first = g.get(2 * parent, 500) == driver, second = g.get(2 * parent + 1, 500) == driver;
        return {first == second ? 0.5 : first ? 0.9 : 0.1, 500};
    }
};
```

`MeioticDrive` in `selfish.hpp` is such a rule, ready to use: a list of driver alleles, each with its site and the share of a heterozygote's gametes it gets.

```cpp
MeioticDrive drive;
drive.add(500, driver, 0.9);                               // site, allele, share of the gametes
Driven<MultiBreakpoint> rec{{1.0}, drive};                 // a single chromosome
BasicChromosomeRecombination<MeioticDrive> rec2{genome, drive.add(1200, other, 0.7, 1)};   // on chromosome 1
```

- **Cost.** Give the driver a negative `sel_coeff` in the `AlleleTable`; the fitness policy does the rest. With a cost for two copies only (`dominance_h` 0) that is large enough, −s > 2 (1 − share), the driver stops at the frequency (2 share − 1) / −s.
- **Expectation.** `driver_frequency_after(p, share, s, h)` is the frequency a generation later in a large population with random mating, and `driver_equilibrium(share, s, h)` where it ends. `test_inheritance` holds simulations against both.
- **Two drivers in one parent.** At the same site they share the gametes by their odds, share / (1 − share). At different sites of a chromosome only the stronger one acts, since a gamete is decided at one site.

### Suppressed crossovers: inversions

A policy with the member

```cpp
void suppress(const Storage& parents, size_t parent, size_t chromosome, vector<SiteIndex>& breakpoints) const;
```

may take away crossovers of a gamete, depending on the genotype of the parent. A breakpoint b separates the sites b − 1 and b. On a single chromosome this needs the policy's `breakpoints()`.

`Inversions` uses it. An inversion is an interval of sites and a marker: an allele at one of its sites, carried by the haplotypes with the inverted arrangement.

```cpp
Inversions inversions;
inversions.add(200, 400, 300, inverted);                    // sites [200, 400), marker site, marker allele
WithRules<MultiBreakpoint, Inversions> rec{{2.0}, inversions};                             // a single chromosome
BasicChromosomeRecombination<Inversions> rec2{genome, inversions.add(900, 950, 920, other, 1)};   // on chromosome 1
```

- In a parent with one copy, no crossover falls within the interval; crossovers at its two ends stay. With two copies or none, recombination is as usual.
- Start an inversion by writing the marker allele into some haplotypes; it is inherited like any allele, so it can be selected, by its own coefficient or through the alleles it holds together.
- The order of the sites is not changed, and double crossovers within an inversion are left out.
- A haplotype loses its inversion if a mutation replaces the marker.
- Without an inversion to act on, the results are those of the policy alone, draw for draw.

`WithRules<Recombination, Rules>` adds any rules to a single-chromosome policy; `Driven` is the same thing under the name that suits drives.

### Conversion: gene drives

A policy with the member

```cpp
void convert(Storage& storage, size_t parent, size_t offspring_hap, mt19937_64& rng) const;
```

may change alleles of a gamete once it is made, before mutation. `Population::recombine()` calls it. It may read the parent and write the offspring haplotype with `offspring_set()`, at sites where the parent carries a non-reference allele only: then it also works on several threads. Tree sequences record the change as a mutation. A policy without the member draws no random numbers for it.

`GeneDrive` in `selfish.hpp` uses it for homing drives:

```cpp
GeneDrive homing;
homing.add(500, drive, resistant, 0.9, 0.2);               // site, alleles, cleavage, resistance
Driven<MultiBreakpoint, GeneDrive> rec{{1.0}, homing};
```

| A parent with | passes on |
|---|---|
| drive and wild type | the drive in ½ + ½ cleavage (1 − resistance) of its gametes, the resistant allele in ½ cleavage resistance, the wild type in the rest |
| drive and the resistant allele | each in half |
| two drives, or none | what it has |

- Every allele but the drive and the resistant one counts as wild type and can be cut.
- Make the two alleles with `AlleleTable::new_allele()`, whose IDs are never reused. Their costs are their selection coefficients.
- Only the site itself is converted. Sites on sex chromosomes are not supported.
- `gene_drive_after(frequencies, cleavage, resistance, drive_cost, resistant_cost)` gives the frequencies of the drive and of the resistant allele a generation later in a large population. Without resistance it agrees with `driver_frequency_after()` for a share of (1 + cleavage) / 2.
- For both kinds of drive at once, give a type that inherits from `MeioticDrive` and `GeneDrive`.

A bias at a site other than 0 needs the policy's `breakpoints()`. With several chromosomes, pass the rules to `BasicChromosomeRecombination<Rules>` ([section 13](#13-multi-chromosome-genomes)).

### Inheritance outside the genome

Records of individuals belong to slots, so a newborn has the sex, deme, position and info fields of the slot it is born into. A policy that has

```cpp
void inherit(Individual& child, const Individual& mother, const Individual& father, mt19937_64& rng) const;
```

decides instead what offspring take from their parents. `Simulation` and `AdvancedSimulation` call it once for every birth, after the two haplotypes are made; `child` starts as the record of its slot, and a clone has the same mother and father. Offspring then get records of their own, which replace those of the parents in `advance()`.

```cpp
// Offspring are born where their mother lives, and learn a habit from either parent.
struct Upbringing : MultiBreakpoint {
    void inherit(Individual& child, const Individual& mother, const Individual& father, std::mt19937_64& rng) const {
        child.position    = mother.position;
        child.info_fields = (std::bernoulli_distribution(0.5)(rng) ? mother : father).info_fields;
    }
};
```

The sex and deme of a slot are used before `inherit()` is called: for the sex chromosomes a gamete carries, and for the deme its parents are drawn from.

### Learning: cultural transmission

A policy may also have

```cpp
template <typename Storage>
void learn(Individual& child, const Individual& mother, const Individual& father,
           const std::vector<Individual>& elders, const Storage& genotypes, mt19937_64& rng) const;
```

which is called after `inherit()`, with the whole parental generation in `elders`. The child's own haplotypes, before mutation, are `genotypes.offspring_get(2 * child.index + k, site)`. A policy can have both members, from two rules: `WithRules<WithRules<MultiBreakpoint, A>, B>`.

`Learning` in `culture.hpp` is such a rule. The learned trait is the info field `field`:

| Member | Meaning |
|---|---|
| `from_parent` | Chance to learn from a parent (vertical); otherwise from another adult (oblique) |
| `from_mother` | If from a parent, the chance that it is the mother |
| `radius`, `same_deme` | Which other adults: within a distance of the mother, of her deme, or both. If there are none, the mother |
| `error_sd` | Standard deviation of a normal error added in copying |
| `success`, `naive` | Chance to learn at all, and the trait of those who do not |
| `predisposition` | A site, an allele and the chance to learn for those who carry it |

```cpp
Learning learning;
learning.from_parent = 0.5;                                      // half learn from an adult nearby
learning.radius = 2.0;
WithRules<MultiBreakpoint, Learning> rec{{1.0}, learning};       // or BasicChromosomeRecombination<Learning>{genome, learning}
teach(pop.individuals(), 0, [](std::size_t i) { return i < 100 ? 1.0 : 0.0; });
```

- **Fitness.** A fitness policy may take the record as a fourth argument, `fitness(storage, i, table, individual)`. `CulturalFitness<Base>` multiplies the fitness of `Base` by 1 + `benefit` × trait, and for carriers of the allele in `gene` by 1 + `gene->benefit` × trait as well.
- **Genes and culture together.** Either an allele that helps to learn (`predisposition`) a trait that is useful, or an allele that pays only with the trait (`gene`). In both, the allele spreads only where the trait is.
- **Expectation.** `learned_share_after(share, benefit, success)` is the share with a trait of 0 or 1 a generation later, when all learn from a parent. A useful trait that some fail to learn settles where `success × (1 + benefit) / (1 + benefit × share)` is 1.
- **Cost.** Learning from a nearby adult is one pass over the parental generation for every birth. Learning happens on one thread, so results do not depend on `set_threads()`.
- Nobody learns from their own generation: what is learned is fixed at birth.

### Example: recombination hotspot

```cpp
RecombinationMap rmap;
rmap.endpoints = {0, 800, 1200, 2000};
rmap.rates     = {1e-4, 1e-3, 1e-4};  // 10× hotspot at positions 800–1200
MappedCrossover rec{rmap};
```

---

## 10. Fitness Policies

**Header:** `fitness_model.hpp`

Fitness policies evaluate the fitness of a single individual from their genotype. They are called once per individual per generation by `Population::compute_fitness()`.

| Policy | Fields | Formula |
|--------|--------|---------|
| `NeutralFitness` | — | `w = 1.0` always |
| `AdditiveFitness` | — | `w = 1 + Σ contributions` (dominance-aware: het → h·s, hom → s) |
| `MultiplicativeFitness` | — | `w = Π(1 + contribution)` (dominance-aware) |
| `StabilizingSelectionFitness` | `optimum = 0.0`, `Vs = 1.0` | `w = exp(−(z − θ)² / (2·Vs))` |

**Signature:** `operator()(const Storage&, size_t individual, const AlleleTable&) const → Fitness`

**Dominance handling** (Additive & Multiplicative):
- Both haplotypes reference → contribution = 0
- Heterozygous (one allele non-ref) → contribution = h·s
- Homozygous derived (both same non-ref) → contribution = s
- Fitness is clamped to [0, ∞)

---

### Fitness that depends on the environment: niche construction

`niche.hpp` has an `Environment`: a number for every deme (`Environment::demes(count, start, rest, recovery)`) or for every cell of a grid on a `Landscape` (`Environment::grid(land, columns, rows, start, rest, recovery)`). It lasts from one generation to the next.

```cpp
auto env = std::make_shared<Environment>(Environment::demes(1, 1.0, 1.0, 0.1));
NicheFitness<> fitness;                  // NicheFitness<Base> multiplies the fitness of Base
fitness.environment = env;
fitness.site = 50;  fitness.allele = user;  fitness.slope = 1.0;  fitness.threshold = 0.5;
// ... population with `fitness`, simulation `sim` ...
construct_niche(sim, env, copies_of(50, user), -0.05);
```

- **What a generation does.** `construct_niche(sim, env, effect, gain)` adds to the `on_post_fitness` hook ([section 18](#18-event--hook-system)), keeping what was there. In every generation each cell moves back towards `rest` by the share `recovery` of the gap, and changes by `gain` times the mean of `effect(pop, i)` among those who live in it. `copies_of(site, allele)` is such an effect; any callable will do, for instance one that reads `pop.individuals()[i].traits`.
- **The order.** Fitness in generation g is evaluated in the environment left by the generations before. Then generation g changes it and reproduces. Selection therefore lags a generation behind what causes it.
- **What selects.** `NicheFitness` gives an allele the selection coefficient `slope × (E − threshold)` where the environment is E: 1 + s for two copies and 1 + h s for one. For anything else write a fitness policy that keeps the shared pointer and takes the record as a fourth argument, `fitness(storage, i, table, individual)`, and read `environment->at(individual)`.
- **Expectation.** `niche_after(state, slope, threshold, h, gain, rest, recovery)` is the allele's frequency and the environment a generation later, in one large population that mates at random. An allele that lowers the environment it needs balances at p = (rest − threshold) × recovery / (−2 gain), overshoots it, and swings around it, the environment being at its worst some generations after the allele is at its most. `test_niche` holds simulations against this.
- **Where.** `Environment::cell_of(individual)` is the deme, or the grid cell of the position; individuals without a deme are in the first. With `space.hpp` the environment changes where the carriers live.
- Fitness is read on several threads with `set_threads()`; the environment changes on one, between generations.
- A checkpoint does not hold the environment: save `env->state` with it.

### Fitness that depends on pairs of alleles: epistasis

`epistasis.hpp` has `EpistaticFitness<Base>`: the fitness of `Base` (by default `MultiplicativeFitness`), times 1 + effect for every pair of alleles that the individual carries both of. `add(site_a, allele_a, site_b, allele_b, effect)` adds a pair.

- **Carrying.** An allele counts on either copy, and the two need not be on the same one. One copy of each is therefore enough for the whole effect; how many copies there are matters only through the base.
- **Several pairs** multiply. A factor below 0 counts as 0, so an effect of −1 or less makes the combination lethal.
- **The base** may be any fitness policy, also one that reads the individual's record, such as `CulturalFitness`.
- **Expectation.** `two_locus_after(state, fitness, r)` gives the frequencies of the four haplotypes (`TwoLocus`: neither, A only, B only, both) a generation later in a large population with random mating, where the sites recombine with probability `r`. `two_locus_fitness(s_a, h_a, s_b, h_b, effect)` is the table of fitness that `EpistaticFitness<MultiplicativeFitness>` gives, and `two_locus_frequencies()` counts the haplotypes in a storage.
- **What to expect of it.** Two alleles that are costly alone and good together face a valley: below a threshold frequency both are lost. Because one copy of each carries the advantage and two copies cost more, they settle short of fixation beyond it. Linked sites keep an association that free recombination takes apart.
- Without pairs, or with effects of 0, the results are those of the base, bit for bit.

## 11. Selection Policies

**Header:** `selection.hpp`

Selection policies choose a parent index given a vector of fitnesses. `AdvancedSimulation` passes its selection policy to the mating system, which applies it to the individuals eligible for each parental role. The basic `Simulation` driver always uses fitness-proportionate selection.

| Policy | Fields | Mechanism |
|--------|--------|-----------|
| `FitnessProportionate` | — | P(i) ∝ w(i). Classic roulette-wheel / Wright–Fisher. |
| `TournamentSelection` | `tournament_size = 3` | Pick k random individuals, fittest wins. k=1 ≡ random. |
| `TruncationSelection` | `fraction = 0.5` | Only top fraction reproduce; uniform among eligible. |
| `RankSelection` | `selection_pressure = 1.5` | P(rank r) ∝ 2−sp+2(sp−1)(r−1)/(N−1). sp ∈ [1,2]. |
| `BoltzmannSelection` | `temperature = 1.0` | P(i) ∝ exp(w(i)/T). Uses log-sum-exp for stability. |

**Signature:** `operator()(const std::vector<Fitness>&, mt19937_64&) const → size_t`

`make_selector(policy, fitnesses)` returns a callable `(rng) → size_t` for repeated draws from one fitness vector. If the policy has `prepare(fitnesses)`, the work that depends only on the fitnesses (sorting, building a distribution) is done once; all built-in policies except `TournamentSelection`, which needs none, provide it.

`FitnessProportionate` throws `ExtinctionError` if no individual has positive fitness, when it is called directly. In a simulation that is not an error but the end of the population: see [Extinction](#extinction).

---

## 12. Mating System Policies

**Header:** `mating_system.hpp`

Mating system policies control how **pairs** of parents are formed. They sit between selection (which scores individuals) and recombination (which produces offspring genomes). The mating system is a template parameter of `AdvancedSimulation`.

### ParentPair

```cpp
struct ParentPair {
    size_t parent0;   // contributes haplotype 0 to offspring (maternal)
    size_t parent1;   // contributes haplotype 1 to offspring (paternal)
    bool   clonal = false;  // copy parent0's genome without meiosis
};
```

When `parent0 == parent1`, the offspring is selfed (two independent gametes from one parent), unless `clonal` is set, in which case it is an exact copy of `parent0`.

### Policies

| Policy | Fields | Description |
|--------|--------|-------------|
| `RandomMating` | — | Both parents drawn independently by the selection policy. Default for Wright–Fisher. |
| `SexualMating` | — | Requires Male + Female (else throws `ExtinctionError`, which in a simulation means the population dies out). Parent0 = female, Parent1 = male. Applies the selection policy within each sex. |
| `SelfingMating` | `selfing_rate = 0.0` | With probability σ, offspring from one parent (p0 == p1). Otherwise two random parents. |
| `MonogamousMating` | — | Random pairs, renewed every generation (female + male if both sexes are present). Selection picks a parent; its partner is the other. Unpaired individuals do not reproduce. |
| `AssortativeMating` | `trait_index = 0`, `strength = 1.0` | Second parent chosen with fitnesses multiplied by exp(−strength·\|z_i − z_first\|). Requires `Individual::traits` to be filled. |
| `ClonalMating` | — | Asexual reproduction: both haplotypes copied intact from one parent, then mutated. |
| `SexualSelfingMating` | `selfing_rate = 0.0`, `hermaphroditic = true` | Combined sexual + selfing pathway for monoecious species. |

**Signatures:**
- `operator()(const vector<Individual>&, const vector<Fitness>&, const Selection&, mt19937_64&) const → ParentPair`
- `operator()(const vector<Individual>&, const vector<Fitness>&, mt19937_64&) const → ParentPair` (uses `FitnessProportionate`)
- `prepare(const vector<Individual>&, const vector<Fitness>&, const Selection&, mt19937_64&) const` → callable `(rng) → ParentPair`

`AdvancedSimulation` calls `prepare()` once per generation and then draws every offspring's parents from the result. It is optional for custom mating systems, but without it the setup is repeated for every offspring, which makes a generation O(N²).

A custom mating system may provide only the second form, but `AdvancedSimulation` then refuses to compile with any selection policy other than `FitnessProportionate`.

### Utility functions

```cpp
void assign_sex(std::vector<Individual>& inds, std::mt19937_64& rng,
                double proportion_male = 0.5);
void assign_hermaphrodite(std::vector<Individual>& inds);
```

### MatingSystemConcept

```cpp
template <typename MS>
concept MatingSystemConcept = requires(const MS ms,
                                        const std::vector<Individual>& inds,
                                        const std::vector<Fitness>& fit,
                                        std::mt19937_64& rng) {
    { ms(inds, fit, rng) } -> std::convertible_to<ParentPair>;
};
```

### Example: sexual mating simulation

```cpp
using Pop = Population<DenseHaplotypes, DFEMutation, MultiBreakpoint, AdditiveFitness>;
Pop pop(500, 5000, mut, rec, fit, table);
pop.assign_sex(0.5, rng);  // 50% male

AdvancedSimulation<Pop, FitnessProportionate, SexualMating> sim(pop, 42);
sim.run(100);
```

---

### Continuous space

`space.hpp` uses `Individual::position`, a place on a `Landscape{width, height, torus}`: a rectangle whose edges reflect, or join if `torus` is set. `scatter(individuals, land, rng)` gives everybody a random place to begin with.

| Type | What it does |
|---|---|
| `Dispersal {land, sigma, tries, habitat, phenotype}` | Rules with `inherit()` ([section 9](#9-recombination-policies)): a newborn settles at its mother's place plus a normal step with standard deviation `sigma` in each direction |
| `NearbyMating {land, radius, sigma, selfing}` | Mating system: the selection policy picks the mother; the father is drawn among the others within `radius`, in proportion to fitness and, if `sigma` > 0, to exp(−d²/2σ²) |
| `LocalCompetition {land, radius, capacity}` | Divides fitness by 1 + neighbours / capacity |

```cpp
using Rec = WithRules<MultiBreakpoint, Dispersal>;             // or BasicChromosomeRecombination<Dispersal>
AdvancedSimulation<Pop, FitnessProportionate, NearbyMating> sim(pop, seed, {}, NearbyMating{land, 1.0});
sim.events().on_pre_selection_mut = [c](Generation, Pop& p) { compete(p, c); };
```

- **Clumps.** Mothers are drawn from the whole population and offspring settle beside them, so without competition the population gathers into clumps that wander. `LocalCompetition` is the usual cure. It also has `compute_adjustments()`, so it can be the fitness in `set_trait_selection()`.
- **No neighbour.** A mother with nobody within the radius mates with the nearest individual that can reproduce, and with herself if there is none. Sexes are not looked at.
- **Habitat choice.** With `tries` > 1 and a `habitat` function of the place, a newborn looks at that many places and takes the one whose habitat is nearest to `phenotype(mother)`, by default her first trait. It is the mother's phenotype because the newborn's own traits are computed only in the next generation.
- **Isolation by distance.** `differences_by_distance(storage, individuals, land, limits, pairs, rng)` gives the mean number of differences between two haplotypes of random pairs of individuals, by classes of the distance between them. The differences rise with the distance when dispersal is local, and do not when offspring settle anywhere.
- **Cost.** Neighbours are found with a grid of cells as wide as the radius (`detail::Neighbourhoods`), built once per generation. Mating and dispersal happen in the order of the offspring, so results do not depend on `set_threads()`.
- With demes, each deme's individuals are offered to the mating system separately; places then only matter within a deme.

## 13. Multi-Chromosome Genomes

**Header:** `chromosome.hpp`

Simulates several chromosomes that are inherited independently, including sex chromosomes and mitochondrial DNA. All chromosomes lie one after the other in the same storage.

### In a simulation

```cpp
auto genome = GenomeSpec::uniform_autosomes(22, 500, 1e-3);
genome.add_sex_chromosomes(300, 60);
genome.add_mitochondrial(50);

using Pop = Population<DenseHaplotypes, DFEMutation, ChromosomeRecombination, ChromosomeFitness>;
Pop pop(200, genome.total_sites(), DFEMutation{1e-5}, ChromosomeRecombination{genome},
        ChromosomeFitness{genome}, table);
pop.assign_sex(0.5, rng);

AdvancedSimulation<Pop, FitnessProportionate, SexualMating> sim(pop, 42);
sim.run(1000);
```

- **`ChromosomeRecombination`** is the recombination policy. It works with both storage backends and everything `AdvancedSimulation` offers. Mutations in slots without a copy, such as the Y of a female, are removed. It is `BasicChromosomeRecombination<>`; give that template a type with `transmission()` or `inherit()` ([section 9](#9-recombination-policies)), as in `BasicChromosomeRecombination<Drive>{genome, drive}`, to bias which copy of a chromosome is passed on or to pass on what is not in the genome.
- **`ChromosomeFitness{genome, additive}`** is `MultiplicativeFitness`, or `AdditiveFitness` if `additive` is true, except that an allele on a chromosome with a single copy has its full effect `s`. The standard policies would treat it as heterozygous. So do the trait models: a single copy counts as one copy.
- **Sexes.** With sex chromosomes, every individual needs a sex, and the mating system must return the mother first, as `SexualMating` and `MonogamousMating` do. Otherwise a step throws `std::invalid_argument`. An offspring has the sex of its slot, so the number of each sex stays the same while the population size does. Do not change `Individual::sex` during a run.
- **Statistics.** Slots without a copy hold the reference allele, so statistics of the whole storage are wrong for X, Y and mtDNA. Use `ChromosomeCopies(storage, genome, chromosome, individuals)`, which works with the functions of `statistics.hpp` and `ld.hpp`. Likewise, garbage collection never sees an allele as fixed if some individuals have no copy.

### ChromosomeSpec

```cpp
struct ChromosomeSpec {
    ChromosomeID    id        = 0;
    std::string     name;                 // e.g. "chr1", "chrX"
    size_t          num_sites = 0;
    ChromosomeType  type      = ChromosomeType::Autosome;
    double          recomb_rate = 1e-4;   // per-site, uniform within chromosome
    RecombinationMap recomb_map;          // optional detailed map

    RecombinationMap effective_map() const;  // returns explicit map or builds uniform
};
```

### GenomeSpec

```cpp
struct GenomeSpec {
    std::vector<ChromosomeSpec> chromosomes;

    size_t total_sites() const;
    size_t num_chromosomes() const;
    size_t chromosome_offset(size_t ci) const;  // flat offset for chromosome ci

    // Builders
    static GenomeSpec uniform_autosomes(size_t n, size_t sites_per_chrom,
                                         double recomb_rate = 1e-4);
    GenomeSpec& add_sex_chromosomes(size_t x_sites, size_t y_sites,
                                     double x_recomb = 1e-4, double y_recomb = 0.0);
    GenomeSpec& add_mitochondrial(size_t sites);
};
```

### MultiChromGenome

For hand-written generation loops: a `DenseHaplotypes` with access per chromosome.

```cpp
class MultiChromGenome {
public:
    MultiChromGenome(size_t N, const GenomeSpec& spec);

    // Per-chromosome element access
    AlleleID get(size_t haplotype, size_t chrom_idx, SiteIndex site_in_chrom) const;
    void offspring_set(size_t haplotype, size_t chrom_idx, SiteIndex site, AlleleID a);

    // Per-chromosome recombination
    void recombine_chromosome(size_t ci, size_t parent_hap0, size_t parent_hap1,
                               size_t offspring_hap, mt19937_64& rng);

    // Full meiosis with independent assortment + sex chromosome rules
    void meiosis(size_t parent_idx, size_t offspring_hap,
                 Sex parent_sex, Sex offspring_sex, bool is_maternal, mt19937_64& rng);

    // Both gametes of one offspring
    void reproduce(size_t mother_idx, size_t father_idx, size_t offspring_idx,
                   Sex offspring_sex, mt19937_64& rng);

    void swap_buffers();
    void prepare_offspring();
    DenseHaplotypes& storage();
    const GenomeSpec& spec() const;
};
```

### Sex chromosome inheritance rules

| Chromosome | From the mother (haplotype 2i) | From the father (haplotype 2i+1) |
|------------|--------------------------------|----------------------------------|
| Autosome | Recombined | Recombined |
| X | Recombined | Copied to daughters; reference in sons |
| Y | Reference | Copied to sons; reference in daughters |
| Mitochondrial | Copied | Reference |

The same holds in a `Population`. A male's X is therefore in haplotype 2i and his Y in 2i+1. Founders must follow the same layout. `meiosis()` throws `std::invalid_argument` if a gamete is put in the wrong slot, or if the genome has sex chromosomes and the sexes do not fit. For ZW species, swap the roles of the sexes.

### Example: a hand-written loop

```cpp
MultiChromGenome mcg(100, genome);  // 100 individuals
// For each offspring i:
mcg.reproduce(mother, father, i, offspring_sex, rng);
// After the last one:
mcg.swap_buffers();
```

---

## 14. Quantitative Trait Models

**Header:** `quantitative_trait.hpp`

Maps genotype → phenotype → fitness using the standard model: **P = G + E** where G is the genetic value and E is environmental noise drawn from N(0, σ²_E).

### Trait models

#### AdditiveTraitModel

```cpp
struct AdditiveTraitModel {
    double env_variance = 0.0;  // σ²_E

    // G = Σ sel_coeff across all non-ref alleles on both haplotypes
    // P = G + N(0, env_variance)
};
```

#### DominanceTraitModel

```cpp
struct DominanceTraitModel {
    double env_variance = 0.0;

    // Per-site contribution: hom ref → 0, het → h·s, hom derived → s
};
```

#### MultiTraitAdditiveModel

```cpp
struct MultiTraitAdditiveModel {
    size_t num_traits = 1;
    std::vector<double> env_variances;                  // one per trait
    std::vector<std::vector<double>> effects;           // effects[allele_id][trait]

    void set_effects(AlleleID a, std::vector<double> trait_effects);
    double get_effect(AlleleID a, size_t trait_idx) const;
    std::vector<double> genetic_values(const DenseHaplotypes&, size_t ind) const;
    std::vector<double> phenotypes(const DenseHaplotypes&, size_t ind, mt19937_64&) const;
};
```

### Trait-based fitness functions

| Function | Parameters | Formula |
|----------|-----------|---------|
| `StabilizingTraitFitness` | `trait_index=0`, `optimum=0`, `Vs=1` | w = exp(−(z−θ)²/(2Vs)) |
| `DirectionalTraitFitness` | `trait_index=0`, `beta=0.01` | w = max(1+βz, 0) |
| `CorrelationalTraitFitness` | `trait_1, trait_2, optimum_1, optimum_2, Vs, rho` | w = exp(−(d₁² + d₂² + 2ρd₁d₂)/(2Vs)), dᵢ = zᵢ − θᵢ. ρ > 0 favours deviations in *opposite* directions; keep −1 < ρ < 1 |

### Time-varying selection

```cpp
struct MovingOptimumSchedule {
    double initial_optimum = 0.0;
    double rate = 0.0;              // linear shift per generation
    double amplitude = 0.0;         // sinusoidal amplitude
    double period = 100.0;          // sinusoidal period
    double optimum_at(Generation g) const;
};
```

### Frequency-dependent fitness

```cpp
struct FrequencyDependentFitness {
    double strength = 0.1;
    size_t trait_index = 0;
    double bin_width = 0.1;
    // w_i = base * (1 + strength * (1 - freq_in_bin_i))
};
```

### TraitStatistics

```cpp
struct TraitStatistics {
    double mean, variance;       // mean phenotype, V_P
    double genetic_var;          // total genetic variance V_G
    double env_var;              // environmental variance V_E
    double broad_heritability;   // H² = V_G / V_P
    double additive_var;         // additive genetic variance V_A
    double heritability;         // h² = V_A / V_P
    double min_val, max_val;
};

// From phenotypes alone
TraitStatistics compute_trait_statistics(const std::vector<Individual>& inds,
                                          size_t trait_index,
                                          double env_variance = 0.0);

// From phenotypes and genotypes
TraitStatistics compute_trait_statistics(const std::vector<Individual>& inds,
                                          size_t trait_index, const TraitModel& model,
                                          const Storage& storage, const AlleleTable& table);

double additive_genetic_variance(const TraitModel& model, const Storage& storage,
                                 const AlleleTable& table);
```

Phenotypes alone cannot separate additive from dominance variance, so the first form estimates V_G as V_P − V_E and leaves `additive_var` and `heritability` as NaN. For purely additive traits they equal `genetic_var` and `broad_heritability`.

The second form calculates V_G and V_A from the genotypes. V_A is the variance of breeding values, from a least-squares fit at each site, so it is also right under inbreeding. It includes covariance between linked sites, and can therefore exceed V_G.

### Integration with Population

```cpp
AdditiveTraitModel model{0.1};                 // environmental variance
pop.compute_traits(model, rng);                // fills Individual::traits
auto stats = compute_trait_statistics(pop.individuals(), 0, model, pop.storage(), table);
std::cout << stats.mean << "  h2=" << stats.heritability << "\n";
```

`compute_traits()` accepts any callable `(storage, table, Individual&, rng)`; all three trait models are. Traits describe the current individuals, so compute them again after each generation that needs them, for example in `on_post_advance_mut`.

### Selection on traits

```cpp
using Pop = Population<DenseHaplotypes, DFEMutation, MultiBreakpoint, NeutralFitness>;
Pop pop(500, 2000, DFEMutation{1e-5, NormalDFE{0.0, 0.5}}, MultiBreakpoint{5.0}, {}, table);

AdvancedSimulation<Pop> sim(pop, 42);
sim.set_trait_selection(AdditiveTraitModel{0.5},                      // V_E = 0.5
                        MovingOptimumFitness{{0.0, 0.01}, 10.0});     // +0.01 per generation, Vs = 10
sim.run(1000);
```

In every generation, `set_trait_selection(model, fitness)` computes all traits and multiplies each individual's fitness by the trait fitness. Any of these work as `fitness`:

- `fitness(individuals, i)`, such as `StabilizingTraitFitness`
- `fitness(individuals, i, generation)`, such as `MovingOptimumFitness`
- an object with `compute_adjustments(individuals)`, such as `FrequencyDependentFitness`

Use `NeutralFitness` in the population: the trait models read effects from `sel_coeff`, which the other fitness policies would count a second time. After a step, `Individual::traits` still holds the values of the parents that were in the same slots; call `compute_traits()` for the current ones. The settings are not part of a checkpoint.

---

### Gene regulatory networks (`regulatory.hpp`)

`RegulatoryNetwork` is a trait model in which the phenotype develops, after Wagner's model. With n `genes`, the matrix W takes n² sites from `first_site`: entry (i, j), at site `first_site + i n + j`, is how much gene j switches gene i on or off. The value of an entry is the `sel_coeff` of the allele there, 0 for the reference allele, and an individual's matrix is the mean of its two copies. A row, the regulatory region of one gene, is a stretch of neighbouring sites, so recombination mostly keeps rows together.

Development starts from the levels `initial` (all 1 if empty) and repeats s ← f(W s), with f(x) = 2 / (1 + exp(−`steepness` x)) − 1, until no level changes by more than `tolerance`. The levels reached are the traits, one per gene, between −1 and 1. If that takes more than `steps` updates the traits are NaN, and `settled(individual)` is false.

```cpp
RegulatoryNetwork network;
network.genes = 8;
NetworkFitness fitness;
fitness.optimum = found_network(pop, network, 0.75, rng);
sim.set_trait_selection(network, fitness);
```

| Function | What it does |
|---|---|
| `network.matrix(storage, table, i)` | The matrix of individual i |
| `network.develop(matrix)` | The levels it settles at, or `std::nullopt` |
| `found_network(pop, network, density, rng)` | Draws random matrices, a share `density` of the entries not 0, until one settles; writes it into everybody as permanent alleles; returns its levels |
| `robustness(network, matrix, trials, rng)` | Share of random changes of one non-zero entry after which development settles at the same levels, within 0.1 |
| `summarize_networks(pop, network, trials, rng)` | Mean robustness of those that settle, and the share that settle |

- **Fitness.** `NetworkFitness{optimum, strength, unsettled}` is exp(−d / strength), with d the mean squared difference between levels and optimum divided by 4. Without a settled state the fitness is `unsettled`, 0 by default. With an empty optimum only settling counts.
- **Mutation.** `DFEMutation{mu, NormalDFE{0, 1}}` puts a new random number in an entry. Entries that are 0 can mutate as well, so networks become denser than in Wagner's model, where only existing connections change.
- **What emerges.** One change can alter several traits, and what it does depends on the rest of the matrix; `test_regulatory` has a small example of each. In a population of 300 with eight genes, robustness rises from about 0.55 to 0.85 in 300 generations of selection towards the founder's phenotype, and also, less, under selection for settling alone. Without selection it does not rise and most networks stop settling.
- `additive_genetic_variance()` does not apply: the model has no `site_value()`, because effects are not per site.
- Cost: n² reads and up to `steps` × n² multiplications per individual and generation, on one thread.

## 15. Variable Mutation Rate Maps

**Header:** `mutation_rate_map.hpp`

### MutationRateMap

Piecewise-constant per-site mutation rates, analogous to `RecombinationMap`.

```cpp
struct MutationRateMap {
    std::vector<SiteIndex> endpoints;
    std::vector<double> rates;

    static MutationRateMap uniform(size_t L, double mu);
    double total_rate() const;
    double rate_at(SiteIndex site) const;
    std::vector<double> cumulative_weights() const;
};
```

### MutationTypeMap

Map genomic regions to mutation types and region-specific DFEs.

```cpp
enum class MutationTypeTag : uint8_t {
    Neutral = 0, Coding = 1, Regulatory = 2, Intergenic = 3, Custom = 4
};

struct MutationTypeRegion {
    SiteIndex start, end;
    MutationTypeTag tag;
    DFEVariant dfe;
    double dominance_h = 0.5;
};

struct MutationTypeMap {
    std::vector<MutationTypeRegion> regions;
    void add_region(SiteIndex start, SiteIndex end, MutationTypeTag tag,
                    DFEVariant dfe, double h = 0.5);
    const MutationTypeRegion* region_at(SiteIndex site) const;
};
```

### Example: exon/intron structure

```cpp
MutationRateMap rate_map;
rate_map.endpoints = {0, 500, 1000, 2000};
rate_map.rates     = {1e-5, 5e-5, 1e-5};  // higher rate in middle region

MutationTypeMap type_map;
type_map.add_region(0, 500, MutationTypeTag::Intergenic,
                    FixedDFE{0.0});                          // neutral
type_map.add_region(500, 1000, MutationTypeTag::Coding,
                    GammaDFE{-0.01, 0.3}, 0.3);             // deleterious, partially recessive
type_map.add_region(1000, 2000, MutationTypeTag::Regulatory,
                    NormalDFE{0.0, 0.001}, 0.5);            // weak effects

RegionalDFEMutation mut{rate_map, type_map};
```

---

## 16. Population Container

**Header:** `population.hpp`

`Population` is the central class that owns the storage, policies, and per-individual metadata.

```cpp
template <typename Storage,
          typename MutationPolicy,
          typename RecombPolicy,
          typename FitnessPolicy>
class Population {
public:
    Population(size_t N, size_t L,
               MutationPolicy mut, RecombPolicy rec, FitnessPolicy fit,
               AlleleTable& table);

    // Accessors
    size_t size() const;
    Storage&       storage();
    const Storage& storage() const;
    AlleleTable&       alleles();
    const AlleleTable& alleles() const;
    const std::vector<Fitness>& fitness() const;
    std::vector<Individual>&       individuals();
    const std::vector<Individual>& individuals() const;
    const MutationPolicy& mutation_policy() const;
    const RecombPolicy&   recomb_policy() const;
    const FitnessPolicy&  fitness_policy() const;

    // Lifecycle (called by Simulation)
    void compute_fitness();                          // fills fitness_cache_
    size_t select_parent(mt19937_64& rng) const;     // fitness-proportionate
    void recombine(size_t parent_ind, size_t offspring_hap, mt19937_64& rng);
    void clone(size_t parent_ind, size_t offspring_ind);  // exact diploid copy
    void inherit(size_t child, size_t mother, size_t father, mt19937_64& rng);  // the policy's inherit(), if any
    void mutate(Generation gen, mt19937_64& rng);
    void set_fitness(std::vector<Fitness> fitness);  // replaces the computed values
    size_t offspring_size() const;                   // size() unless changed
    void set_offspring_size(size_t new_N, mt19937_64& rng);
    void set_offspring_records(std::vector<Individual> records);  // one offspring per record, possibly none
    void die_out();                                  // no offspring: empty from now on
    bool extinct() const;                            // size() == 0
    void advance();                                  // swap_buffers()
    void prepare_offspring_buffer();                 // clears back buffer (sparse only)

    // Statistics
    double mean_fitness() const;
    size_t segregating_sites() const;

    // Quantitative traits
    template <typename TraitModel>
    void compute_traits(const TraitModel& model, mt19937_64& rng);

    // Sex assignment
    void assign_sex(double proportion_male, mt19937_64& rng);
};
```

### Typical usage

```cpp
AlleleTable table;
BernoulliInfiniteAlleles mut{1e-5};
SingleCrossover          rec;
NeutralFitness           fit;

using Pop = Population<DenseHaplotypes, decltype(mut), decltype(rec), decltype(fit)>;
Pop pop(1000, 10000, mut, rec, fit, table);
```

---

## 17. Simulation Drivers

**Header:** `simulation.hpp`

### Basic driver: `Simulation<PopType>`

Lightweight WF loop with a per-generation callback.

```cpp
template <typename PopType>
class Simulation {
public:
    Simulation(PopType& population, uint64_t seed);
    void run(Generation num_generations,
             GenerationCallback<PopType> callback = nullptr);
    void step(Generation g);
    Generation generation() const;
    bool extinct() const;            // nobody is left; run() stops there
};
```

**Generation loop:**
1. `compute_fitness()`
2. For each offspring: select 2 parents via `discrete_distribution`, `recombine()` each
3. `mutate()`
4. `advance()` (swap buffers)

### Advanced driver: `AdvancedSimulation<PopType, SelectionPolicy, MatingSystem>`

Full-featured driver integrating all subsystems.

```cpp
template <typename PopType,
          typename SelectionPolicy = FitnessProportionate,
          typename MatingSystem    = RandomMating>
class AdvancedSimulation {
public:
    AdvancedSimulation(PopType& pop, uint64_t seed,
                        SelectionPolicy sel = {}, MatingSystem mate = {});

    // Fluent configuration
    auto& set_events(SimulationEvents<PopType> ev);
    auto& set_demographics(DemographicSchedule sched);
    auto& set_dynamics(PopulationDynamics dynamics);      // size follows from fitness
    auto& clear_dynamics();
    auto& set_trait_selection(TraitModel model, TraitFitness fitness);
    auto& set_migration(MigrationMatrix matrix);          // demes from Individual::deme
    auto& set_migration(const DemeAssignment& demes, MigrationMatrix matrix);
    auto& enable_ancestry(bool flag = true);
    auto& enable_tree_sequence(bool flag = true, size_t min_edges = 100000);
    auto& set_gc_interval(Generation interval);
    auto& set_threads(size_t threads);                    // several cores: see section 30

    void run(Generation num_generations);
    void step(Generation g);
    bool extinct() const;            // nobody is left; run() stops there

    Generation generation() const;
    SelectionPolicy& selection_policy();
    MatingSystem& mating_system();
    mt19937_64& rng();
    double fitness_offset() const;   // informational, do not add to fitness
    size_t lost_count() const;       // lost alleles freed by GC
    const std::vector<Substitution>& substitutions() const;
    AncestryTracker* ancestry();
    const TreeSequence& tree_sequence();
    SimulationEvents<PopType>& events();
};
```

**Generation loop (advanced):**
1. `on_generation_start` hook
2. `compute_fitness()`, then selection on traits if set → `on_post_fitness`
3. `on_pre_selection_mut` (mutable hook), then the demographic schedule or the dynamics set the offspring count
4. With demes, draw each offspring's source deme. If there are no offspring, or nobody can be a parent, the population is extinct and the step ends here. For each offspring: mating system → `ParentPair` → `recombine()` each, or `clone()` if clonal → `inherit()`
5. `on_post_recombination`
6. `mutate()` → `on_post_mutation`
7. `advance()` (swap buffers)
8. GC sweep (if interval hit)
9. `on_post_advance_mut` (mutable hook)
10. `on_generation_end`
11. `should_stop` check

---

### Overlapping generations

`AdvancedSimulation::set_survival(Survival, seed)` (`life_history.hpp`) lets individuals live on from one step to the next. Without it, the model is Wright–Fisher: everybody is replaced.

| Member of `Survival` | Meaning |
|---|---|
| `rate` | Chance to live on into the next step, for everybody |
| `max_age` | Nobody lives on at this age or beyond |
| `chance(individual, fitness)` | The chance for one individual, in place of `rate`; it sees the age in the record |
| `fecundity(individual)` | Multiplies the fitness with which parents are chosen, such as 0 for the young |

What a step does with it:

1. After fitness and the hooks `on_post_fitness` and `on_pre_selection_mut`, every individual gets its chance to live on, and fitness is multiplied by fecundity.
2. Who lives on is drawn with random numbers of their own, which follow from the seed given to `set_survival()` and the generation. The simulation's other random numbers are untouched, so a rate of 0 gives the results without survival, bit for bit, and a run continued from a checkpoint goes on as it would have (call `set_survival()` again after `restore()`: it is not in the checkpoint; ages are).
3. A survivor keeps its slot: genome and record are copied to the same place in the next generation, with `age` one higher. It does not keep it if the population shrinks below its slot or the slot now belongs to another deme; it is then replaced like the others.
4. All other slots are newborns with `age` 0, made as always; their parents are drawn from everybody alive, survivors or not.
5. Mutation passes over the survivors.

Ancestry tracking records a survivor as its own two parents, and a tree sequence follows its genome through: both stay valid.

If fecundity leaves nobody who can be a parent, the survivors alone are the next generation, which is then smaller; if nobody survives either, the population is extinct.

For a constant `rate` s without `max_age`:

| Function | Value |
|---|---|
| `mean_age(s)` | s / (1 − s) |
| `generation_time(s)` | 1 / (1 − s) steps |
| `overlap_effective_size(N, s)` | N / (1 − s²): the Wright–Fisher size that drifts as fast per step. Per generation that is N / (1 + s). |
| `overlap_diversity(N, mu, s)` | 4 N mu / (1 + s), with `mu` per site and birth |

`draw_ages(individuals, s, rng)` gives a starting population the ages it would have after a long time; otherwise all start at 0. `mean_age(individuals)` measures them.

What it does not do: population size comes from the demographic schedule, not from births and deaths; survivors do not migrate; and selection policies see the fitness times fecundity of everybody, so truncation and tournaments work on that.

## 18. Event / Hook System

**Header:** `events.hpp`

The hook system provides fine-grained callbacks at every phase of the generation loop. All callbacks are `std::function` and nullable (zero overhead when not set).

```cpp
template <typename PopType>
struct SimulationEvents {
    // Read-only hooks
    std::function<void(Generation, const PopType&)> on_generation_start;
    std::function<void(Generation, const PopType&)> on_post_fitness;
    std::function<void(Generation, const PopType&)> on_post_recombination;
    std::function<void(Generation, const PopType&)> on_post_mutation;
    std::function<void(Generation, const PopType&)> on_generation_end;

    // Mutable hooks (can modify population)
    std::function<void(Generation, PopType&)> on_pre_selection_mut;
    std::function<void(Generation, PopType&)> on_post_advance_mut;

    // Early-stop predicate
    std::function<bool(Generation, const PopType&)> should_stop;

    bool empty() const;
};
```

### Two populations together: host and parasite

`Coevolution<HostSim, ParasiteSim>` in `coevolution.hpp` takes two `AdvancedSimulation`s, each with a population, allele table, policies and seed of its own, and an `Interaction`:

```cpp
Interaction how;
how.kind = Interaction::Kind::MatchingAllele;        // or GeneForGene
how.host_sites = {0};                                // the sites of the interaction in the hosts
how.parasite_sites = {0};                            // and in the parasites, in the same order
how.virulence = 0.5;  how.benefit = 0.5;
Coevolution both(host_sim, parasite_sim, how);
both.run(400, [](Generation g, const HostPop& hosts, const ParasitePop& parasites) { /* ... */ });
```

- **A generation.** `step()` counts the types of haplotype at the interaction sites in both populations, and then runs one generation of each with the other as it was counted, so neither goes first. `parasite_generations` (1 by default) is the number of parasite generations for each of the hosts.
- **Coupling.** The constructor adds to the `on_pre_selection_mut` hook of both simulations, keeping what was there: the fitness of a host is multiplied by 1 − `virulence` × (share of the parasites that infect it), that of a parasite by 1 − `benefit` × (share of the hosts it fails to infect). This is on top of the fitness policy and any trait selection. Run on its own, a simulation is not coupled.
- **Who infects whom.** Hosts and parasites are diploid here; the chance of infection between two individuals is the share of the four pairs of one haplotype of each in which `how.infects(host type, parasite type)`. With matching alleles that needs the same allele at every site. With gene for gene, infection fails if at any site the host haplotype has a non-reference allele (resistance) and the parasite's has the reference (no virulence).
- **Alleles are compared by their numbers**, so both tables must number them alike: `new_allele()` in the same order in both, or `BernoulliFiniteAlleles`, whose alleles are 0 to K − 1.
- **Gene for gene needs costs**: give the resistance and virulence alleles a negative `sel_coeff` and use a fitness policy that reads it, such as `MultiplicativeFitness`. Resistance then spreads, virulence follows, and resistance is partly given up again.
- **Expectation.** `matching_allele_after(state, virulence, benefit)` gives the frequencies a generation later for one site with two alleles, with genotypes in Hardy–Weinberg proportions. `both.infection_rate()` is the chance that a random parasite infects a random host.
- **What to expect.** Cycles in both, the parasites some generations behind the hosts; a rare host type that no parasite matches takes over within tens of generations. The cycles of this model grow until an allele is lost and mutation brings it back, so averaged over time the diversity at the interaction site was no higher than without coupling in the runs tried, with one or five parasite generations per host generation.
- Each simulation uses its own threads (`set_threads()`); the two are run one after the other.

### DataRecorder

Pre-built listener that accumulates per-generation measurements.

```cpp
template <typename PopType>
struct DataRecorder {
    bool track_mean_fitness = true;
    bool track_segregating_sites = true;
    Generation sample_interval = 1;

    std::vector<Generation> generations;
    std::vector<double>     mean_fitness;
    std::vector<size_t>     segregating_sites;

    auto as_callback();   // returns a function for on_generation_end
    void clear();
};
```

### Example: custom hooks

```cpp
SimulationEvents<Pop> events;

events.on_generation_end = [](Generation g, const Pop& p) {
    if ((g + 1) % 10 == 0)
        std::cout << "gen " << g + 1 << "  w=" << p.mean_fitness() << "\n";
};

events.should_stop = [](Generation g, const Pop& p) {
    return p.segregating_sites() == 0;  // stop when monomorphic
};

// Mutable hook: inject migrants every 50 generations
events.on_post_advance_mut = [&](Generation g, Pop& p) {
    if ((g + 1) % 50 == 0) inject_migrants(p);
};

sim.set_events(std::move(events));
```

---

## 19. Demographics

**Header:** `demographics.hpp`

Models time-varying population size.

### Event types

| Type | Fields | Description |
|------|--------|-------------|
| `SizeChangeEvent` | `when`, `new_N` | Instantaneous size change at generation `when` |
| `ExponentialGrowthEvent` | `when`, `rate`, `base_N` | N(t) = base·exp(rate·(t−when)), rounded. `base_N=0` uses the size reached by then. |

`add_bottleneck()` is shorthand for two size changes: to `bottleneck_N` at `when`, and to `restore_N` at `when + duration`.

### DemographicSchedule

```cpp
class DemographicSchedule {
public:
    void add_size_change(Generation when, size_t new_N);
    void add_exponential_growth(Generation when, double rate, size_t base_N = 0);
    void add_bottleneck(Generation when, size_t bottleneck_N,
                        Generation duration, size_t restore_N);
    size_t size_at(Generation gen, size_t initial_N) const;
    bool empty() const;
};
```

Events are kept sorted by `when`, and each one holds until the next; of two events in the same generation, the one added last wins. Growth is unlimited, so end a growth phase with a size change.

`size_at()` returns the size at `gen` for a population that had `initial_N` individuals before the first event (at least 1). It can be called for any generation in any order; `initial_N` is always the starting size, never the previous result.

### How a size change is applied

`AdvancedSimulation` evaluates the schedule in each step `g`. The current parents, however many there are, produce `size_at(g)` offspring; genotypes are never copied or dropped separately. `pop.size()` changes when the offspring replace the parents, so `on_generation_end(g)` sees the new size.

- **Per-individual records** (sex, deme, position, …) stay with their slots: shrinking keeps a random subset and growing copies random ones. Both sexes are kept when N ≥ 2. A recombination policy with `inherit()` ([section 9](#9-recombination-policies)) then changes the record of each newborn.
- **`DemeAssignment` objects** are not resized. Make a new one from `pop.individuals()`.
- **Without a schedule**, call `pop.set_offspring_size(n, rng)` from `on_pre_selection_mut`.
- **Custom storage backends** must satisfy `ResizableOffspringStorage`; otherwise a size change throws `std::logic_error`.

### Size that follows from fitness

A schedule sets the size whatever the individuals are like: fitness only decides who the parents are. `PopulationDynamics` makes fitness absolute instead, as an alternative to a schedule:

```cpp
struct PopulationDynamics {
    size_t   capacity   = 1000;   // K: the most individuals there can be
    double   growth     = 2.0;    // offspring per individual of fitness 1, uncrowded
    Crowding crowding   = Crowding::BevertonHolt;   // or Crowding::Ceiling
    bool     hard       = true;   // hard selection; false: soft
    bool     stochastic = true;   // Poisson number of offspring; false: the expected number

    double expected_size(const std::vector<Fitness>& fitnesses) const;
    size_t next_size(const std::vector<Fitness>& fitnesses, mt19937_64& rng) const;
};

sim.set_dynamics({.capacity = 1000, .growth = 2.0});
```

In each step, n individuals of mean fitness w̄ leave on average

| Crowding | Offspring | Long-term size |
|----------|-----------|----------------|
| `Ceiling` | n × growth × w̄, at most K | K, if growth × w̄ > 1 |
| `BevertonHolt` | n × growth × w̄ / (1 + n (growth − 1) / K), at most K | K (growth × w̄ − 1) / (growth − 1) |

- **Hard selection** (the default): a load lowers the size, and a population with growth × w̄ < 1 shrinks until nobody is left. Harmful mutations that accumulate then end in a mutational meltdown rather than in ever lower relative fitness.
- **Soft selection** (`hard = false`): w̄ counts as 1, so the size depends on crowding alone.
- The fitness used is what selection uses: the fitness policy's, times the trait fitness of `set_trait_selection()`.
- Who the parents are is decided as always, by the selection policy and the mating system.
- `set_dynamics()` and `set_demographics()` replace each other; `clear_dynamics()` returns to a constant size.
- With demes, see [section 20](#20-migration--demes).

### Extinction

A population is extinct when a generation has no offspring: because its size reached 0 under `set_dynamics()`, or because nobody could reproduce — no individual with positive fitness, or no mate. That is a state, not an error:

```cpp
sim.run(10000);
if (sim.extinct()) std::cout << "extinct in generation " << sim.generation() << "\n";
```

- The step in which it happens counts as a generation. `pop.size()` is 0 afterwards, and `run()` returns without doing more.
- The rest of that step is left out, including mutation, GC and the hooks after the choice of parents.
- `Simulation` does the same when no individual has positive fitness.
- An extinct population stays extinct. To go on, give it individuals with `pop.restore()`.
- Selection policies and mating systems still throw `ExtinctionError` when called directly: they have nowhere else to report it.

### Example: bottleneck + recovery

```cpp
DemographicSchedule sched;
sched.add_bottleneck(50, /*bottleneck*/20, /*duration*/10, /*restore*/500);
sched.add_exponential_growth(100, /*rate*/0.05);
sched.add_size_change(130, 2000);   // stop growing

sim.set_demographics(std::move(sched));
```

---

## 20. Migration & Demes

**Header:** `migration.hpp`

### DemeAssignment

```cpp
class DemeAssignment {
public:
    DemeAssignment(size_t N, size_t num_demes);       // equal-size demes
    DemeAssignment(std::vector<DemeID> assignments);  // explicit
    DemeAssignment(const std::vector<Individual>& individuals,
                   size_t num_demes = 0);             // from Individual::deme

    DemeID deme_of(size_t individual) const;
    size_t num_demes() const;
    const std::vector<size_t>& individuals_in(DemeID d) const;
    size_t deme_size(DemeID d) const;
    size_t total_size() const;
    void set_deme(size_t individual, DemeID new_deme);
    void rebuild_index();
};
```

### MigrationMatrix

```cpp
class MigrationMatrix {
public:
    MigrationMatrix(size_t num_demes);           // identity (no migration)
    static MigrationMatrix island_model(size_t num_demes, double m);
    static MigrationMatrix stepping_stone(size_t num_demes, double m);

    void set(DemeID target, DemeID source, double prob);
    double get(DemeID target, DemeID source) const;
    DemeID sample_source_deme(DemeID target, mt19937_64& rng) const;
    bool is_valid(double tol = 1e-6) const;      // no negatives, rows sum to ~1
};
```

M[i][j] is the probability that an offspring in deme i comes from parents in deme j. `island_model()` sets M[i][i] = 1−m and M[i][j] = m/(D−1). `stepping_stone()` connects neighbours in a line, with m/2 in each direction.

### Simulating demes

```cpp
pop.assign_sex(0.5, rng);
AdvancedSimulation<Pop, FitnessProportionate, SexualMating> sim(pop, 42);
sim.set_migration(DemeAssignment(pop.size(), 3),
                  MigrationMatrix::island_model(3, 0.05));
sim.run(500);

DemeAssignment demes(pop.individuals());      // also right after size changes
double gst = nei_gst(pop.storage(), demes);
```

`set_migration()` works with every mating system and selection policy. For each offspring, the source deme is drawn from the matrix, and then both parents within that deme. Parents are therefore only compared with others in their deme, and a deme's size does not depend on its fitness (soft selection).

- **Demes** are stored in `Individual::deme` and belong to slots, like sex. To use demes of unequal size, pass an explicit `DemeAssignment`, or set `Individual::deme` and call `set_migration(matrix)`.
- **Size changes** keep a random subset of slots or copy random ones, so deme sizes change in proportion on average. A deme that has become empty sends no migrants, and the others take its share.
- **Extinction:** a deme where nobody can reproduce, for example because it has no males, sends no offspring anywhere, like an empty one. A deme that receives offspring from no other is empty from then on, and the population is smaller by its slots. See [Extinction](#extinction).
- **Hard selection:** with `set_dynamics()` ([section 19](#19-demographics)) every deme has the capacity and regulates its own size from the fitness of the individuals that live there, so a deme of lower fitness is smaller. Its offspring still come from the demes the matrix says. An empty deme stays empty: it is not colonised again.
- **Checkpoints** store the demes but not the matrix. Call `set_migration(matrix)` before `resume_checkpoint()`.

The basic `Simulation` driver ignores demes. The web app has its own version (`LiveMating`), whose migration rate can change while running.

---

## 21. Statistics

**Header:** `statistics.hpp`

### SummaryStats

```cpp
struct SummaryStats {
    size_t num_haplotypes;
    size_t num_sites;
    size_t segregating_sites;
    double pi;                  // nucleotide diversity
    double theta_w;             // Watterson's theta
    double tajimas_d;           // Tajima's D
    double mean_heterozygosity;
    std::vector<size_t> sfs;    // site frequency spectrum
};
```

S, π, θ_W, Tajima's D and heterozygosity compare alleles with each other. They are correct at sites with several alleles and at sites where a mutation has replaced the reference. The **SFS** instead counts copies that differ from the *original* reference: once a mutation has fixed at a site, later variation there falls in `sfs[2N]`. In long runs the SFS therefore misses variable sites, unless GC resets fixed neutral mutations. Statistics derived from the SFS (`compute_pi_from_sfs`, `segregating_sites_from_sfs`) share this limit.

### Functions

| Function | Description |
|----------|-------------|
| `compute_sfs_dense(storage)` | Unfolded SFS. sfs[k] = sites with k non-ref copies. |
| `compute_sfs_sparse(storage)` | Same, for SparseVariants |
| `fold_sfs(sfs)` | Minor allele frequency spectrum |
| `compute_pi_dense/sparse(storage)` | Nucleotide diversity: mean differences between two haplotypes |
| `compute_pi_from_sfs(sfs)` | Same, from the SFS (see the limit above) |
| `compute_theta_w(S, n)` | Watterson's θ = S / a₁ |
| `compute_tajimas_d(pi, theta_w, S, n)` | Full Tajima 1989 formula |
| `site_heterozygosity_dense/sparse(storage, site)` | 1 − Σp² at site |
| `mean_heterozygosity_dense/sparse(storage)` | Mean H across all sites |
| `compute_summary_dense/sparse(storage)` | All-in-one → `SummaryStats` |
| `print_sfs(sfs, max_k)` | Print non-zero SFS bins to stdout |

### Generic versions (concept-constrained)

```cpp
template <HaplotypeSample Storage>
auto compute_sfs(const Storage& s) → vector<size_t>;

template <HaplotypeSample Storage>
double compute_pi(const Storage& s);

template <HaplotypeSample Storage>
auto compute_summary(const Storage& s) → SummaryStats;
```

These auto-dispatch to the optimised Dense or Sparse implementation at compile time.

---

## 22. Linkage Disequilibrium

**Header:** `ld.hpp`

### Types

```cpp
struct PairwiseLD { SiteIndex site_i, site_j; double D, D_prime, r_sq; };
struct LDDecayPoint { size_t distance; double mean_r_sq; size_t n_pairs; };
```

### Functions

| Function | Description |
|----------|-------------|
| `compute_ld<S>(storage, i, j)` | D, D′, r² between two sites |
| `compute_ld_decay<S>(storage, bin_size, start, end, max_pairs)` | Mean r² between variable sites vs distance, binned. Above `max_pairs`, pairs are sampled evenly along the genome |
| `compute_ld_matrix<S>(storage, start, end)` | All pairwise r² in [start, end), upper triangle |

Each site is treated as biallelic: reference vs any other allele, or most common vs any other where the reference has been lost.

`compute_ld` auto-dispatches to a `hap_ptr`-based fast path for Dense storage.

---

## 23. Population Differentiation (Fst)

**Header:** `fst.hpp`

All functions require `ElementAccessStorage`.

| Function | Description |
|----------|-------------|
| `nei_gst_site<S>(storage, site, demes)` | Nei's Gst = 1 − H_s/H_t per site |
| `nei_gst<S>(storage, demes)` | Genome-wide Gst = 1 − ΣH_s/ΣH_t |
| `hudson_fst_site<S>(storage, site, deme_a, deme_b)` | Hudson's Fst per site; different derived alleles count as different |
| `hudson_fst<S>(storage, deme_a, deme_b)` | Genome-wide ratio-of-averages |
| `pairwise_fst_matrix<S>(storage, demes)` | D×D symmetric matrix |
| `individual_fis<S>(storage, individual)` | 1 − H_o/H_e for one individual, with H_e from population allele frequencies |
| `mean_fis<S>(storage)` | Mean over all individuals: ≈ 0 under random mating, 1 if fully inbred |

---

## 24. Garbage Collection

**Header:** `gc.hpp`

Scans the storage for alleles that have either been **fixed** (all haplotypes carry the same non-ref allele) or **lost** (present in no haplotype).

- **Lost** alleles are counted and their `AlleleTable` slots are freed for reuse.
- **Fixed** alleles are recorded once as substitutions and keep their table entry. Neutral ones are reset to reference. Those with `sel_coeff != 0` stay in the genotypes, because removing them would change fitness and trait values.

Only alleles from `new_mutation()` are freed or reset. With the built-in fitness and trait models, GC does not change simulation results. `fitness_offset` is informational: do not add it to fitness.

Sweep after `advance()`, not between mutation and `advance()`.

### Types

```cpp
struct Substitution { AlleleID allele_id; SiteIndex site; Generation fixation_gen; };
struct GCResult    { size_t lost_count; size_t fixed_count;
                     double fitness_offset; std::vector<Substitution> substitutions;
                     bool lost_checked; };
```

### Functions

```cpp
GCResult gc_sweep_dense(DenseHaplotypes& s, AlleleTable& t, Generation g);
GCResult gc_sweep_sparse(SparseVariants& s, AlleleTable& t, Generation g);

// Generic (concept-constrained):
template <ElementAccessStorage S>
GCResult gc_sweep(S& s, AlleleTable& t, Generation g);

// All storages that share one table:
template <ElementAccessStorage S>
GCResult gc_sweep_shared(const std::vector<S*>& storages, AlleleTable& t, Generation g);
```

**Shared tables**: if several `Population`s use one `AlleleTable`, `gc_sweep()` (and `set_gc_interval()`) handles fixations but frees nothing and sets `lost_checked = false`. Call `gc_sweep_shared()` with every storage instead. Storages used without a `Population` are not detected, so pass those to `gc_sweep_shared()` too.

**Integration with AdvancedSimulation**: Enable via `sim.set_gc_interval(20)`. The driver accumulates `fitness_offset()` and `substitutions()`.

---

## 25. Ancestry Tracking

**Header:** `ancestry.hpp`

Records a pedigree (parent–offspring relationship) for every individual born. Opt-in via `sim.enable_ancestry()`.

### Types

```cpp
struct IndividualID   { Generation gen; size_t index; };
struct BirthRecord    { IndividualID offspring, parent0, parent1;
                        std::vector<SiteIndex> breakpoints0, breakpoints1; };
```

### AncestryTracker API

```cpp
class AncestryTracker {
public:
    AncestryTracker(size_t reserve_hint = 0);

    void begin_generation(Generation g);
    void record_birth(size_t offspring_idx, size_t parent0_idx,
                      size_t parent1_idx,
                      std::vector<SiteIndex> bp0 = {}, std::vector<SiteIndex> bp1 = {});

    const std::vector<BirthRecord>& records() const;
    std::vector<const BirthRecord*> offspring_of_generation(Generation g) const;
    std::optional<BirthRecord> find(IndividualID id) const;
    std::vector<IndividualID> trace_lineage(IndividualID start,
                                             size_t max_depth = 100) const;
    size_t effective_breeders(Generation offspring_gen) const;
    void prune_before(Generation keep_from);
    void clear();
    size_t size() const;
};
```

- `offspring_of_generation()` returns pointers into the tracker, valid until the next birth is recorded.
- `trace_lineage()` follows `parent0`, the mother where there are sexes.
- `effective_breeders()` counts the distinct parents of a generation. It is not the effective population size Ne.
- `AdvancedSimulation` records the parents but not the breakpoints, so the breakpoint lists are empty unless you call `record_birth()` yourself.

**Memory**: O(N·G) for full pedigree. Use `prune_before()` to manage memory in long runs.

### Tree sequences

**Header:** `tree_sequence.hpp`

Records which stretch of every genome was inherited from which parental haplotype, and all mutations, as a [tskit](https://tskit.dev) tree sequence. Unlike the pedigree, it keeps only what matters for the individuals alive now, so memory stays small in long runs.

```cpp
sim.enable_tree_sequence();                        // from the next generation on
sim.run(10000);
const TreeSequence& ts = sim.tree_sequence();      // simplified; valid until the next generation
write_trees("out.trees", ts);
```

```cpp
struct TreeSequence {
    struct Node     { Generation birth; DemeID deme; bool founder; };
    struct Edge     { SiteIndex left, right; NodeID parent, child; };      // sites [left, right)
    struct Mutation { SiteIndex site; NodeID node; AlleleID allele;
                      Generation birth; double sel_coeff, dominance_h; };
    size_t num_sites;
    std::vector<Node> nodes;  std::vector<Edge> edges;  std::vector<Mutation> mutations;
    std::vector<Sex>  sexes;                       // of the individuals alive now
    size_t num_samples() const, first_sample() const;
    void simplify();
};
```

**In the file**

- Node `h` is haplotype `h` of the population, so individual `i` has nodes `2i` and `2i+1`.
- Time is in generations before the present, and positions are site indices over the whole genome, also with several chromosomes.
- Alleles are AlleleIDs, with `"0"` for the reference. The metadata of a mutation holds `s` and `h`, that of an individual its sex. Demes are populations.
- Chromosomes that an individual has no copy of are missing data.
- The founders are kept, so that `msprime.sim_ancestry(initial_state=ts, ...)` can add the ancestry before the start. Alleles they already carried are mutations at the founders' own time. Use `ts.simplify()` to drop founders that are not common ancestors.

**Good to know**

- Recording uses no random numbers, so results stay the same.
- Genotypes changed by hooks, or between two calls of `run()`, are recorded as mutations.
- Garbage collection replaces fixed neutral alleles by the reference. In the tree sequence they remain as fixed mutations.
- It makes runs about 30% slower with `DenseHaplotypes`, which notes the rows that are written to. Mutation policies should therefore call `offspring_hap_ptr()` only for haplotypes that mutate, as the built-in ones do.
- Do not replace the genotypes of a population while recording, e.g. with `Population::restore()`: the next step throws `std::logic_error`.
- It is not part of checkpoints: after `resume_checkpoint()` recording starts afresh.
- A custom recombination policy needs `breakpoints()` (see [section 9](#9-recombination-policies)).
- `tests/check_trees.py` checks the files with tskit and msprime, also in CI.

---

## 26. Serialization / Checkpointing

**Header:** `serialization.hpp`

Binary checkpoint / restore for simulation state. In version 1 checkpoints all alleles are treated as permanent. Architecture-specific format (not portable across platforms).

### Checkpoint format

```
[CheckpointHeader: magic(4) version(4) gen(8) backend(4)]
[AlleleTable: count(8) + entries×(gen + sel_coeff + dominance + label + state)
              + free ID list + retained fixations]
[Storage data: Dense(row-by-row) or Sparse(length-prefixed variant list)]
[RNG state: mt19937_64 << operator, newline]
[Individual records: count(8) + entries×(sex + age + position + deme + traits + info)]
[Initial population size for the demographic schedule (8)]
```

Versions 1 and 2, which lack the last two parts, still load. Loading throws `std::runtime_error` if the file is truncated or inconsistent, and then leaves the simulation and allele table unchanged.

### Functions

```cpp
// Save and continue a whole simulation (either driver)
void save_checkpoint(const std::string& path, const Sim& sim);
void resume_checkpoint(const std::string& path, Sim& sim);

// Save
void save_checkpoint(const std::string& path, Generation gen,
                     const DenseHaplotypes& storage,
                     const AlleleTable& table, const mt19937_64& rng);
void save_checkpoint(const std::string& path, Generation gen,
                     const SparseVariants& storage,
                     const AlleleTable& table, const mt19937_64& rng);

// Inspect
CheckpointHeader read_checkpoint_header(const std::string& path);

// Load
struct DenseCheckpoint  { Generation gen; DenseHaplotypes storage; mt19937_64 rng; };
struct SparseCheckpoint { Generation gen; SparseVariants  storage; mt19937_64 rng; };

DenseCheckpoint  load_checkpoint_dense(const std::string& path, AlleleTable& table);
SparseCheckpoint load_checkpoint_sparse(const std::string& path, AlleleTable& table);
```

### Example: checkpoint every 100 generations

```cpp
for (int k = 0; k < 10; ++k) {
    sim.run(100);
    save_checkpoint("sim_gen" + std::to_string(sim.generation()) + ".ckpt", sim);
}

// Later: build `pop` and `sim` with the same policies, schedule and hooks, then
resume_checkpoint("sim_gen500.ckpt", sim);
sim.run(500);                    // identical to the uninterrupted run
```

Policies, schedules and hooks are not stored. Ancestry records and GC totals start afresh.

---

## 27. Output Formats

**Header:** `output_formats.hpp`

Export simulation data in standard formats for downstream analysis with external tools.

### VCF (Variant Call Format v4.2)

```cpp
struct VCFOptions {
    std::string contig_name = "chr1";
    std::string source      = "gensim";
    bool        phased      = true;
    size_t      ploidy      = 2;
    GenomeSpec  genome;                    // chromosomes, instead of contig_name
    std::vector<Individual> individuals;   // their sexes say who has which copies
};

void write_vcf(std::ostream& out, const DenseHaplotypes& storage,
               const AlleleTable& table, const VCFOptions& opts = {},
               const std::vector<std::string>& sample_names = {});
bool write_vcf_file(const std::string& filename, ...);
```

Only sites with a non-reference allele are written; multi-allelic sites are supported.

The simulator has no nucleotides, so the **bases are placeholders**: REF is always `A`, and the alleles at a site are `T`, `C` and `G` in order of appearance. Any further ones are symbolic, such as `<A17>`. `INFO/AID` gives the `AlleleID` of each ALT allele, and `INFO/LABEL` its label if it has one. `INFO/S` and `INFO/DOM` hold selection and dominance coefficients at sites where any allele is not neutral.

### Hudson's ms format

```cpp
void write_ms(std::ostream& out, const DenseHaplotypes& storage,
              const std::string& command_line = "gensim");
bool write_ms_file(const std::string& filename, ...);
```

For programs that read the output of **ms**. Writes the sites where some haplotypes carry the reference (0) and others do not (1), with positions as site / L.

### PLINK PED/MAP

```cpp
void write_ped(std::ostream& out, const DenseHaplotypes& storage,
               const std::vector<Individual>& inds = {},
               const std::string& family_id = "FAM1", const GenomeSpec& genome = {});
void write_map(std::ostream& out, size_t num_sites, const std::string& chrom = "1");
void write_map(std::ostream& out, const GenomeSpec& genome);
bool write_plink(const std::string& basename, const DenseHaplotypes& storage,
                  const std::vector<Individual>& inds = {}, const GenomeSpec& genome = {});
```

Writes `.ped` and `.map` files. Alleles encoded as 1 (ref) / 2 (alt). Sex is encoded from `Individual::sex`, and the family ID is `Pop1`, `Pop2`, … for individuals that belong to a deme.

### EIGENSTRAT (.geno/.snp/.ind)

```cpp
bool write_eigenstrat(const std::string& basename, const DenseHaplotypes& storage,
                       const std::vector<Individual>& inds = {}, const GenomeSpec& genome = {});
```

Writes three files: `.geno` (copies of the **reference** allele, as the format requires), `.snp` (SNP info, with placeholder bases A = reference, T = other) and `.ind` (individual info, with the deme as population label). Compatible with **SmartPCA**, **EIGENSOFT**.

### Several chromosomes

Pass the `GenomeSpec` and the individuals to the exporters. Positions then count from the start of each chromosome, and the sexes determine who has which copies:

| | One copy, e.g. a male's X | No copy, e.g. a female's Y |
|---|---|---|
| VCF | Haploid genotype: `1` | `.` |
| PLINK | Written twice: `2 2` | `0 0` (missing) |
| EIGENSTRAT | `2` or `0` | `9` (missing) |

### Genotype matrix (tab-separated)

```cpp
void write_genotype_matrix(std::ostream& out, const DenseHaplotypes& storage);
```

Rows = individuals, columns = sites. Values = number of non-ref alleles (0, 1, 2). For quick import into R/Python.

---

## 28. Writing Custom Policies

All custom policies just need to satisfy the relevant concept. No base class, no registration — if it compiles with the concept, it works.

### Custom storage backend

```cpp
class MyStorage {
public:
    size_t num_individuals() const;
    size_t num_sites() const;
    size_t num_haplotypes() const;
    void copy_segment(size_t src, size_t dst, SiteIndex begin, SiteIndex end);
    void swap_buffers();
    size_t count_segregating_sites() const;

    // For ElementAccessStorage (needed by statistics, LD, Fst):
    AlleleID get(size_t hap, SiteIndex site) const;
    AlleleID offspring_get(size_t hap, SiteIndex site) const;
    void offspring_set(size_t hap, SiteIndex site, AlleleID a);
};
static_assert(gensim::ElementAccessStorage<MyStorage>);  // compile-time check
```

### Custom mutation policy

```cpp
struct MyMutation {
    void operator()(DenseHaplotypes& storage, AlleleTable& table,
                    Generation gen, std::mt19937_64& rng) const {
        // Add mutations to the back (offspring) buffer
        // Use storage.offspring_set() or storage.offspring_hap_ptr()
        // Loop over storage.num_offspring_haplotypes(), not num_haplotypes():
        // they differ when the population size is changing
        // Register alleles with table.new_mutation() so that GC can reclaim them
    }

    // Optionally provide SparseVariants overload
    void operator()(SparseVariants& storage, AlleleTable& table,
                    Generation gen, std::mt19937_64& rng) const { ... }
};
```

### Custom fitness policy

```cpp
struct EpistaticFitness {
    Fitness operator()(const DenseHaplotypes& storage, size_t ind,
                       const AlleleTable& table) const {
        const size_t L = storage.num_sites();
        const AlleleID* h0 = storage.hap_ptr(2 * ind);
        const AlleleID* h1 = storage.hap_ptr(2 * ind + 1);

        Fitness w = 1.0;
        // Check for epistatic interactions between sites...
        for (size_t i = 0; i < L; ++i) {
            for (size_t j = i + 1; j < L; ++j) {
                if (h0[i] != kRefAllele && h0[j] != kRefAllele)
                    w *= 0.95;  // negative epistasis
            }
        }
        return std::max(w, 0.0);
    }
};
```

### Custom mating system

```cpp
struct AgeDependentMating {
    template <typename Selection>
    ParentPair operator()(const std::vector<Individual>& inds,
                           const std::vector<Fitness>& fit,
                           const Selection& selection,
                           std::mt19937_64& rng) const {
        // Weight by fitness × age-dependent fecundity
        std::vector<double> weights(inds.size());
        for (size_t i = 0; i < inds.size(); ++i) {
            double fecundity = (inds[i].age >= 2 && inds[i].age <= 10) ? 1.0 : 0.1;
            weights[i] = fit[i] * fecundity;
        }
        auto pick = make_selector(selection, weights);
        return {pick(rng), pick(rng)};
    }
};
```

### Custom selection policy

```cpp
// The fitter of a random individual and the previous one in the list.
struct NeighbourSelection {
    size_t operator()(const std::vector<Fitness>& fitnesses,
                      std::mt19937_64& rng) const {
        const size_t n = fitnesses.size();
        const size_t a = std::uniform_int_distribution<size_t>(0, n - 1)(rng);
        const size_t b = (a + n - 1) % n;
        return fitnesses[a] >= fitnesses[b] ? a : b;
    }
};
static_assert(gensim::SelectionPolicyConcept<NeighbourSelection>);
```

---

## 29. Performance Considerations

### Memory layout

| Backend | Memory | Access pattern |
|---------|--------|---------------|
| DenseHaplotypes | 16NL bytes (2 buffers) | Row-major, cache-friendly for per-haplotype scans |
| SparseVariants | ∝ V (segregating variants) | Binary search per access, but much less memory when V ≪ L |

### Mutation performance

All mutation policies use Poisson-scattered placement:
- Draw `k ~ Poisson(μ·L)` mutations per haplotype
- Place each at a random site
- Complexity: **O(μ·L·2N)** instead of O(L·2N)
- This is a huge win when μ·L is small (typical for realistic parameters)

### Recombination performance

- `SingleCrossover` on Dense uses `std::memcpy` for the two segments — very fast
- `MultiBreakpoint` sorts breakpoints and copies alternating segments
- `MappedCrossover` uses cumulative binary search for weighted breakpoint placement

### Selection performance

Both drivers prepare selection and mating once per generation (see `make_selector()` and `prepare()`), so drawing a parent takes O(log N) at most. The exception is `AssortativeMating`, where the second parent's weights depend on the first: O(N) per offspring.

### GC scheduling

Without GC, the `AlleleTable` grows monotonically. Enable periodic GC via `sim.set_gc_interval(interval)`. Typical intervals: 10–50 generations. GC cost is proportional to 2N·L (Dense) or 2N·V (Sparse). The table then levels off at roughly the live alleles plus the mutations arising between sweeps; each fixation also keeps one entry permanently.

---

## 30. Thread Safety

**Header:** `parallel.hpp`

A simulation runs on one thread unless you ask for more:

```cpp
sim.set_threads(hardware_threads());    // AdvancedSimulation
```

Fitness is then computed and offspring are produced on that many threads. Parents are chosen, `inherit()` is called and mutations are made on one thread, as always: together they take about 1% of a generation.

### Results do not depend on the number of threads

Offspring are produced in blocks of `AdvancedSimulation::kOffspringBlock` (128). Every block gets random numbers of its own, from a seed drawn once per generation, so what a block does depends only on its number. The results are the same with 1, 2 or 64 threads, on every computer.

They are *not* the results of a simulation without `set_threads()`, or with `set_threads(0)`: that one uses a single sequence of random numbers, as every earlier version did. Choose one or the other for a study, and keep `kOffspringBlock` as it is.

### What your own policies must allow

| Policy | Called from several threads | Requirement |
|--------|-----------------------------|-------------|
| Fitness | Yes, for different individuals | Must not change anything shared |
| Recombination, `transmission()` | Yes, for different offspring | Must not change anything shared |
| Recombination, `suppress()` | Yes, for different offspring | Must not change anything shared |
| Recombination, `convert()` | Yes, for different offspring | May write its own offspring haplotype, at sites where the parent has a non-reference allele |
| Selection, mating system | No | — |
| `inherit()` | No | — |
| Mutation | No | — |
| Hooks | No | — |

The built-in policies qualify. Storage needs nothing for `DenseHaplotypes`, where every haplotype is a row of its own. `SparseVariants` is laid out by site, so a haplotype that brings a new variant would move the others: between `begin_parallel_offspring()` and `end_parallel_offspring()` its offspring buffer holds every variant of the parents, and the ones nobody inherited are dropped afterwards. A storage backend of your own may offer these two functions; without them its offspring haplotypes must be writable at the same time.

### What to expect

Producing offspring and computing fitness mostly move memory, so the speed-up is limited by how fast memory can be read and written, not by the number of cores. On a laptop with 4 cores (8 threads), per generation:

| Population | Without | 2 threads | 4 threads | 8 threads |
|------------|---------|-----------|-----------|-----------|
| Dense, 10,000 individuals × 10,000 sites, with selection | 214 ms | 157 ms | 139 ms | 137 ms |
| Sparse, 10,000 individuals × 1 million sites | 26 ms | 20 ms | 14 ms | 13 ms |

Small populations gain nothing: starting the threads costs more than they save.

### Other ways to use several cores

- **Separate simulations**, each with its own population and `AlleleTable`, can always run at the same time; the web app does this with replicates. For many small runs this is the better use of the cores.
- **Statistics** only read, and can run at the same time as each other.
- `AlleleTable` is not thread-safe: register alleles from one thread.

`detail::for_each_block()` and `detail::block_seed()` are what `set_threads()` uses, if you write a loop of your own.

---

## 31. Extending the Library

### Adding a new policy type

1. Define the concept in `concepts.hpp` (or in the relevant header)
2. Add the new template parameter to `Population` or `AdvancedSimulation`
3. Provide default implementations
4. Add concept-based `static_assert` for early error detection

### Adding a new statistic

1. Write a function in `statistics.hpp` (or a new header)
2. Use `requires ElementAccessStorage<Storage>` for generic access
3. Provide optimised Dense and Sparse specialisations via `if constexpr (std::same_as<Storage, DenseHaplotypes>)`

### Adding a new output format

1. Add a function to `output_formats.hpp`
2. Take `const DenseHaplotypes&` (and optionally `const std::vector<Individual>&`)
3. Use `storage.get(hap, site)` for generic access or `storage.hap_ptr(hap)` for Dense fast path

### Adding a new storage backend

1. Create a class satisfying `HaplotypeStorage` (minimum) or `ElementAccessStorage` (recommended)
2. Verify with `static_assert(gensim::ElementAccessStorage<MyBackend>)`
3. Add overloads in your mutation/recombination policies for the new backend
4. All generic statistics, LD, Fst functions will work automatically

---

## 32. Troubleshooting & Common Pitfalls

### Compilation errors

| Error | Cause | Fix |
|-------|-------|-----|
| "concept not satisfied" | Policy doesn't match concept signature | Check the concept's `requires` clause — is the signature exact? |
| "no matching function for call" | Missing Dense/Sparse overload | Add the overload for the other storage backend |
| C4293: shift count exceeds type width | Using `<<32` on 32-bit types | Use `1ULL << 32` or `static_cast<uint64_t>(1) << 32` |
| Linker error LNK2005 (multiple definitions) | Including `.hpp` in multiple TUs | All functions are `inline` — ensure you're not defining non-inline free functions |

### Runtime issues

| Symptom | Cause | Fix |
|---------|-------|-----|
| Memory blowup over time | AlleleTable growing without GC | Enable `sim.set_gc_interval(N)` |
| The population is extinct after the first step with SexualMating | No males or no females in population | Call `pop.assign_sex(0.5, rng)` before simulation |
| Negative fitness values | Large deleterious mutations without clamping | AdditiveFitness/MultiplicativeFitness already clamp to 0; verify DFE parameters |
| All individuals identical | No mutation (μ=0) or very small population | Check mutation rate; increase N or μ |
| Tajima's D is exactly 0 | No segregating sites: D is undefined, and reported as 0 | Check `segregating_sites` first |
| `heritability` is NaN | It was calculated from phenotypes alone | Use the overload that takes the trait model and genotypes (§14) |

### Design conventions

- **Never** modify the front (parent) buffer while offspring are being produced. Change genotypes in `on_pre_selection_mut` or `on_post_advance_mut`; fitness has already been calculated in the first.
- **Always** call `prepare_offspring_buffer()` before writing offspring (critical for `SparseVariants`).
- **Always** call `compute_fitness()` before selection in a custom loop.
- When using `AdvancedSimulation`, prefer hooks over modifying the step loop directly.
- For demes connected by migration, use one `Population` with `set_migration()`. Separate `Population`s that exchange genotypes must share one `AlleleTable`.
- When checkpointing: save the RNG state along with the genotype data to ensure reproducibility.

---

## 33. The Web App

**Location:** `src/app/`. It uses the library but is not part of it: `gensim.hpp` does not include it.

| File | Role |
|------|------|
| `engine.hpp` | `Settings`, `Course` (what events do to the settings and the size), `Engine` (replicates, demes, events, sampling), `Census` (statistics), theory |
| `models.hpp` | Ready-made models that run in place of the standard simulation: `Model`, `models()`, `describe_models()` |
| `api.hpp` | Turns JSON requests into `Engine` calls; keeps the runs, advances them in the background and saves their results. Its header comment lists the requests |
| `server.hpp` | HTTP server using `poll()`, POSIX only. It handles one request at a time |
| `cli.hpp` | `gensim serve`, `gensim run`, `gensim models`, `gensim help` |
| `json.hpp` | JSON values, parser and writer |
| `zip.hpp` | Several files as one zip file |
| `web/index.html` | The page: plain HTML, CSS and JavaScript, no build step. Read from disk for every request, so reloading the browser shows an edit |

**How it works.** The library fixes its models at compile time. `Engine` uses one `Population` type whose policies can be adjusted at run time: `DFEMutation` with a `MixtureDFE`, `LiveRecombination`, `LiveFitness`, `LiveSelection` and `LiveMating`. The page asks gensim to advance a simulation to a generation (`/api/run`) and then asks every tenth of a second what is new (`/api/poll`). See “Runs” below.

**Models.** What the settings of `Engine` cannot express is a model in `models.hpp`: a small simulation built from the library, as in the examples of the README, with a few parameters, the numbers it reports (its columns), the charts to draw from them and, where one is known, the course to expect in a large population. There are ten: `epistasis`, `meiotic_drive`, `gene_drive`, `inversion`, `culture`, `marks`, `niche`, `space`, `networks` and `host_parasite`.

- **Engine stays the only door.** Settings that name a model (`{"model": "gene_drive", "cost": 0.4}`) make `Engine` run it in place of its replicates (`Engine::start_model()`), so `Api`, the saved runs and `gensim run` need to know nothing about models. Of `Settings`, only `N`, `replicates`, `seed` and `sites` then mean anything. A model has no events, no family trees and no analysis of linkage: `apply()`, `ancestry()` and the `trees` format throw, and `ld_decay()`, `ld_along()` and `pca()` are empty.
- **Samples.** `sample()` gives `{"g", "n", "values": {column: [for each replicate]}, "expected": {column: value}}`. The page turns the columns into statistics like those of the standard simulation (`flatten()`), so its charts, tables, comparison and export treat both alike.
- **The page learns about models from gensim.** `/api/models` sends `describe_models()`; `loadModels()` makes a question for each and a chart for each of its charts (`modelCard()`: a statistic with its replicates, or several statistics as lines). The fields of a model's settings are made from its parameters, and changing one starts the simulation again.
- **Adding a model.** Write a struct like `MeioticDriveRep`: a constructor from the values and a seed, `step()`, `measure(generation)` with the columns in order, and a nested `Theory` with `step()` and `values()` (NaN where nothing is known). Keep the table, the population and the simulation as members, in that order. Then add an entry in `models()` with the texts, the parameters with their ranges, the columns and the charts. It then appears on the page, in `gensim models` and in `gensim run`, and `test_ready_models` runs it.
- **Repeatable.** Replicate r has the seed `seed × 1000 + r`, as in `Engine`. Draw the random numbers for measuring from `measuring_rng()`, never from the simulation, so that sampling does not change the course: `test_ready_models` compares a run sampled in every generation with one that is not.

**Repeatable runs.** Results depend only on the settings and on the events with their generations, never on timing, sampling or the number of threads. Keep it that way when adding features: draw random numbers for events from `Replicate::event_rng`, and change a running simulation only through `Engine::apply()`, which logs the event. `test_repeatable` checks this.

**Runs.** A run (`Api::Run`) is a simulation with its results: the samples, the last state and the last analysis. They are separate, with a lock each, because they live differently:

| | Simulation (`Run::engine`) | Results |
|---|---|---|
| Lock | `Run::working` | `Run::results`; take it after `working`, never before |
| Changed by | The thread of the run while it advances; requests otherwise | `Api::publish()` |
| In memory | For the 4 runs used last (`kMaxLive`) | For 50 runs (`kMaxRuns`) |
| On disk | Never | One file a run, in the folder given to `Api`: a line with the summary for the list, a line with the rest, read when the run is opened |

- Each run that advances has a thread (`Api::work()`). Requests are still handled one at a time, by the thread of the server; they wait for `working` only when they need the simulation itself.
- A run never has more than 600 samples (`kMaxSamples`): `Api::thin()` drops every other one when needed. So that the lines of allele frequencies survive this and can be drawn from any part of the samples, `Api::annotate()` gives every point its site, and marks the points where a line starts or ends to be kept.
- A run whose simulation has left the memory continues by being repeated: `Api::repeat()` makes an `Engine` from the settings at the start and the events, and advances it to where the run was. This is why runs must be repeatable, see above. `test_runs` checks that a run gives the same samples in one go, in pieces, after leaving the memory and after a restart of gensim.
- Results are saved when a run pauses or ends, every 10 seconds while it advances, and when gensim ends: `Server::run()` returns on Ctrl+C so that `~Api` runs.
- In the page, `watch()` follows a run and `show()` takes over any reply about it. Closing the page changes nothing for gensim; `openRun()` shows a kept run and follows it if it is still advancing.

**Comparison.** The “Compare” tab draws one statistic for the run shown and up to 7 others (`compared` in the page), each in a colour of its own that it keeps. `vary()` makes runs from the settings at the start and the events of the run shown, with one setting changed, and `followCompared()` starts them two at a time with `release` set in `/api/run`: at the target such a run gives up its simulation, so that any number fit in turn. They are ordinary runs and stay under “Runs”.

**Events.** `Course` holds the settings and the population size as the events so far leave them, and knows what each event needs (`check`) and does (`carry_out`): `set`, `bottleneck`, `growth`, `split` and `sweep`. The engine follows one `Course`; to look ahead it runs a copy through the planned events. That gives `state()["outlook"]`, the sizes to come, next to `state()["history"]`, those so far. An event is carried out now with `Engine::apply()`, or planned with `Engine::schedule()` and dropped again with `Engine::cancel()`. All three refuse a change after which a planned event could not happen, so a planned event never fails when its generation comes. To add an event, handle it in both functions of `Course` and, if it does more than change settings or size, in `Engine::apply()`; then add it to the event menu and to `describe()` in the page.

**Subpopulations.** They are consecutive, equal blocks of individuals, so nothing is stored for them. A `split` event changes their number to a multiple or a divisor of what it was: then every block divides into equal blocks, or neighbours join. The page shows the migration rate whenever a run has several subpopulations at some time.

**Traits.** With `fitness` set to `trait`, `trait_directional` or `trait_disruptive`, `sel_coeff` is an effect on a trait, and `LiveFitness` selects for an optimum, for larger values or away from a value. That changes the meaning of every allele, so switching to or from a trait needs a restart. With `env_sd` above 0, every individual's trait also has an effect of its environment, which is not inherited. `Replicate::env` holds these effects for the individuals alive, drawn from `env_rng` after each generation, so that `sample()` and the next generation see the same values. Samples then give the heritability `h2`, the genetic share of the variance.

**Who lives on.** The setting `survival` is the `rate` of a `Survival` (see “Overlapping generations” in section 17), and can be changed while running. The expected diversity, frequency spectrum, Fst and the course of an introduced allele take it into account; the expected chance of fixation is left out. It cannot be combined with `sex_locus`.

**Who breeds.** `LiveSelection` turns fitness into parents: in proportion to it (`proportional`), the best `breeding_share` only (`truncation`), or the fittest of `tournament_size` random individuals (`tournament`). Individuals with fitness 0 never breed.

**Young sex chromosomes.** With `sex_locus`, the last chromosome is a pair that everybody has two copies of, and the site in its middle (`Karyotype::sdr`) decides the sex: males carry the allele `Karyotype::male` there on the haplotype from their father. That copy is a Y, all others are X. Nothing else tells them apart, so they differ only as far as they have evolved to.

- **Sex is inherited.** `LiveRecombination::gamete()` notes in `Replicate::sons` which offspring got the male allele from their father, and `Replicate::read_sexes()` sets the records from the genotypes after every generation. Records are not labelled by place as otherwise. The share of males therefore varies (`males` in samples), and a population without one of the sexes dies out.
- **The deciding site is not variation.** `Census` skips it, and `clear_missing_copies()` undoes mutations there.
- **Recombination arrest.** `arrest`, which can change while the simulation runs, is the share of the pair around the deciding site in which a father's X and Y do not cross over (`Karyotype::arrested()`); the rest is pseudo-autosomal. Mothers recombine everywhere.
- **What samples say.** `pi_x`, `pi_y`, `load_x` and `load_y` are the diversity and the mean number of harmful mutations on a copy, for the X and the Y copies, on the arrested part or on the whole pair if there is none (`Replicate::pair_figures()`). With arrest the Y has a quarter of the copies and no recombination: its diversity falls and its load rises, which is Muller's ratchet and needs no code of its own.
- **Sexually antagonistic mutations.** A `sweep` event with `antagonistic` introduces a mutation with fitness effect s in males and −s in females (`LiveFitness::antagonistic`; in the `AlleleTable` it is neutral). `near_sex` places it on the pair: 0 is next to the deciding site, 1 the end of the chromosome. It needs two sexes, not necessarily sex chromosomes.

**Sex chromosomes.** With `sex_chromosomes`, the last two chromosomes are an X and a Y (`Karyotype`). Individuals keep their sex from their place, as in the library: individual i is male if i is odd, with his X in haplotype 2i and his Y in 2i + 1. Copies that do not exist hold the reference allele: `LiveRecombination::gamete()` writes them so, and `clear_missing_copies()` undoes mutations there. Everything that counts copies must then ask `Karyotype`: `Census` gives diversity by kind of chromosome (`pi_auto`, `pi_x`, `pi_y` in samples) and Fis and Fst for the autosomes; frequencies are among the copies that exist; linkage is for the autosomes. An allele with a single copy has its whole effect (`ChromosomeFitness`).

**Recombination.** `LiveRecombination` draws crossovers over the whole genome and switches copies between chromosomes with probability ½. With `hotspots`, that share (`hotspot_share`) of the crossovers falls into as many evenly spaced places. `Engine::ld_along()` shows the result: the mean r² between variable sites on either side of places along the genome.

**Migration.** An offspring is an immigrant with probability `migration`: from any other subpopulation (`migration_pattern` `island`), or from one of the two next to its own in a row (`stepping`).

**Analyses.** Samples hold what is followed over time, for every replicate: see `Engine::sample()`. Tajima's D (`tajd`) is for the autosomes. What is shown once comes from three places:

| From | What |
|------|------|
| `state()` | The frequency spectrum, and Fst between every two subpopulations (`fst_pairs`): both are means of the replicates, worked out with the last sample |
| `/api/analysis` | For the first replicate: linkage by distance and along the genome, and `Engine::pca()`, the individuals along the two directions in which their genotypes differ most |
| `/api/tree` | `Engine::family_tree()`: the ancestry of some gene copies at one site. It needs the genealogy, which the page's simulations do not record: `Engine::ancestry()` repeats the run with recording and keeps the ancestry of the chosen individuals only. `Api` holds on to that until the simulation moves on, so other sites are quick |

**Charts.** Every chart in the page is a `Card` with `shown()`, which says whether it has something to show, and belongs to one of the `TABS`. A tab is there while one of its charts is shown. To add a chart, add a `Card` (or `timeCard` for a statistic over time) and name it in `TABS`.

**Export.** The panel of the page has five kinds, and `exportPlan()` says for each what the file is called, what to tell about it and how to open it elsewhere, so the button can name the file it saves. The results table (`resultsRows()`, `tableText()`) is CSV, tab-separated or JSON, with a row for every replicate or the means; `COLUMNS` holds the name and the meaning of every column of the standard simulation, a model brings its own. A chart is saved as an image or as the numbers of its table. “Everything” is a zip file that the page puts together itself (`zip()`, stored without compression): both tables, the settings, a `README.txt` from `describeRun()` and, from `/api/export`, a VCF file for each replicate. `gensim run --format csv|tsv|jsonl` writes the same columns (`ResultColumns`, `write_rows()` in `cli.hpp`); keep the names in step with `COLUMNS`.

**Genotype files.** `Engine::export_genotypes()` returns the files of one replicate, using the library's exporters; `/api/export` sends them to the page, several as a zip file, and `gensim run --genotypes FILE` writes them to disk. Recording the genealogy slows a run down, so the page's simulations do not: for a `.trees` file, `Engine::replay_with_trees()` repeats the run with recording.

**Comparing settings.** `gensim run --set NAME=VALUE,...` runs all combinations one after the other, each with its replicates in parallel, and adds a column per varied setting. All combinations are checked before the first one runs. They use the same random seed unless `seed` is varied too, so compare replicates *within* a combination for the variation by chance.

**Adding a setting.** Add the member and its row in `Settings::fields()`, or in `Settings::choices()` if it has a fixed set of values, and use it in the engine. Then add a form field with the same `id` and an entry in `DEFAULTS` (and `RANGE`) in the page. A setting that is off by default must leave the results without it exactly as they were: draw no random numbers for it then.

**Questions.** The page starts from `QUESTIONS`: each has the setup of a simulation (`settings`, `events`, `stop`), a sentence on what to watch, and the settings to have at hand (`keys`). `ask()` loads the setup and `setQuestion()` puts the question above the charts and moves the fields of those settings into the box “Settings for this question”; the groups of all other settings stay closed. To add a question, add an entry. The questions of the models come from gensim, see “Models”. The dialog finds questions by the words in them and in what they say to watch.

**Speed.** Each replicate runs several generations in a row, because together the replicates rarely fit in the processor's cache. For the same reason larger ones use only two threads.

**Large populations.** The setting `large` raises the limit on individuals × sites × replicates from 10 to 100 million (1.6 GB). The replicates then take turns, and each uses the cores with `set_threads()` ([section 30](#30-thread-safety)). That gives other random results than the same settings without `large`, which is why it is a setting and fixed for a run: saved settings repeat exactly, on any computer.

**Access.** The server listens on 127.0.0.1 only. It checks the `Host` and `Origin` headers and accepts only JSON requests, so that other web sites open in the browser cannot use it.

---

## Appendix: Complete Header Listing

| Header | Primary exports |
|--------|----------------|
| `types.hpp` | `AlleleID`, `Sex`, `ChromosomeType`, `Individual`, `Position2D` |
| `concepts.hpp` | C++20 concepts |
| `parallel.hpp` | `hardware_threads`, `detail::for_each_block`, `detail::block_seed` |
| `allele_table.hpp` | `AlleleInfo`, `AlleleState`, `AlleleTable` |
| `dense_haplotypes.hpp` | `DenseHaplotypes` |
| `sparse_variants.hpp` | `Variant`, `SparseVariants` |
| `dfe.hpp` | 6 DFE types, `DFEVariant`, `MixtureDFE` |
| `mutation_model.hpp` | `BernoulliInfiniteAlleles`, `BernoulliFiniteAlleles`, `DFEMutation` |
| `recombination_model.hpp` | `RecombinationMap`, `SingleCrossover`, `MultiBreakpoint`, `MappedCrossover`, `InheritedSegment`, `Transmission`, `Inversions`, `WithRules` |
| `selfish.hpp` | `MeioticDrive`, `GeneDrive`, `Driven`, `driver_frequency_after`, `driver_equilibrium`, `gene_drive_after` |
| `culture.hpp` | `Learning`, `CulturalFitness`, `teach`, `mean_learned`, `learned_share_after` |
| `coevolution.hpp` | `Interaction`, `Coevolution`, `CoevolutionState`, `matching_allele_after` |
| `niche.hpp` | `Environment`, `NicheFitness`, `construct_niche`, `copies_of`, `niche_after` |
| `life_history.hpp` | `Survival`, `draw_ages`, `mean_age`, `generation_time`, `overlap_effective_size`, `overlap_diversity` |
| `epistasis.hpp` | `EpistaticFitness`, `TwoLocus`, `two_locus_fitness`, `two_locus_after`, `two_locus_frequencies` |
| `space.hpp` | `Landscape`, `Dispersal`, `NearbyMating`, `LocalCompetition`, `compete`, `scatter`, `differences_by_distance` |
| `fitness_model.hpp` | `NeutralFitness`, `AdditiveFitness`, `MultiplicativeFitness`, `StabilizingSelectionFitness` |
| `selection.hpp` | `FitnessProportionate`, `TournamentSelection`, `TruncationSelection`, `RankSelection`, `BoltzmannSelection` |
| `mating_system.hpp` | 7 mating policies, `ParentPair`, `MatingSystemConcept` |
| `chromosome.hpp` | `ChromosomeSpec`, `GenomeSpec`, `ChromosomeRecombination`, `BasicChromosomeRecombination`, `ChromosomeFitness`, `ChromosomeCopies`, `MultiChromGenome` |
| `regulatory.hpp` | `RegulatoryNetwork`, `NetworkFitness`, `found_network`, `robustness`, `summarize_networks`, `settled` |
| `quantitative_trait.hpp` | 3 trait models, 3 trait fitness functions, `compute_trait_statistics`, `additive_genetic_variance`, `MovingOptimumSchedule`, `FrequencyDependentFitness` |
| `epigenetics.hpp` | `Epimutation`, `mark_share_expected` |
| `mutation_rate_map.hpp` | `MutationRateMap`, `MutationTypeMap`, `MappedMutation`, `RegionalDFEMutation` |
| `output_formats.hpp` | VCF, MS, PLINK, EIGENSTRAT, genotype matrix exporters |
| `population.hpp` | `Population<Storage, Mut, Rec, Fit>` |
| `demographics.hpp` | `DemographicSchedule`, 2 event types, `PopulationDynamics` |
| `migration.hpp` | `DemeAssignment`, `MigrationMatrix` |
| `events.hpp` | `SimulationEvents`, `DataRecorder` |
| `simulation.hpp` | `Simulation`, `AdvancedSimulation` |
| `statistics.hpp` | `SummaryStats`, SFS, π, θ_W, Tajima's D, heterozygosity |
| `ld.hpp` | `PairwiseLD`, `LDDecayPoint`, `compute_ld`, `compute_ld_decay` |
| `fst.hpp` | `nei_gst`, `hudson_fst`, `pairwise_fst_matrix`, `individual_fis` |
| `gc.hpp` | `Substitution`, `GCResult`, `gc_sweep`, `gc_sweep_shared` |
| `ancestry.hpp` | `AncestryTracker`, `BirthRecord`, `IndividualID` |
| `tree_sequence.hpp` | `TreeSequence`, `TreeSequenceRecorder`, `write_trees` |
| `serialization.hpp` | `save_checkpoint`, `resume_checkpoint`, `load_checkpoint_dense/sparse` |
| `gensim.hpp` | Single-include header |
