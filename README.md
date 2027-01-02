# Diploid Population Genetics Simulator

A header-only C++20 library for forward-in-time, Wright–Fisher-style simulation of diploid populations with configurable storage backends, pluggable mutation/recombination/fitness/selection policies, demographic events, migration, ancestry tracking, tree-sequence export for tskit, and comprehensive population-genetics statistics. It comes with an interactive web page for running and exploring simulations.

---

## Try it in the browser

```bash
g++ -O3 -std=c++20 -Iinclude -pthread -o gensim src/main.cpp
./gensim serve
```

Then open <http://localhost:8080>. Everything runs on your own computer, and other computers cannot connect.

- **Start from a question**, such as “How does a beneficial mutation spread?” or “Why do the sex chromosomes vary less?”. The page sets up the simulation, says what to watch, and shows the few settings that matter; all others are a click away. Or set up your own population. Then press **Run**.
- **Go beyond the standard simulation** with ten ready-made models, each behind a question of its own: two mutations that only pay together, a gene that cheats in meiosis, a gene drive and the resistance that stops it, an inversion, a learned habit and an allele that helps to learn it, marks that are inherited for a few generations, an allele that uses up its resource, a landscape without barriers, gene networks that become robust, and a host with its parasite. Each shows its few settings, its own charts and, where one is known, the course to expect in a large population. `./gensim models` lists them with their settings.
- **Change it while it runs**: population size, mutation, recombination, selection, mating and migration.
- **Select on a trait** that many mutations influence: towards an optimum that you can move, for ever larger values, or away from a value. Add effects of the environment to see what heritability does to the response.
- **Choose who breeds**: in proportion to fitness, only the fittest share, or the winners of contests.
- **More of the genome and of space**: sex chromosomes, recombination hotspots, and migration between any subpopulations or only between neighbours.
- **Watch sex chromosomes evolve**: a site on one chromosome decides the sex, which is then inherited from the father. Stop crossovers between a male's X and Y around it, over as much of the chromosome as you like, and the Y gathers harmful mutations and loses diversity. A mutation that helps males and harms females shows why the two would stop recombining.
- **Cause events**, now or planned for any generation: introduce a mutation and follow its sweep, start a bottleneck, let the population grow, split it into subpopulations or merge them, and change the migration between them.
- **See the whole run** in the population history: the size and the subpopulations so far, and what the planned events will make of them. Click a generation to plan an event for it.
- **Watch** what happens in charts that are grouped by topic and appear when they have something to show: allele frequencies, diversity (also by kind of chromosome), Tajima's D, the frequency spectrum, fitness, trait values and heritability, Fst overall and between every two subpopulations, principal components, Fis, and linkage disequilibrium by distance and along the genome. Up to 50 replicates, with theoretical expectations where they are known.
- **Draw the family tree** of some gene copies at any site: who has an ancestor in common with whom, and how long ago.
- **Export** what other programs need, from one panel that names the file it saves and shows how to open it in R, Python or the shell:
  - the results as a table, CSV, tab-separated or JSON, with a row for every replicate or the means of the replicates, and a description of every column;
  - the genotypes as VCF, PLINK, EIGENSTRAT, ms or tskit files, for every replicate and a random sample of the individuals;
  - any chart as an SVG or PNG image, or the numbers in it as CSV;
  - the settings, which repeat the run on the page or in a script;
  - everything as one zip file with a description of its files and columns, for a colleague or a methods section.

  On the command line: `./gensim run gensim-settings.json --genotypes out.vcf --sample 50`, with `--format tsv` or `--format jsonl` for other tables than CSV.
- **Let generations overlap**: “Share that lives on” keeps that share of the individuals from one step to the next (`survival` in a settings file).
- **Compare settings** in one go: `./gensim run gensim-settings.json --set N=100,200,500 --set mating=random,selfing > results.csv` runs every combination and adds the values as columns.
- **Simulate large populations**: an option raises the limit to 100 million individuals × sites × replicates and uses several processor cores.
- **Close the page** while a simulation runs: it goes on, up to the generation under “Stop at”. “Runs” lists the simulations that gensim has kept, also those from earlier days: open one to see its results or to continue it.
- **Compare runs** in the “Compare” tab: give several values for one setting and gensim runs the simulation with each, in the background, and draws them in one chart next to the one shown. Kept runs can be added from “Runs”.
- **Repeat a run exactly**: export its settings, and open them again on the page or run `./gensim run gensim-settings.json > results.csv`.

`./gensim serve --port 9000` uses another port. The results of the last 50 runs are kept in `~/.local/share/gensim/runs` (or `$XDG_DATA_HOME/gensim/runs`): `--runs FOLDER` chooses another folder, `--no-history` keeps them only until gensim ends. The page works on Linux and macOS. Without a command, `./gensim` runs a demo of the library.

---

See the [Developer's Guide](DEVELOPERS_GUIDE.md) for the full reference.

---

## Repository layout

```
include/genetics/
  gensim.hpp               Single-include convenience header (includes everything)
  types.hpp                Core type aliases, Individual struct
  concepts.hpp             C++20 concepts formalising every pluggable interface
  parallel.hpp             Work shared among threads, with results that do not depend on their number
  allele_table.hpp         Global allele registry with metadata
  dense_haplotypes.hpp     Contiguous-memory (vector) haplotype storage
  sparse_variants.hpp      Sparse variant-list haplotype storage
  mutation_model.hpp       Bernoulli infinite-alleles, finite-alleles, DFE-based
  recombination_model.hpp  Single-crossover, multi-breakpoint, mapped (hotspots), inversions
  selfish.hpp              Meiotic drive, gene drives
  culture.hpp              Learned traits, passed on outside the genome
  space.hpp                Continuous space: dispersal, mating with neighbours
  niche.hpp                An environment that the individuals change
  epistasis.hpp            Fitness that depends on pairs of alleles
  life_history.hpp         Overlapping generations: survival, ages, fecundity by age
  coevolution.hpp          Host and parasite: two populations that select each other
  fitness_model.hpp        Neutral, additive, multiplicative, stabilizing selection
  selection.hpp            Pluggable parent selection (roulette, tournament, rank, …)
  mating_system.hpp        Mating system policies (sexual, selfing, assortative, …)
  dfe.hpp                  Distribution of Fitness Effects (fixed, gamma, mixture, …)
  chromosome.hpp           Multi-chromosome genome architecture + sex chromosomes
  quantitative_trait.hpp   Quantitative trait models (additive, dominance, multi-trait)
  regulatory.hpp           Gene regulatory networks: phenotypes that develop
  mutation_rate_map.hpp    Variable mutation rates & region-specific DFEs
  epigenetics.hpp          Marks that arise often and do not last
  output_formats.hpp       VCF, MS, PLINK, EIGENSTRAT export
  population.hpp           Population container (templated on backend + policies)
  simulation.hpp           Generation-loop drivers (basic + advanced)
  events.hpp               Fine-grained event/hook system for the simulation loop
  demographics.hpp         Demographic events (bottleneck, growth, size changes)
  migration.hpp            Multiple demes with migration matrix
  ancestry.hpp             Pedigree / lineage tracking
  tree_sequence.hpp        Genealogy of every site, as .trees files for tskit
  statistics.hpp           SFS, pi, theta_W, Tajima's D, heterozygosity
  ld.hpp                   Linkage disequilibrium (r², D, D', LD decay)
  fst.hpp                  Fst / population differentiation, inbreeding (Fis)
  gc.hpp                   Garbage collection for fixed/lost mutations
  serialization.hpp        Binary checkpoint / restore
src/
  main.cpp                 Runnable demo (all features)
  app/engine.hpp           Simulations configured at run time, with replicates, events and theory
  app/models.hpp           Ready-made models for the app: selfish genes, learning, space, networks, a parasite
  app/api.hpp, server.hpp  Requests from the web page; small HTTP server
  app/cli.hpp, json.hpp    Commands `serve`, `run`, `models`, `help`; JSON
  app/web/index.html       The web page
tests/
  test_inheritance.cpp     Tests for transmission, selection and mating
  test_demographics.cpp    Tests for population-size changes
  test_statistics.cpp      Tests for diversity, Fst, Fis and LD
  test_chromosome.cpp      Tests for sex chromosomes and mitochondrial DNA
  test_traits.cpp          Tests for quantitative traits and heritability
  test_output.cpp          Tests for the export formats
  test_ancestry.cpp        Tests for the recorded pedigree
  test_tree_sequence.cpp   Tests for recorded genealogies
  check_trees.py           Checks .trees files with tskit and msprime
  test_migration.cpp       Tests for demes and migration
  test_space.cpp           Tests for continuous space
  test_niche.cpp           Tests for niche construction
  test_epistasis.cpp       Tests for interactions between sites
  test_life_history.cpp    Tests for overlapping generations
  test_coevolution.cpp     Tests for hosts and parasites
  test_regulatory.cpp      Tests for gene regulatory networks
  test_epigenetics.cpp     Tests for epigenetic marks
  test_core.cpp            Tests for monogamy, extinction, edge cases and checkpoints
  test_parallel.cpp        Tests for simulations on several threads
  test_app.cpp             Tests for the web app and its simulation engine
README.md                  This file
DEVELOPERS_GUIDE.md        Reference for the whole library and the web app
```

---

## Quick start

```cpp
#include "genetics/gensim.hpp"   // single include — everything
#include <iostream>

using namespace gensim;

int main() {
    AlleleTable table;
    BernoulliInfiniteAlleles mut{1e-5};
    SingleCrossover          rec;
    NeutralFitness           fit;

    using Pop = Population<DenseHaplotypes, decltype(mut), decltype(rec), decltype(fit)>;
    Pop pop(1000, 10000, mut, rec, fit, table);

    // Basic driver (backward-compatible)
    Simulation<Pop> sim(pop, /*seed=*/42);
    sim.run(100, [](Generation g, const Pop& p) {
        if ((g+1) % 10 == 0)
            std::cout << "gen " << g+1 << "  seg=" << p.segregating_sites() << "\n";
    });
}
```

### Advanced driver with hooks, selection, GC, and ancestry

```cpp
#include "genetics/gensim.hpp"
#include <iostream>

using namespace gensim;

int main() {
    AlleleTable table;
    DFEMutation          mut{1e-4, GammaDFE{-0.01, 0.3}, 0.3};
    MultiBreakpoint      rec{2.0};
    AdditiveFitness      fit;
    TournamentSelection  sel{5};   // 5-way tournament

    using Pop = Population<DenseHaplotypes, decltype(mut), decltype(rec), decltype(fit)>;
    Pop pop(500, 5000, mut, rec, fit, table);

    AdvancedSimulation<Pop, TournamentSelection> sim(pop, 42, sel);

    // Configure hooks
    SimulationEvents<Pop> events;
    events.on_generation_end = [](Generation g, const Pop& p) {
        if ((g+1) % 10 == 0)
            std::cout << "gen " << g+1 << "  w=" << p.mean_fitness() << "\n";
    };
    events.should_stop = [](Generation g, const Pop&) { return g >= 200; };

    sim.set_events(std::move(events))
       .set_gc_interval(20)
       .enable_ancestry();

    sim.run(500);  // may stop early via should_stop

    // Query ancestry
    if (auto* anc = sim.ancestry())
        std::cout << "Breeders gen 50: " << anc->effective_breeders(50) << "\n";
}
```

---

## Build

Requires a C++20-capable compiler.  No external dependencies.

### Linux / macOS (GCC ≥ 12 or Clang ≥ 15)

```bash
g++ -O3 -std=c++20 -Iinclude -pthread -o gensim src/main.cpp
```

The library itself does not need `-pthread`; the app does.

### Windows (MSVC ≥ 2022 17.0)

```powershell
cl /O2 /std:c++20 /EHsc /Iinclude src\main.cpp /Fe:gensim.exe
```

`gensim serve` is not available on Windows; `gensim run` and the demo are.

### Windows (MinGW-w64 / g++)

```powershell
g++ -O3 -std=c++20 -Iinclude -o gensim.exe src/main.cpp
```

### Tests

Run from the root of the repository:

```bash
for t in tests/test_*.cpp; do
    n=$(basename "$t" .cpp)
    g++ -O2 -std=c++20 -Iinclude -pthread -o "$n" "$t" && ./"$n" || echo "FAILED: $n"
done
```

---

## Architecture overview

Every configurable part is a template parameter or a small policy object, so the compiler can inline it.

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

### C++20 Concepts (`concepts.hpp`)

Every pluggable interface is formalised as a concept:

| Concept | What it constrains |
|---|---|
| `HaplotypeStorage` | Storage backends (size queries, copy_segment, swap_buffers) |
| `PointerAccessStorage` | Backends with contiguous per-haplotype memory (hap_ptr) |
| `ElementAccessStorage` | Backends with per-element get/set |
| `MutationPolicyFor<S>` | Mutation callables for a given storage |
| `RecombinationPolicyFor<S>` | Recombination callables |
| `FitnessPolicyFor<S>` | Fitness evaluation callables |
| `ResizableOffspringStorage` | Backends whose population size can change |
| `SelectionPolicyConcept` | Parent selection algorithms |
| `MatingSystemConcept` | Mating system parent-pairing (in `mating_system.hpp`) |
| `DFEConcept` | Selection-coefficient distributions |

### Storage backends

| Backend | Best for | Access pattern |
|---|---|---|
| `DenseHaplotypes` | Large L, high mutation rates | Pointer-based, memcpy block copies |
| `SparseVariants` | Low mutation rate, few segregating sites | Per-site binary search |
| Custom | Your scenario | Satisfy `HaplotypeStorage` (+ optionally `ElementAccessStorage`) |

Both built-in backends provide per-element access, so the generic algorithms work with either. Only `DenseHaplotypes` has contiguous memory per haplotype.

### Policy catalogue

| Category | Policies | Header |
|---|---|---|
| **Mutation** | `BernoulliInfiniteAlleles`, `BernoulliFiniteAlleles`, `DFEMutation`, `MappedMutation`, `RegionalDFEMutation` | `mutation_model.hpp`, `mutation_rate_map.hpp` |
| **Recombination** | `SingleCrossover`, `MultiBreakpoint`, `MappedCrossover` | `recombination_model.hpp` |
| **Fitness** | `NeutralFitness`, `AdditiveFitness`, `MultiplicativeFitness`, `StabilizingSelectionFitness` | `fitness_model.hpp` |
| **Selection** | `FitnessProportionate`, `TournamentSelection`, `TruncationSelection`, `RankSelection`, `BoltzmannSelection` | `selection.hpp` |
| **Mating** | `RandomMating`, `SexualMating`, `SelfingMating`, `MonogamousMating`, `AssortativeMating`, `ClonalMating`, `SexualSelfingMating` | `mating_system.hpp` |
| **DFE** | `FixedDFE`, `ExponentialDFE`, `GammaDFE`, `NormalDFE`, `UniformDFE`, `MixtureDFE` | `dfe.hpp` |
| **Trait** | `AdditiveTraitModel`, `DominanceTraitModel`, `MultiTraitAdditiveModel` | `quantitative_trait.hpp` |
| **Trait fitness** | `StabilizingTraitFitness`, `DirectionalTraitFitness`, `CorrelationalTraitFitness`, `FrequencyDependentFitness` | `quantitative_trait.hpp` |
| **Demes** | `DemeAssignment`, `MigrationMatrix` | `migration.hpp` |
| **Output** | `write_vcf`, `write_ms`, `write_plink`, `write_eigenstrat`, `write_genotype_matrix` | `output_formats.hpp` |

### Statistics

| Statistic | Function | Header |
|---|---|---|
| Site frequency spectrum | `compute_sfs(storage)` | `statistics.hpp` |
| Nucleotide diversity (π) | `compute_pi(storage)` | `statistics.hpp` |
| Watterson's θ | `compute_theta_w(S, n)` | `statistics.hpp` |
| Tajima's D | `compute_tajimas_d(pi, theta, S, n)` | `statistics.hpp` |
| Heterozygosity | `mean_heterozygosity(storage)` | `statistics.hpp` |
| All-in-one | `compute_summary(storage)` | `statistics.hpp` |
| Linkage disequilibrium | `compute_ld(storage, i, j)` | `ld.hpp` |
| LD decay curve | `compute_ld_decay(storage)` | `ld.hpp` |
| Nei's Gst | `nei_gst(storage, demes)` | `fst.hpp` |
| Hudson's Fst | `hudson_fst(storage, deme_a, deme_b)` | `fst.hpp` |
| Pairwise Fst matrix | `pairwise_fst_matrix(storage, demes)` | `fst.hpp` |
| Inbreeding (Fis) | `individual_fis(storage, ind)`, `mean_fis(storage)` | `fst.hpp` |

### Mating systems (`mating_system.hpp`)

Control how parents are paired.  The mating system sits between selection (which scores individuals) and recombination (which produces offspring genomes).

| Policy | Description |
|---|---|
| `RandomMating` | Any two individuals (Wright–Fisher default) |
| `SexualMating` | Requires one Male + one Female parent |
| `SelfingMating` | Fraction σ of offspring from a single parent |
| `MonogamousMating` | Fixed pairs, renewed every generation |
| `AssortativeMating` | Mate similarity weighted by a quantitative trait |
| `ClonalMating` | Asexual: offspring = exact copy of one parent, then mutated |
| `SexualSelfingMating` | Mixed sexual + selfing with configurable rate |

```cpp
using Pop = Population<DenseHaplotypes, DFEMutation, MultiBreakpoint, AdditiveFitness>;
Pop pop(500, 5000, mut, rec, fit, table);
pop.assign_sex(0.5, rng);  // 50% male

AdvancedSimulation<Pop, FitnessProportionate, SexualMating> sim(pop, 42);
sim.run(100);
```

### Multi-chromosome genomes (`chromosome.hpp`)

Simulate several chromosomes that are inherited independently, including X, Y and mitochondrial DNA:

```cpp
auto genome = GenomeSpec::uniform_autosomes(22, 500, 1e-3);   // 22 autosomes, 500 sites each
genome.add_sex_chromosomes(300, 60).add_mitochondrial(50);

using Pop = Population<DenseHaplotypes, DFEMutation, ChromosomeRecombination, ChromosomeFitness>;
Pop pop(200, genome.total_sites(), DFEMutation{1e-5}, ChromosomeRecombination{genome},
        ChromosomeFitness{genome}, table);
pop.assign_sex(0.5, rng);

AdvancedSimulation<Pop, FitnessProportionate, SexualMating> sim(pop, 42);
sim.run(1000);

// Diversity of the Y, counting only the copies that exist
auto y = compute_summary(ChromosomeCopies(pop.storage(), genome, 23, pop.individuals()));
```

Alleles on a male's only X have their full effect, whatever their dominance. Without sex chromosomes, every mating system works and no sexes are needed.

### Inversions and supergenes (`recombination_model.hpp`)

An inversion is a stretch of sites that does not recombine in individuals who carry one copy of it. Its alleles are then passed on together, and the two arrangements drift apart:

```cpp
const AlleleID inverted = table.new_allele({});
Inversions inversions;
inversions.add(200, 400, 300, inverted);      // sites 200 to 399; the marker allele is at site 300
WithRules<MultiBreakpoint, Inversions> rec{{2.0}, inversions};
// Haplotypes with the inverted arrangement carry `inverted` at site 300.
```

With several chromosomes, use `BasicChromosomeRecombination<Inversions>{genome, inversions}`.

### Selfish genetic elements (`selfish.hpp`)

A driver is an allele that gets more than half of the gametes of a heterozygote. It spreads even when it harms its carriers:

```cpp
#include "genetics/gensim.hpp"
#include <iostream>
using namespace gensim;

int main() {
    AlleleTable table;
    // Two copies cost 80% of the fitness, one copy costs nothing.
    const AlleleID driver = table.new_allele({0, -0.8, 0.0, "driver"});

    using Rec = Driven<MultiBreakpoint>;
    using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, Rec, MultiplicativeFitness>;
    MeioticDrive drive;
    drive.add(50, driver, 0.8);                       // site 50: in 80% of the gametes
    Pop pop(2000, 100, BernoulliInfiniteAlleles{0.0}, Rec{{1.0}, drive}, MultiplicativeFitness{}, table);
    for (std::size_t h = 0; h < 40; ++h) pop.storage().hap_ptr(h)[50] = driver;      // 1% to begin with

    AdvancedSimulation<Pop> sim(pop, 42);
    sim.run(100);

    std::size_t copies = 0;
    for (std::size_t h = 0; h < 4000; ++h) copies += pop.storage().get(h, 50) == driver;
    std::cout << "Driver: " << copies / 4000.0 << ", expected "
              << driver_equilibrium(0.8, -0.8, 0.0) << "\n";                    // 0.75
}
```

`driver_frequency_after()` gives the frequency a generation later in a large population, for checking a simulation against. With several chromosomes, use `BasicChromosomeRecombination<MeioticDrive>{genome, drive}`.

A `GeneDrive` copies itself onto the other chromosome in the germline of a heterozygote, as a CRISPR homing drive does. Faulty repair of the cut makes a resistant allele instead, which the drive cannot cut, so a costly drive spreads and is then replaced:

```cpp
const AlleleID drive     = table.new_allele({0, -0.4, 0.5, "drive"});
const AlleleID resistant = table.new_allele({0, 0.0, 0.5, "resistant"});
GeneDrive homing;
homing.add(50, drive, resistant, 0.9, 0.2);     // site; 90% are cut, 20% of the cuts end as resistance
Driven<MultiBreakpoint, GeneDrive> rec{{1.0}, homing};

auto next = gene_drive_after({0.05, 0.0}, 0.9, 0.2, {-0.4, 0.5});    // expected frequencies a generation later
```

### Cultural transmission (`culture.hpp`)

A learned trait is a number in `Individual::info_fields`, which a newborn takes from a parent or from another adult. It can be copied with errors, or not at all, and fitness can depend on it. Here an allele that helps to learn spreads because the trait is useful, and the trait is kept because of the allele:

```cpp
#include "genetics/gensim.hpp"
#include <iostream>
using namespace gensim;

int main() {
    AlleleTable table;
    const AlleleID apt = table.new_allele({0, 0.0, 0.5, "apt"});

    Learning learning;
    learning.success = 0.7;                                         // three in ten fail to learn
    learning.predisposition = Learning::Predisposition{50, apt, 1.0};   // carriers of the allele at site 50 never fail
    CulturalFitness<> fitness;
    fitness.benefit = 0.5;                                          // those with the trait have fitness 1.5

    using Rec = WithRules<MultiBreakpoint, Learning>;
    using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, Rec, CulturalFitness<>>;
    Pop pop(2000, 100, BernoulliInfiniteAlleles{0.0}, Rec{{1.0}, learning}, fitness, table);
    for (std::size_t h = 0; h < 4000; h += 5) pop.storage().hap_ptr(h)[50] = apt;      // 20% to begin with
    teach(pop.individuals(), 0, [](std::size_t) { return 1.0; });                      // everybody has the trait

    AdvancedSimulation<Pop> sim(pop, 42);
    sim.run(40);

    std::size_t copies = 0;
    for (std::size_t h = 0; h < 4000; ++h) copies += pop.storage().get(h, 50) == apt;
    std::cout << "Allele: " << copies / 4000.0 << ", with the trait: " << mean_learned(pop.individuals(), 0) << "\n";
}
```

Set `from_parent` below 1 for learning from other adults, within a `radius` of the mother or in her deme, and `error_sd` for copying errors in a trait that is a measure. `CulturalFitness::gene` is an allele that pays only for those with the trait.

### Continuous space (`space.hpp`)

Individuals have a place on a landscape. Offspring settle near their mother and mates are neighbours, so those who live close together become alike, without any demes:

```cpp
#include "genetics/gensim.hpp"
#include <iostream>
using namespace gensim;

int main() {
    const Landscape land{40.0, 1.0};                       // a strip, 40 long
    AlleleTable table;

    using Rec = WithRules<MultiBreakpoint, Dispersal>;
    using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, Rec, NeutralFitness>;
    Dispersal dispersal;
    dispersal.land = land;
    dispersal.sigma = 0.3;                                 // how far offspring settle from their mother
    Pop pop(600, 100, BernoulliInfiniteAlleles{2e-5}, Rec{{1.0}, dispersal}, NeutralFitness{}, table);

    std::mt19937_64 rng(1);
    scatter(pop.individuals(), land, rng);

    // The father lives within 1 of the mother.
    AdvancedSimulation<Pop, FitnessProportionate, NearbyMating> sim(pop, 42, {}, NearbyMating{land, 1.0});
    // Crowded individuals have fewer offspring, which keeps the population spread out.
    const LocalCompetition competition{land, 1.0, 10.0};
    sim.events().on_pre_selection_mut = [competition](Generation, Pop& p) { compete(p, competition); };
    sim.run(1500);

    for (const DistanceClass& c : differences_by_distance(pop.storage(), pop.individuals(), land, {2.0, 10.0, 40.0}, 5000, rng))
        std::cout << "Up to " << c.up_to << " apart: " << c.differences << " differences\n";
}
```

`Dispersal` can also let a newborn choose among several places by what its mother is like (`tries`, `habitat`).

### Niche construction (`niche.hpp`)

An `Environment` is a number for every deme, or for every cell of a grid, that lasts from one generation to the next. The individuals change it, and it selects among their descendants. Here an allele uses up the resource that makes it worth having, so it overshoots its balance and swings around it:

```cpp
#include "genetics/gensim.hpp"
#include <iostream>
#include <memory>
using namespace gensim;

int main() {
    AlleleTable table;
    const AlleleID user = table.new_allele({0, 0.0, 0.5, "user"});

    // One deme.  The resource starts at 1 and comes back by a tenth of what is missing in each generation.
    auto resource = std::make_shared<Environment>(Environment::demes(1, 1.0, 1.0, 0.1));
    NicheFitness<> fitness;
    fitness.environment = resource;
    fitness.site = 50;
    fitness.allele = user;
    fitness.slope = 1.0;                  // selection coefficient: resource − 0.5
    fitness.threshold = 0.5;

    using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, MultiBreakpoint, NicheFitness<>>;
    Pop pop(5000, 100, BernoulliInfiniteAlleles{0.0}, MultiBreakpoint{1.0}, fitness, table);
    for (std::size_t h = 0; h < 10000; h += 20) pop.storage().hap_ptr(h)[50] = user;       // 5% to begin with

    AdvancedSimulation<Pop> sim(pop, 42);
    construct_niche(sim, resource, copies_of(50, user), -0.05);     // every copy uses the resource up

    NicheState expected{0.05, 1.0};
    for (int g = 0; g <= 60; ++g) {
        if (g % 10 == 0) {
            std::size_t copies = 0;
            for (std::size_t h = 0; h < 10000; ++h) copies += pop.storage().get(h, 50) == user;
            std::cout << "Generation " << g << ": allele " << copies / 10000.0 << " (expected " << expected.frequency
                      << "), resource " << resource->state[0] << "\n";
        }
        sim.run(1);
        expected = niche_after(expected, 1.0, 0.5, 0.5, -0.05, 1.0, 0.1);
    }
}
```

### Interactions between sites (`epistasis.hpp`)

`EpistaticFitness<Base>` multiplies the fitness of `Base` for individuals that carry both alleles of a pair. Here each of two alleles is costly alone and carriers of both are twice as fit: rare, both are lost; common enough, both spread.

```cpp
#include "genetics/gensim.hpp"
#include <iostream>
using namespace gensim;

int main() {
    for (const double start : {0.05, 0.2}) {
        AlleleTable table;
        const AlleleID a = table.new_allele({0, -0.3, 0.5, "a"}), b = table.new_allele({0, -0.3, 0.5, "b"});
        EpistaticFitness<> fitness;                 // on MultiplicativeFitness
        fitness.add(25, a, 75, b, 1.0);             // sites and alleles; carriers of both have twice the fitness

        using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, MultiBreakpoint, EpistaticFitness<>>;
        Pop pop(5000, 100, BernoulliInfiniteAlleles{0.0}, MultiBreakpoint{40.0}, fitness, table);
        std::mt19937_64 rng(1);
        for (std::size_t h = 0; h < 10000; ++h) {
            if (std::bernoulli_distribution(start)(rng)) pop.storage().hap_ptr(h)[25] = a;
            if (std::bernoulli_distribution(start)(rng)) pop.storage().hap_ptr(h)[75] = b;
        }
        TwoLocus expected = two_locus_frequencies(pop.storage(), 25, a, 75, b);

        AdvancedSimulation<Pop> sim(pop, 42);
        sim.run(100);
        const TwoLocusFitness w = two_locus_fitness(-0.3, 0.5, -0.3, 0.5, 1.0);
        for (int g = 0; g < 100; ++g) expected = two_locus_after(expected, w, 0.5);     // 0.5: they recombine freely

        std::cout << "From " << start << ": " << two_locus_frequencies(pop.storage(), 25, a, 75, b).frequency_a()
                  << ", expected " << expected.frequency_a() << "\n";
    }
}
```

An allele counts as carried on either copy. Several pairs multiply, and a negative effect makes an incompatibility.

### Overlapping generations (`life_history.hpp`)

By default every individual is replaced in each generation. With `set_survival()` some live on instead, with their genome and their record, a step older; the rest are replaced by newborns whose parents come from everybody alive. A step is then a season or a year, and `Individual::age` counts them.

```cpp
#include "genetics/gensim.hpp"
#include <iostream>
using namespace gensim;

int main() {
    const std::size_t N = 200, L = 2000;
    const double mu = 5e-5, rate = 0.8;

    AlleleTable table;
    using Pop = Population<DenseHaplotypes, BernoulliInfiniteAlleles, MultiBreakpoint, NeutralFitness>;
    Pop pop(N, L, BernoulliInfiniteAlleles{mu}, MultiBreakpoint{5.0}, NeutralFitness{}, table);

    AdvancedSimulation<Pop> sim(pop, 42);
    sim.set_gc_interval(50);

    Survival life;
    life.rate = rate;                                     // four in five live on each step
    sim.set_survival(life);

    sim.run(8000);
    double age = 0, pi = 0;
    for (int k = 0; k < 50; ++k) {                        // a single moment says little: average
        sim.run(200);
        age += mean_age(pop.individuals()) / 50;
        pi += compute_pi(pop.storage()) / double(L) / 50;
    }
    std::cout << "Mean age " << age << ", expected " << mean_age(rate) << "\n"
              << "Diversity per site " << pi << ", expected " << overlap_diversity(double(N), mu, rate) << "\n";
}
```

`life.chance = [](const Individual& who, Fitness w) { … }` makes survival depend on age and fitness instead of one rate, `life.max_age` sets an oldest age, and `life.fecundity = [](const Individual& who) { return who.age >= 2 ? 1.0 : 0.0; }` decides who breeds. Survivors get no new mutations and keep their place; the population size still follows the demographic schedule. With a constant rate `s`, variation is lost per generation as in a population of `N / (1 + s)`. Without `set_survival()`, or with a rate of 0, results are unchanged.

### Host and parasite (`coevolution.hpp`)

`Coevolution` advances two simulations together. A parasite infects a host whose alleles it matches, so the commonest host is the worst off, the parasites follow, and the frequencies in both go round in cycles:

```cpp
#include "genetics/gensim.hpp"
#include <iostream>
using namespace gensim;

int main() {
    using Pop = Population<DenseHaplotypes, BernoulliFiniteAlleles, MultiBreakpoint, NeutralFitness>;
    AlleleTable host_table, parasite_table;
    host_table.ensure_permanent(2);                     // alleles 0 and 1, in both
    parasite_table.ensure_permanent(2);
    Pop hosts(2000, 1, BernoulliFiniteAlleles{1e-3, 2}, MultiBreakpoint{0.0}, NeutralFitness{}, host_table);
    Pop parasites(2000, 1, BernoulliFiniteAlleles{1e-3, 2}, MultiBreakpoint{0.0}, NeutralFitness{}, parasite_table);
    for (std::size_t h = 0; h < 4000; ++h) {
        if (h % 10 < 6) hosts.storage().hap_ptr(h)[0] = 1;          // 60% of the hosts' copies
        if (h % 10 < 3) parasites.storage().hap_ptr(h)[0] = 1;      // 30% of the parasites'
    }

    AdvancedSimulation<Pop> host_sim(hosts, 1), parasite_sim(parasites, 2);
    Interaction how;                                    // matching alleles
    how.host_sites = {0};
    how.parasite_sites = {0};
    how.virulence = 0.5;                                // an infected host loses half of its fitness
    how.benefit = 0.5;                                  // a parasite on a host it cannot infect likewise
    Coevolution both(host_sim, parasite_sim, how);

    both.run(60, [](Generation g, const Pop& h, const Pop& p) {
        if (g % 10) return;
        std::size_t in_hosts = 0, in_parasites = 0;
        for (std::size_t k = 0; k < 4000; ++k) {
            in_hosts += h.storage().get(k, 0) == 1;
            in_parasites += p.storage().get(k, 0) == 1;
        }
        std::cout << "Generation " << g << ": hosts " << in_hosts / 4000.0 << ", parasites " << in_parasites / 4000.0 << "\n";
    });
}
```

`Interaction::Kind::GeneForGene` is the other model: resistance in the host, which only a virulent parasite overcomes.

### Demes and migration (`migration.hpp`)

```cpp
AdvancedSimulation<Pop> sim(pop, 42);
sim.set_migration(DemeAssignment(pop.size(), 4),
                  MigrationMatrix::island_model(4, 0.01));   // or stepping_stone(4, 0.01)
sim.run(1000);

double gst = nei_gst(pop.storage(), DemeAssignment(pop.individuals()));
```

Works with every mating system, population-size schedules, ancestry tracking and checkpoints.

### Quantitative traits (`quantitative_trait.hpp`)

Map genotype → phenotype → fitness with the standard P = G + E model.

| Component | Description |
|---|---|
| `AdditiveTraitModel` | G = Σ allele effect sizes |
| `DominanceTraitModel` | Heterozygote vs homozygote deviations |
| `MultiTraitAdditiveModel` | Pleiotropic effects across multiple traits |
| `StabilizingTraitFitness` | w = exp(−(z−θ)²/(2Vs)) |
| `DirectionalTraitFitness` | w = 1 + β·z |
| `CorrelationalTraitFitness` | Two-trait fitness with correlation |
| `MovingOptimumFitness` | Stabilizing selection with a moving optimum |
| `MovingOptimumSchedule` | Time-varying optimum (linear + sinusoidal) |
| `FrequencyDependentFitness` | Rare-allele advantage/disadvantage |
| `compute_trait_statistics()` | V_P, V_G, V_A, and heritability in the broad (H²) and narrow (h²) sense |

```cpp
// Alleles act on the trait; the population itself has NeutralFitness.
AdvancedSimulation<Pop> sim(pop, 42);
sim.set_trait_selection(AdditiveTraitModel{/*env_variance=*/0.5},
                        StabilizingTraitFitness{/*trait=*/0, /*optimum=*/5.0, /*Vs=*/10.0});
```

### Gene regulatory networks (`regulatory.hpp`)

Instead of adding up effects, the genome can hold a network in which genes switch each other on and off, after Wagner's model. The phenotype is what the levels of the genes settle at when the network runs; individuals whose network does not settle are unfit. Under selection for a constant phenotype, networks become robust to mutation:

```cpp
#include "genetics/gensim.hpp"
#include <iostream>
using namespace gensim;

int main() {
    RegulatoryNetwork network;
    network.genes = 8;                                  // 8 × 8 entries, one site each

    AlleleTable table;
    using Pop = Population<DenseHaplotypes, DFEMutation, MultiBreakpoint, NeutralFitness>;
    // A mutation puts a new random number in an entry: one in every tenth gamete.
    Pop pop(300, network.num_sites(), DFEMutation{0.1 / 64, NormalDFE{0.0, 1.0}, 0.5}, MultiBreakpoint{1.0}, NeutralFitness{}, table);

    std::mt19937_64 rng(2);
    NetworkFitness fitness;
    fitness.optimum = found_network(pop, network, 0.75, rng);      // everybody starts with one random network that settles

    AdvancedSimulation<Pop> sim(pop, 12);
    sim.set_trait_selection(network, fitness);
    for (int g = 0; g <= 300; g += 100) {
        const NetworkSummary now = summarize_networks(pop, network, 40, rng);
        std::cout << "Generation " << g << ": robustness " << now.robustness << ", settled " << now.settled << "\n";
        if (g < 300) sim.run(100);
    }
}
```

Robustness is the share of random changes of one entry that leave the phenotype as it is.

### Tree sequences for tskit (`tree_sequence.hpp`)

Record the complete genealogy of a run with all its mutations, and analyse it with [tskit](https://tskit.dev):

```cpp
sim.enable_tree_sequence();          // before running; does not change the results
sim.run(10000);
write_trees("out.trees", sim.tree_sequence());
```

```python
import msprime, tskit
ts = tskit.load("out.trees")
print(ts.diversity(), ts.first().draw_text())

# Add the ancestry before the start, if the run was too short for all lineages to meet
ts = msprime.sim_ancestry(initial_state=ts, population_size=500, recombination_rate=1e-3, model="dtwf")
```

From the command line: `gensim run settings.json --genotypes out.trees`.

### Epigenetic marks (`epigenetics.hpp`)

`Epimutation<Base>` is a mutation policy that adds marks at chosen sites: they arise far more often than mutations, are inherited, and are removed after some generations or lost by chance. A mark has an effect like a mutation, so a population with them can follow an environment that changes too fast for mutations. Here the optimum of a trait moves and stays; marks bring the trait most of the way in five generations, and mutations take their place later:

```cpp
#include "genetics/gensim.hpp"
#include <iostream>
using namespace gensim;

int main() {
    AlleleTable table;
    using Mut = Epimutation<DFEMutation>;
    using Pop = Population<DenseHaplotypes, Mut, MultiBreakpoint, NeutralFitness>;

    Mut mut;
    mut.base = DFEMutation{5e-5, FixedDFE{0.5}, 0.5};      // mutations: rare, each adds 0.5 to the trait
    for (SiteIndex s = 0; s < 10; ++s) mut.sites.push_back(s);
    mut.rate = 0.01;                                       // marks: 200 times as often, at ten sites,
    mut.lifetime = 8;                                      // removed after eight generations,
    mut.effect = 0.5;                                      // with the same effect

    Pop pop(400, 60, mut, MultiBreakpoint{2.0}, NeutralFitness{}, table);
    AdvancedSimulation<Pop> sim(pop, 43);
    sim.set_trait_selection(AdditiveTraitModel{}, StabilizingTraitFitness{0, 3.0, 1.0});    // the optimum is 3

    for (const Generation until : {5, 50, 300}) {
        sim.run(until - sim.generation());
        double by_marks = 0, by_mutations = 0;
        for (std::size_t h = 0; h < 800; ++h)
            for (SiteIndex s = 0; s < 60; ++s) {
                const AlleleID a = pop.storage().get(h, s);
                if (a != kRefAllele) (pop.mutation_policy().is_mark(a) ? by_marks : by_mutations) += table[a].sel_coeff;
            }
        std::cout << "Generation " << until << ": trait " << by_marks / 400 << " by marks, "
                  << by_mutations / 400 << " by mutations\n";
    }
}
```

With an optimum that keeps moving (`MovingOptimumFitness`), the trait of a population with marks stays nearer to it than with mutations alone. `mark_share_expected()` gives the share of marked copies where nothing selects.

### Variable mutation rates (`mutation_rate_map.hpp`)

Model mutation rate heterogeneity along the genome and region-specific DFEs.

| Component | Description |
|---|---|
| `MutationRateMap` | Piecewise-constant per-site mutation rates |
| `MutationTypeMap` | Region → mutation type (neutral, coding, regulatory) |
| `MappedMutation` | Mutation policy with variable rates |
| `RegionalDFEMutation` | Different DFEs in different genomic regions |

### Output formats (`output_formats.hpp`)

Export simulation data in standard formats for downstream analysis.

| Function | Format | Tools |
|---|---|---|
| `write_vcf()` | VCF 4.2 | bcftools, PLINK, GATK |
| `write_ms()` | Hudson's ms | Programs that read ms output |
| `write_plink()` | PED/MAP | PLINK |
| `write_eigenstrat()` | .geno/.snp/.ind | SmartPCA, EIGENSOFT |
| `write_genotype_matrix()` | Tab-separated dosage | R, Python, custom scripts |

---

## Design choices

| Decision | Rationale |
|---|---|
| **Policies as template parameters** | The compiler can inline policy calls and storage access. |
| **C++20 concepts** | Machine-readable interface contracts, better error messages, auto-validation of custom backends/policies. |
| **Double-buffered storage** | Parents are read-only while offspring are written. No aliasing issues, enables future lock-free parallel offspring production. `swap_buffers()` is O(1). |
| **Poisson-scattered mutations** | When μ·L ≪ 1 we avoid touching every site. Expected work is O(μ·L·2N) per generation. |
| **AlleleTable as external shared object** | Passed by reference, not copied, so several populations can share one table. |
| **Separate Dense / Sparse backends** | Dense is cache-friendly and uses memcpy; Sparse saves memory when few sites are polymorphic. User picks at compile time. |
| **Two simulation drivers** | `Simulation` for simplicity; `AdvancedSimulation` for full feature integration. No overhead when advanced features aren't used. |
| **Event hooks (not inheritance)** | `std::function` callbacks attached to named phases. Users inject behaviour without subclassing. |

---

## Where to extend

- **Custom storage backend**: implement any type satisfying `HaplotypeStorage` (and optionally `ElementAccessStorage` / `PointerAccessStorage`). Generic statistics, GC, LD, and Fst will work automatically.
- **Compressed haplotype blocks**: a run-length or PBWT-based backend satisfying the same concepts. There is none yet; `DenseHaplotypes` and `SparseVariants` are the two that exist.
- **Custom selection**: write any callable `(const vector<Fitness>&, RNG&) → size_t` and pass it to `AdvancedSimulation`.
- **Epistasis beyond pairs**: `EpistaticFitness` (`epistasis.hpp`) covers interactions between two alleles, and a gene regulatory network those within it. A fitness policy is any callable `(storage, individual, table) → fitness`, so one of your own can look at any number of sites.
- **Life histories beyond survival**: `set_survival()` (`life_history.hpp`) gives overlapping generations with survival and fecundity by age and fitness. The population size still comes from the demographic schedule, not from births and deaths, and survivors do not migrate: density dependence and adults that move need a loop of their own.
- **Environmental fluctuation**: `MovingOptimumFitness` and `Environment` (`niche.hpp`) cover an optimum that moves and an environment that the population changes. For anything else, change selection coefficients or the parameters of the fitness model in `on_pre_selection_mut`.
- **Other file formats**: VCF, ms, PLINK, EIGENSTRAT and tskit are written by `output_formats.hpp` and `tree_sequence.hpp`; add exporters there. Nothing reads genotypes back in except checkpoints (`serialization.hpp`).
- **Models for the web app**: see “Models” in the [Developer's Guide](DEVELOPERS_GUIDE.md#33-the-web-app).

---

## Several cores

A simulation runs on one thread unless you ask for more with `sim.set_threads(hardware_threads())`. Fitness is then computed and offspring are produced on several threads, in blocks that each have random numbers of their own: the results are the same for every number of threads. They differ from those without `set_threads()`, which are what earlier versions gave.

Expect a gain only for large populations, and a modest one: the work is mostly moving memory. On a 4-core laptop, 10,000 individuals × 10,000 sites take 137 ms per generation instead of 214 ms. Separate simulations, each with its own population and `AlleleTable`, can always run at the same time; the web app does this with replicates.

---

## License

gensim is open source under the [MIT License](LICENSE). You may use, change and redistribute it, also commercially, as long as you keep the copyright and licence notice.
