"""Checks the .trees files of gensim with tskit and msprime (pip install tskit msprime).

    python tests/check_trees.py path/to/gensim

Exits non-zero on failure.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

import msprime
import numpy as np
import tskit

gensim = pathlib.Path(sys.argv[1]).resolve()
folder = pathlib.Path(tempfile.mkdtemp())


def run(settings, generations, name, events=(), options=()):
    """Run the same settings twice, for a .trees and a .vcf file, and give the last CSV rows."""
    file = folder / f"{name}.json"
    file.write_text(json.dumps({"settings": settings, "events": list(events)}))
    for kind in ("vcf", "trees"):
        out = subprocess.run([gensim, "run", file, "--generations", str(generations), "--every", str(generations),
                              "--genotypes", folder / f"{name}.{kind}", *options],
                             check=True, capture_output=True, text=True).stdout
    return out.splitlines()


def read_vcf(path):
    """{site: [allele ID of every haplotype]}, for a single chromosome."""
    sites = {}
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            continue
        field = line.split("\t")
        info = dict(x.split("=") for x in field[7].split(";"))
        ids = ["0"] + info["AID"].split(",")
        sites[int(field[1]) - 1] = [ids[int(a)] for g in field[9:] for a in g.split("|")]
    return sites


def check_genotypes(ts, vcf):
    for v in ts.variants():
        found = [v.alleles[g] for g in v.genotypes]
        expected = vcf.pop(int(v.site.position), ["0"] * ts.num_samples)
        # An allele may differ only where GC has replaced a fixed one by the reference.
        wrong = {(f, e) for f, e in zip(found, expected) if f != e}
        assert all(e == "0" for f, e in wrong) and len(wrong) <= 1, (v.site, wrong)
    assert not vcf


# A sample of the individuals: the same ones, with the same genotypes, in both formats.
run({"N": 100, "sites": 400, "mu": 2e-4, "demes": 2, "init_sites": 50, "replicates": 1}, 300, "sample",
    options=["--sample", "10"])
ts = tskit.load(folder / "sample.trees")
assert ts.num_samples == 20
assert sorted(ts.node(u).population for u in ts.samples()) == [ts.node(ts.samples()[0]).population] * 10 + [
    ts.node(ts.samples()[-1]).population] * 10
check_genotypes(ts, read_vcf(folder / "sample.vcf"))

# One population that changes in size, with selection.
rows = run({"N": 100, "sites": 400, "mu": 2e-4, "crossovers": 2, "frac_deleterious": 0.3, "init_sites": 50,
            "replicates": 1}, 500, "one",
           [{"gen": 100, "type": "bottleneck", "size": 10, "duration": 5},
            {"gen": 200, "type": "sweep", "s": 0.1, "copies": 3}])
ts = tskit.load(folder / "one.trees")
assert ts.num_samples == 200 and ts.num_individuals == 100 and ts.sequence_length == 400
assert ts.time_units == "generations" and ts.num_trees > 1
assert list(ts.individual(7).nodes) == [14, 15]
check_genotypes(ts, read_vcf(folder / "one.vcf"))
pi = float(rows[-1].split(",")[3])
assert abs(ts.diversity() - pi) < 1e-9, (ts.diversity(), pi)
assert min(m.metadata["s"] for m in ts.mutations()) < 0
assert all(m.time >= ts.node(m.node).time for m in ts.mutations())

# tskit agrees that it is simplified, sorted and has the right mutation parents.
tables = ts.dump_tables()
parents = tables.mutations.parent.copy()
tables.compute_mutation_parents()
assert np.array_equal(parents, tables.mutations.parent)
again = ts.simplify(keep_input_roots=True)
assert (again.num_nodes, again.num_edges, again.num_sites) == (ts.num_nodes, ts.num_edges, ts.num_sites)

# Too short for the lineages to meet: msprime can add the ancestry before the start.
run({"N": 200, "sites": 200, "mu": 0, "crossovers": 1, "replicates": 1}, 50, "short")
ts = tskit.load(folder / "short.trees")
assert max(t.num_roots for t in ts.trees()) > 1
full = msprime.sim_ancestry(initial_state=ts, population_size=200, recombination_rate=1 / 200,
                            model="dtwf", random_seed=1)
assert all(t.num_roots == 1 for t in full.trees()) and full.num_samples == 400

# Demes are populations.
rows = run({"N": 120, "demes": 3, "migration": 0.02, "sites": 300, "mu": 2e-4, "mating": "sexual",
            "replicates": 1}, 1000, "demes")
ts = tskit.load(folder / "demes.trees")
assert ts.num_populations == 3 and ts.individual(1).metadata == {"sex": "male"}
demes = [ts.samples(population=d) for d in range(3)]
assert [list(d[[0, -1]]) for d in demes] == [[0, 79], [80, 159], [160, 239]]
check_genotypes(ts, read_vcf(folder / "demes.vcf"))
within = np.mean(ts.diversity(demes))
between = np.mean(ts.divergence(demes, indexes=[(0, 1), (0, 2), (1, 2)]))
fst = float(rows[-1].split(",")[7])
assert abs(1 - within / between - fst) < 1e-9, (1 - within / between, fst)

print(f"tskit {tskit.__version__}: all checks passed")
