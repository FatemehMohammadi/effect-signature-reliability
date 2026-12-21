# Effect-Signature Compilation for Network Reliability under Common-Cause Failures

Code and benchmark records for the paper. All comparisons use our own implementations. We did not run the original authors’ software.

## Check Figure 2, the grids and Abilene

Run from the repository root on Linux with Python 3.12. The probability check uses only the standard library and the [Abilene topology](https://raw.githubusercontent.com/sk2/topologyzoo/master/sources/Abilene.graphml) from the Internet Topology Zoo.

```sh
sha256sum -c SHA256SUMS.txt
mkdir -p results/reproduction_runs
curl -fL https://raw.githubusercontent.com/sk2/topologyzoo/master/sources/Abilene.graphml -o results/reproduction_runs/Abilene.graphml
python3.12 revision/check_section4.py --abilene results/reproduction_runs/Abilene.graphml
```

The [checker](revision/check_section4.py) verifies the topology checksum, reconstructs the inputs and compares 38,616 recorded probability pairs for these experiments, including repeated calls. It uses integer arithmetic on the grids, enumeration on Abilene and the closed formula for Figure 2. It reports absolute differences after rounding the reference values to binary64.

For Interoute and UsCarrier, [download the two GraphML files and run the separate check](revision/README.md#interoute-and-uscarrier). It compares the 7,878 pairs returned in 78 completed trials with a rational calculation. The archive also records six timeouts. All three backbone networks use hypothetical failures.

See the [experiment guide](revision/README.md) for the tests, timings, software versions and rerun commands.

| Paper | Implementation | Results |
|---|---|---|
| Figure 2 and Appendix C | [Event trees](revision/event_tree_diagnostics.py) | [Rational and binary64 checks](results/revision/Event_Tree/figure2_rational_checks.csv) |
| Table 1 | [Branching](src/branch_effects.py), [assignment tree](src/tree_engine.py), [arithmetic circuits](src/engine.py) | [Six paired trials per workload](results/revision/Benchmarks/Span12/) |
| Table 2 | [Fixed and Sift](src/baselines.py), [Separate and Paired](revision/cause_diagrams.py) | [First answers and batches](results/revision/Benchmarks/Cause_Diagrams/timings.csv) |
| Section 4.3 | [Mo and Xing](revision/mo_xing.py), [Onaka et al.](revision/onaka.py), [reduced version](revision/two_bdd.py) | [Single root](results/revision/Benchmarks/Mo_Xing/), [two diagrams](results/revision/Benchmarks/Two_BDD/), [100 causes](results/revision/Benchmarks/Onaka/) |
| Section 4.3 | [Interoute and UsCarrier](revision/benchmark_topologies.py), [rational check](revision/check_topologies.py) | [Trials, times and errors](results/revision/Benchmarks/Topologies/) |
| Section 4.4 | [Bayesian network](revision/benchmark_bn.py) | [Factor sizes and timings](results/revision/Benchmarks/Bayesian_Network/bn_summary.csv) |
| Section 5 | [Caribbean analysis](revision/verify_caribbean.py), [sampling intervals](revision/audit_cadence_reselection.py), [hazard placement](src/hazard_hosting.py) | [Required inputs](revision/README.md#caribbean-study) |

## Data

The [NOAA/NHC storm records](https://www.nhc.noaa.gov/data/) are included with their [retrieval record](data/hurdat_v3/source/retrieval.json). See [NOAA’s terms](https://www.nhc.noaa.gov/disclaimer.shtml). The study uses a regional clip of [Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/) 1:50m Land, version 4.1.0, in the public domain.

Figure 3(a) uses the Natural Earth coastline. The eight candidate sites in Figure 3(b) were identified from [TeleGeography](https://www2.telegeography.com/), *Submarine Cable Map*, [submarinecablemap.com](https://www.submarinecablemap.com/), retrieved 30 October 2026 [22]. The site selections and probabilities in panels (b) and (c) are calculated in the study.

TeleGeography makes its [public maps and screenshots](https://www2.telegeography.com/cite-telegeography-map) available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). It offers the [underlying geocoded data](https://www2.telegeography.com/license-geocoded-map-data) under a separate annual licence.

Reproducing the Caribbean calculations requires authorised access to the exact 30 October extract. The [verification script](revision/verify_caribbean.py) checks its SHA-256 digest. The repository excludes the extract, landing coordinates, cable memberships, reconstructed network, exposure records and Caribbean outputs, including timing logs and figures.

No software licence is specified for the study code. Third-party materials retain their own terms.
