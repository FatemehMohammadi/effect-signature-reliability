# Effect-Signature Compilation for Network Reliability under Common-Cause Failures

Code and benchmark records for the paper. All comparisons use our own implementations. We did not run the original authors’ software.

## Check the published results

Run from the repository root on Linux with Python 3.12. The probability check uses only the standard library and the [Abilene topology](https://raw.githubusercontent.com/sk2/topologyzoo/master/sources/Abilene.graphml) from the Internet Topology Zoo.

```sh
sha256sum -c SHA256SUMS.txt
mkdir -p results/reproduction_runs
curl -fL https://raw.githubusercontent.com/sk2/topologyzoo/master/sources/Abilene.graphml -o results/reproduction_runs/Abilene.graphml
python3.12 revision/check_section4.py --abilene results/reproduction_runs/Abilene.graphml
```

The [checker](revision/check_section4.py) verifies the topology checksum, reconstructs the inputs and compares all 38,616 recorded probability pairs, including repeated calls. It uses integer arithmetic on the grids, enumeration on Abilene and the closed formula for Figure 2. It reports absolute differences after rounding the reference values to binary64.

See the [experiment guide](revision/README.md) for the tests, timings, software versions and rerun commands.

| Paper | Implementation | Results |
|---|---|---|
| Figure 2 and Appendix C | [Event trees](revision/event_tree_diagnostics.py) | [Rational and binary64 checks](results/revision/Event_Tree/figure2_rational_checks.csv) |
| Table 1 | [Branching](src/branch_effects.py), [assignment tree](src/tree_engine.py), [arithmetic circuits](src/engine.py) | [Six paired trials per workload](results/revision/Benchmarks/Span12/) |
| Table 2 | [Fixed and Sift](src/baselines.py), [Separate and Paired](revision/cause_diagrams.py) | [First answers and batches](results/revision/Benchmarks/Cause_Diagrams/timings.csv) |
| Section 4.3 | [Mo and Xing](revision/mo_xing.py), [Onaka et al.](revision/onaka.py), [reduced version](revision/two_bdd.py) | [Single root](results/revision/Benchmarks/Mo_Xing/), [two diagrams](results/revision/Benchmarks/Two_BDD/), [100 causes](results/revision/Benchmarks/Onaka/) |
| Section 4.4 | [Bayesian network](revision/benchmark_bn.py) | [Factor sizes and timings](results/revision/Benchmarks/Bayesian_Network/bn_summary.csv) |
| Section 5 | [Caribbean analysis](revision/verify_caribbean.py), [hazard placement](src/hazard_hosting.py) | [Required inputs](revision/README.md#caribbean-study) |

## Data

The [NOAA/NHC storm records](https://www.nhc.noaa.gov/data/) are included with their [retrieval record](data/hurdat_v3/source/retrieval.json). See [NOAA’s terms](https://www.nhc.noaa.gov/disclaimer.shtml). The study uses a regional clip of [Natural Earth](https://www.naturalearthdata.com/about/terms-of-use/) 1:50m Land, version 4.1.0, in the public domain.

Section 5 also requires the study extract of the [TeleGeography Submarine Cable Map](https://www.submarinecablemap.com/) dated 30 October 2026. Permission to redistribute the extract has not been established. The catalogue, landing coordinates, cable memberships, network, exposure records and Caribbean outputs, including timing logs and figures, are excluded. [TeleGeography’s map citation policy](https://www2.telegeography.com/cite-telegeography-map) distinguishes public maps from the underlying database.

No software licence is specified for the study code. Third-party materials retain their own terms.
