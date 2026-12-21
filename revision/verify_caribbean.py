#!/usr/bin/env python3
"""Replay the Caribbean study from the original, locally held catalogue."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
H = Path('data/hurdat_v3')
TRACK = H / 'source/hurdat2-1851-2025-092326.txt'
MODEL = Path('data/realistic_v2/caribbean.json')
FACTS = MODEL.with_name('catalog_facts.json')
DECISIONS = 'hurdat_v3_decisions.jsonl'
SUMMARY = 'hurdat_v3_decision_summary.json'
STABILITY = 'hurdat_v3_season_stability.json'


def read(path):
    return json.loads(path.read_text())


def check(ok, label):
    if not ok:
        raise ValueError(f'Check failed for {label}')


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def compare_branching(folder, records):
    """Check both weather laws by compiling one categorical circuit per design."""
    from branch_effects import compile_branch_effects
    from model import Instance
    from scenario_queries import prune_relevant, with_access_design

    network = Instance.load(folder / MODEL)
    designs = read(folder / H / 'candidate_regions.json')['designs']
    catalogs = read(folder / H / 'caribbean_catalog.json')['catalogs']
    errors = {'joint_R': 0., 'joint_U': 0., 'independent_weather_R': 0.,
              'independent_weather_U': 0.}
    count = 0
    for design in designs:
        inst, keep = prune_relevant(with_access_design(
            network, design['source_landings'], design['target_landings']))
        # Project the six catalogues onto the same retained edges. Counts
        # stay integral until the weights are supplied to the circuit.
        masses = {}
        for split in ('train', 'heldout'):
            for t in (34, 50, 64):
                cat = catalogs[f'{split}_{t}kt_known']
                counts = Counter()
                for outcome in cat['outcomes']:
                    disabled = set(outcome['disabled_edges'])
                    mask = tuple(i for i, e in enumerate(keep) if e in disabled)
                    counts[mask] += outcome['count']
                check(sum(counts.values()) == cat['denominator'], 'slots')
                masses[split, t] = counts
        support = sorted(set().union(*masses.values()))
        check(support[0] == (), 'empty exposure')
        # Pool counts only to define the circuit's support. Each query
        # below sets every weight from its own period and threshold.
        pooled = sum(masses.values(), Counter())
        hazard = dict(id='weather', supports=support[1:],
                      probabilities=[Fraction(pooled[m], pooled.total()) for m in support])
        solver = compile_branch_effects(inst, hazards=[hazard], layout='minfill_first',
                    state_limit=500_000, signature_limit=200_000,
                    operation_limit=20_000_000, gate_limit=5_000_000)
        keys, = solver.categorical_groups
        landing = {r: {i for i, edge in enumerate(inst.edges) if r in edge.risks}
                   for r in inst.risks if r.startswith('landing:')}
        for row in records:
            if row['design_id'] != design['id']:
                continue
            counts = masses[row['split'], row['threshold_kt']]
            slots = sum(counts.values())
            edge_q, cable_q, site_q = row['rates']
            values = {'p:' + e.id: 1. if e.id.startswith('__access_') else 1. - edge_q
                      for e in inst.edges}
            values.update({'q:' + r: site_q if r in landing else cable_q for r in inst.risks})
            values.update({k: counts[m] / slots for k, m in zip(keys, support, strict=True)})
            joint = solver.evaluate(values)
            # Replace simultaneous exposure by independent site events.
            values.update({k: float(i == 0) for i, k in enumerate(keys)})
            for r, edges in landing.items():
                affected = 0
                for m, n in counts.items():
                    if edges.intersection(m):
                        check(edges.issubset(m), 'partial site exposure')
                        affected += n
                values['q:' + r] = 1. - (1. - site_q) * (1. - affected / slots)
            independent = solver.evaluate(values)
            for name, result, prefix in [('joint', joint, ''),
                                         ('independent_weather', independent, 'independent_weather_')]:
                for tag, field, value in zip(('R', 'U'), ('reliability', 'unreliability'), result):
                    delta = abs(value - row[prefix + field])
                    check(delta < 1e-12, (name, field, design['id']))
                    errors[name + '_' + tag] = max(errors[name + '_' + tag], delta)
                count += 1
        print('Checked branching for', design['id'], file=sys.stderr, flush=True)
        del solver
    check(count == 1080, 'branching query count')
    return {'probability_pairs': count, 'max_absolute_errors': errors}


def run(folder, script, *args):
    env = dict(os.environ, PYTHONPATH=str(folder / 'src') + os.pathsep +
               os.environ.get('PYTHONPATH', ''), PYTHONHASHSEED='0',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
    subprocess.run([sys.executable, script, *args], cwd=folder, env=env,
                   stdout=sys.stderr, check=True)


def prepare(folder, facts):
    from realistic_cases import build_case, select_terminal_pairs

    hashes = read(ROOT / 'revision/input_hashes.json')
    for path, key in [(facts, FACTS), (ROOT / TRACK, TRACK)]:
        check(hashlib.sha256(path.read_bytes()).hexdigest() == hashes[str(key)], key)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    (folder / 'tables').mkdir()
    (folder / 'results').mkdir()
    (folder / FACTS.parent).mkdir(parents=True)
    shutil.copyfile(facts, folder / FACTS)
    shutil.copytree(ROOT / H / 'source', folder / H / 'source')
    for name, digest in hashes.items():
        check(hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name)
    shutil.copytree(ROOT / 'tests', folder / 'tests', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copyfile(ROOT / 'revision/natural_earth_land_caribbean.json',
                    folder / 'coastline.json')
    for part in ('experiments', 'src', 'revision'):
        (folder / part).mkdir()
        for source in (ROOT / part).glob('*.py'):
            shutil.copyfile(source, folder / part / source.name)

    model, _ = build_case(read(folder / FACTS), 'caribbean')
    pairs = select_terminal_pairs(model, count=6)
    model['s'], model['t'] = pairs[0]
    model['metadata']['terminal_pairs'] = pairs
    (folder / MODEL).write_text(json.dumps(model, indent=2) + '\n')
    run(folder, 'experiments/prepare_hurdat_v3.py')
    return hashes


def decisions(folder):
    run(folder, 'experiments/run_hurdat_pilot_v3.py', 'decisions')
    records = rows(folder / 'results' / DECISIONS)
    check(len(records) == 540, DECISIONS)
    return records


def diagnostics(folder):
    def audit(name, *extra):
        run(folder, f'revision/{name}.py', '--repo', '.', '--out', 'tables', *extra)

    def training():
        run(folder, 'experiments/run_hurdat_pilot_v3.py', 'stability')
        stability = read(folder / 'results' / STABILITY)
        audit('audit_archived_storm')
        return len(stability['rows']), len(stability['selections'])

    def heldout():
        audit('audit_heldout', '--timestamps', H / 'timestamps.jsonl.gz',
              '--footprints', H / 'footprints.json')
        audit('audit_storm_diagnostics', '--tables', 'tables', '--rebuild')

    def vulnerability():
        audit('audit_vulnerability', '--model', MODEL, '--catalogue', H / 'caribbean_catalog.json',
              '--candidates', H / 'candidate_regions.json')
        audit('sensitivity_fragility', '--inputs', '.')

    def cadence():
        audit('audit_cadence', '--audit-dir', 'revision', '--model', MODEL,
              '--catalog', H / 'caribbean_catalog.json', '--hurdat', TRACK)

    return training, heldout, vulnerability, cadence


def verify(facts, folder, jobs):
    from concurrent.futures import ThreadPoolExecutor

    sys.path.insert(0, str(ROOT / 'src'))
    hashes = prepare(folder, facts)
    records = decisions(folder)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        tasks = [pool.submit(f) for f in diagnostics(folder)]
        comparison = pool.submit(compare_branching, folder, records)
        (cases, rankings), *_ = [task.result() for task in tasks]
        result = comparison.result()
    run(folder, 'revision/audit_designs.py')
    run(folder, 'revision/plot_caribbean_flagship.py', '--repo', '.',
        '--basemap', 'coastline.json', '--output', 'figure3.pdf')
    run(folder, 'revision/plot_heldout.py', 'tables', 'figure4.pdf')
    return dict(sha256=hashes, decision_rows=len(records), training_omission_rows=cases,
                training_omission_rankings=rankings, branching=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--facts', type=Path, required=True, help='Local original catalog_facts.json')
    parser.add_argument('--work', type=Path, required=True, help='New private directory outside the repository')
    parser.add_argument('--jobs', type=int, default=1, choices=range(1, 6))
    args = parser.parse_args()
    facts, work = args.facts.resolve(), args.work.resolve()
    if not facts.is_file():
        parser.error('Supply the original catalogue file from separate storage.')
    if work.is_relative_to(ROOT) or facts.is_relative_to(ROOT):
        parser.error('Keep the catalogue and generated files outside the repository.')
    if work.exists():
        parser.error('Choose an unused directory for --work.')
    report = json.dumps(verify(facts, work, args.jobs), indent=2, allow_nan=False)
    (work / 'checks.json').write_text(report + '\n')
    print(report)
