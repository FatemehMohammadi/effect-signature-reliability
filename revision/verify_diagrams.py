"""Check the archived diagram comparisons. Optionally recompute the probabilities."""
import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path
from statistics import median
import tempfile

from benchmark_diagrams import ABILENE, CASES, METHODS, ROOT, load_case, sha, summarize, vectors
from benchmark_two_bdd import METHODS as PAIRED_METHODS, order, TABLE

BENCHMARKS = TABLE.parent


def need(test, item):
    if not test:
        raise ValueError(item)


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def endpoint_rows(records, methods, reference):
    """Include every recorded first answer, even if a later query timed out."""
    rows = []
    for case in CASES:
        ref = [x for x in reference if x['case'] == case and x['status'] == 'ok']
        need(ref, f'no completed Table 2 reference for {case}')
        for method in methods:
            trials = [x for x in records if x['case'] == case and x['method'] == method]
            first, batches, errors = [], [], []
            for x in trials:
                need(x['graph'] == ref[0]['graph'] and x['queries'] == ref[0]['queries'], case)
                need(x['status'] in {'ok', 'timeout', 'limit'}, 'status')
                need(('first_s' in x) == ('nominal' in x), 'missing first answer or time')
                if x['status'] == 'ok':
                    need(x['first_s'] <= x['total_s'] and len(x['probabilities']) == 101
                         and x['probabilities'][0] == x['nominal'], 'batch')
                    batches.append(x['total_s'])
                if 'first_s' not in x:
                    continue
                need(0 <= x['build_s'] <= x['first_s'], 'first answer time')
                r, u = x['nominal']
                need(min(r, u) >= 0 and abs(r + u - 1) <= 1e-10, 'first answer mass')
                first.append(x['first_s'])
                if x['status'] != 'ok':
                    others = [q for q in ref if q['method'] != method]
                    for q in others or ref:
                        r0, u0 = q['probabilities'][0]
                        need(abs(r-r0) <= 2e-10 and abs(u-u0) <= 1e-12, 'first answer mismatch')
                        errors.extend((abs(r-r0), abs(u-u0)))
            k = ref[0]['causes']
            rows.append(dict(case=case, method=method, causes=k, attempts=len(trials),
                             first_returned=len(first), first_s=median(first) if first else '',
                             completed=len(batches), total_s=median(batches) if batches else '',
                             max_unfinished_first_abs=max(errors, default=''),
                             exceeds_root_limit=int(method == 'separate' and 2**k > 5_000_000)))
    return rows


def timings(folder, records, methods, write):
    reference = [json.loads(line) for line in (TABLE/'core_6.jsonl').read_text().splitlines()]
    rows = endpoint_rows(records, methods, reference)
    table = folder / 'timings.csv'
    if write:
        with table.open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    with table.open(newline='') as f:
        need(list(csv.DictReader(f)) == [{k: str(v) for k, v in x.items()} for x in rows], table)
    return dict(first_returned=sum(x['first_returned'] for x in rows),
                completed=sum(x['completed'] for x in rows),
                max_unfinished_first_abs=max((x['max_unfinished_first_abs'] for x in rows
                                              if x['max_unfinished_first_abs'] != ''), default=None))


def check_grids():
    counts = {}
    for case in ('matched_overlap', 'matched_distinct'):
        network = load_case(case, ROOT, None)
        counts[case] = sum(bool(edge.risks) for edge in network.edges)
    need(counts == {'matched_overlap': 15, 'matched_distinct': 45}, 'affected links')
    path = BENCHMARKS/'Vertex_Causes/trials.jsonl'
    widths = Counter()
    for line in path.read_text().splitlines():
        trial = json.loads(line)
        if trial['method'] == 'branching':
            stats = trial['stats']
            widths[trial['links'], stats['physical_frontier_max'], stats['max_signature_product']] += 1
    need(widths == {(197, 6, 16): 3, (199, 7, 30): 3, (202, 8, 48): 3}, 'grid widths')
    return dict(affected_links=counts, links_b_M=sorted(widths))


def verify_paired(folder, write=False):
    for name, value in json.loads((folder/'environment.json').read_text())['sha256'].items():
        need(sha(ROOT/name) == value, name)
    records = [json.loads(line) for line in (folder/'trials.jsonl').read_text().splitlines()]
    need([(x['case'], x['method'], x['rep']) for x in records] == list(order()), 'paired trials')
    return timings(folder, records, PAIRED_METHODS, write)


def verify(out, abi=None, write=False):
    env = json.loads((out/'environment.json').read_text())
    for name, value in env['sha256'].items():
        need(sha(ROOT/name) == value, name)
    need(env['abilene_sha256']==ABILENE, 'Abilene digest')
    records = []
    for core in env['cores']:
        for line in (out/f'core_{core}.jsonl').read_text().splitlines():
            row = json.loads(line)
            need(row['core']==core, 'CPU mismatch')
            records.append(row)
    keys = [(x['case'], x['method'], x['rep']) for x in records]
    need(Counter(keys)==Counter(itertools.product(CASES, METHODS, range(env['replicates']))),
         'incomplete trial list')
    for x in records:
        need(x['status'] in {'ok','timeout','limit'}, 'unknown status')
        if x['status']=='ok':
            need(0 <= x['build_s'] <= x['first_s'] <= x['total_s'], 'timing')
            need(x['stage']=='complete' and x['probabilities'][0]==x['nominal'], 'first answer')
            need(len(x['probabilities'])==101, 'batch length')
            for r,u in x['probabilities']:
                need(0<=r<=1+1e-10 and 0<=u<=1+1e-10 and abs(r+u-1)<=1e-10,'mass')
    with tempfile.TemporaryDirectory() as tmp:
        summarize(records, Path(tmp))
        for filename in ('agreement.csv','summary.csv'):
            with (Path(tmp)/filename).open() as a, (out/filename).open() as b:
                need(list(csv.reader(a)) == list(csv.reader(b)),filename)
    result = dict(trials=len(records), outcomes=dict(Counter(x['status'] for x in records)))
    result['timings'] = timings(out, records, METHODS, write)
    if abi:
        from branch_effects import compile_branch_effects
        need(sha(abi)==ABILENE, 'Abilene file')
        result['untimed_branching_check'] = {}
        for case in CASES:
            model = load_case(case, ROOT, abi)
            qs = list(vectors(model))
            solver = compile_branch_effects(model, layout='minfill_first', state_limit=500000,
                        signature_limit=200000,operation_limit=20_000_000,gate_limit=5_000_000)
            reference = [solver.evaluate(p) for p in qs]
            nr, dr, du = 0, 0., 0.
            for x in records:
                if x['case']!=case:
                    continue
                need(x['graph']==digest(model.data) and x['queries']==digest(qs),case)
                actual = x.get('probabilities',[x['nominal']] if 'nominal' in x else [])
                for (r,u),(r0,u0) in zip(actual,reference):
                    nr += 1
                    need(abs(r-r0)<2e-10 and abs(u-u0)<1e-12,case)
                    dr,du = max(dr,abs(r-r0)), max(du,abs(u-u0))
            result['untimed_branching_check'][case] = dict(pairs_checked=nr,max_R=dr,max_U=du)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--archive', type=Path, help='Table 2 trial directory')
    group.add_argument('--paired', type=Path, help='Paired two-diagram trial directory')
    parser.add_argument('--write-timings', action='store_true',
                        help='Create timings.csv in a new trial directory.')
    parser.add_argument('--replay',type=Path,metavar='ABILENE_GRAPHML',
                        help='Also rebuild all inputs and recompute all 101 answers without a time cap.')
    args=parser.parse_args()
    if args.write_timings and not (args.archive or args.paired):
        parser.error('specify --archive or --paired to write a table')
    if args.paired:
        if args.replay:
            parser.error('--replay requires the Table 2 trials')
        result = verify_paired(args.paired, args.write_timings)
    else:
        result = verify(args.archive or TABLE, args.replay, args.write_timings)
        if not args.archive:
            result['paired_timings'] = verify_paired(BENCHMARKS/'Two_BDD')
            result['grids'] = check_grids()
    print(json.dumps(result, indent=2))
