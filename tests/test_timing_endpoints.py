"""Regression checks for the two timing endpoints in Table 2 and §4.3."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'revision'))


@unittest.skipUnless(sys.platform.startswith('linux'), 'Linux trial drivers')
class TestTimings(unittest.TestCase):
    def test_table_2(self):
        from verify_diagrams import TABLE, verify
        result = verify(TABLE)
        self.assertEqual(result['trials'], 210)
        self.assertEqual(result['timings']['first_returned'], 176)
        self.assertEqual(result['timings']['completed'], 163)
        self.assertLess(result['timings']['max_unfinished_first_abs'], 9e-16)

    def test_paired(self):
        from verify_diagrams import BENCHMARKS, verify_paired
        result = verify_paired(BENCHMARKS/'Two_BDD')
        self.assertEqual(result['first_returned'], 82)
        self.assertEqual(result['completed'], 78)

    def test_first_answers_after_batch_timeout(self):
        from verify_diagrams import METHODS, TABLE, endpoint_rows
        trials = [json.loads(line) for line in (TABLE/'core_6.jsonl').read_text().splitlines()]
        table = endpoint_rows(trials, METHODS, trials)
        cells = {(r['case'], r['method']): r for r in table}
        self.assertEqual(sum(r['exceeds_root_limit'] for r in table), 5)
        for case, method, count, median_s in [
            ('span12_3x36', 'sift', 2, 16.900),
            ('matched_overlap', 'separate', 3, 4.757),
            ('matched_distinct', 'branching', 3, 6.986),
            ('matched_distinct', 'fixed', 3, 5.202),
            ('matched_distinct', 'separate', 3, 2.550),
        ]:
            row = cells[case, method]
            self.assertEqual(row['first_returned'], count)
            self.assertEqual(round(row['first_s'], 3), median_s)
        self.assertEqual(cells['matched_distinct', 'separate']['completed'], 1)
        self.assertEqual(cells['matched_distinct', 'branching']['total_s'], '')
        early = next(x for x in trials if x['status'] == 'timeout' and 'first_s' in x)
        early['nominal'].reverse()
        with self.assertRaisesRegex(ValueError, 'first answer mismatch'):
            endpoint_rows(trials, METHODS, trials)
