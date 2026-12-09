import unittest

from assignment_report import FIGURES, dimension_stats, series_specs, summarize
from benchmark import ASSIGNMENT_CONFIGS, PREFERRED, assignment_experiments
from generate_datasets import suite


def datasets():
    return [dict(dataset_id=f"n{n:04d}-{variant}", dimension=n, size_bytes=16 + 8 * n * n,
                 seed=n * 10 + variant) for n, variant in suite()]


class AssignmentTests(unittest.TestCase):
    def test_full_sweep(self):
        rows = list(assignment_experiments(datasets(), 5, 3))
        self.assertEqual(len(rows), 8398)
        pairs = {(impl, workers) for impl, counts in ASSIGNMENT_CONFIGS.items() for workers in counts}
        self.assertEqual(len(pairs), 17)
        self.assertEqual(len({(e['dataset_id'], impl, workers) for e, impl, workers, *_ in rows}), 1700)
        self.assertEqual(len(FIGURES), 11)
        self.assertNotIn(('Sequential', 1), series_specs(None, 'speedup', PREFERRED))

    def test_dataset_specific_speedup_efficiency_and_missing_results(self):
        rows = [dict(dataset_id=dataset, implementation=impl, workers=workers, repetition=rep,
                     execution_status=status, verification_status='passed' if status == 'ok' else 'not_run',
                     seconds=seconds, verification_method='full', verification_error=1e-14)
                for dataset, impl, workers, rep, status, seconds in (
                    ('n0008-1', 'Sequential', 1, 1, 'ok', 8.0),
                    ('n0008-1', 'Sequential', 1, 2, 'ok', 12.0),
                    ('n0008-2', 'Sequential', 1, 1, 'ok', 20.0),
                    ('n0008-1', 'MPI', 4, 1, 'ok', 2.0),
                    ('n0008-1', 'MPI', 4, 2, 'timeout', None),
                    ('n0008-2', 'MPI', 4, 1, 'ok', 2.0),
                    ('n0008-1', 'OpenMP', 2, 1, 'unsupported', None),
                    ('n0008-1', 'CUDA', 256, 1, 'ok', 1.0),
                )]
        summary, _ = summarize(datasets(), rows, 5, 3, PREFERRED)
        groups = {(r['dataset_id'], r['implementation'], r['workers']): r for r in summary}
        mpi = groups['n0008-1', 'MPI', 4]
        self.assertEqual((mpi['speedup'], mpi['efficiency_pct'], mpi['verified'], mpi['pending'], mpi['timeouts']),
                         (4, 100, 1, 3, 1))
        seq = groups["n0008-1", "Sequential", 1]
        self.assertEqual((seq["min_seconds"], seq["median_seconds"], seq["max_seconds"]), (8, 10, 12))
        self.assertEqual(dimension_stats(summary, "MPI", 4, "speedup"), {8: (7, 4, 10, 2)})
        self.assertEqual(groups['n0008-2', 'MPI', 4]['speedup'], 10)
        self.assertIsNone(groups['n0008-1', 'OpenMP', 2]['mean_seconds'])
        self.assertIsNone(groups['n0008-1', 'CUDA', 256]['efficiency_pct'])
        self.assertIsNone(groups['n4096-1', 'CUDA', 256]['speedup'])
