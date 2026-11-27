import csv
import importlib
import io
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import data
import gradient
import piecewise
import pr_enorm
import pr_linear
import simplex
from main import methods, run_methods, save_table


class MethodsTest(unittest.TestCase):
    def test_base_feasibility_and_linear_optimum(self):
        for name, method, _, _, ellipsoid in methods:
            with self.subTest(method=name):
                x, _ = method()
                self.assertTrue(data.check_constraints(x))
                if ellipsoid:
                    self.assertTrue(data.check_ellipsoid(x))
        for method in (simplex.solve, piecewise.solve):
            self.assertAlmostEqual(data.objective_linear(method()[0]), 15.29, places=7)

    def test_simplex_matches_greedy_on_random_problems(self):
        rng = np.random.default_rng(42)
        for n in (1, 4, 12):
            for _ in range(10):
                l = rng.uniform(0, 1, n)
                d = l + rng.uniform(0.1, 3, n)
                u = l + rng.uniform(0.1, 4, n)
                p = rng.uniform(1, 20, n)
                capacity = l.sum() + rng.uniform(0, (u-l).sum())
                with patch.multiple(data, l=l, d=d, u=u, p=p,
                                    C=capacity, names=list(map(str, range(n)))):
                    x, _ = simplex.solve()
                    y, _ = piecewise.solve()
                    self.assertTrue(data.check_constraints(x))
                    self.assertAlmostEqual(data.objective_linear(x),
                                           data.objective_linear(y), places=7)

    def test_gradient_optimality_conditions(self):
        x, _ = gradient.solve()
        grad = 2 * data.p * (x - data.d)
        free = (x > data.l + 1e-7) & (x < np.minimum(data.d, data.u) - 1e-7)
        multiplier = -grad[free].mean()
        np.testing.assert_allclose(grad[free] + multiplier, 0, atol=1e-7)
        self.assertTrue(np.all(grad[x <= data.l + 1e-7] + multiplier >= -1e-7))
        self.assertAlmostEqual(x.sum(), data.C, places=7)

    def test_projection_methods_on_symmetric_problem(self):
        with patch.multiple(data, l=np.zeros(2), d=np.full(2, 2.),
                            u=np.full(2, 3.), p=np.array([2., 1.]),
                            C=2., names=["A", "B"]):
            # Неактивный эллипсоид: формула (50) даёт [4/3, 2/3].
            x, iterations = pr_enorm.solve()
            np.testing.assert_allclose(x, [4/3, 2/3], atol=1e-8)
            self.assertEqual(iterations, 0)
            self.assertAlmostEqual(data.objective_norm(x), 16/9)
            offset = 1 / np.sqrt(2)
            np.testing.assert_allclose(pr_linear.solve()[0],
                                       [1+offset, 1-offset], atol=1e-8)

    def test_weighted_norm_active_ellipsoid_optimality(self):
        x, iterations = pr_enorm.solve()
        a, s = data.ellipsoid_parameters()
        w = data.p / np.mean(data.p)
        self.assertGreater(iterations, 0)
        self.assertTrue(data.check_constraints(x))
        self.assertTrue(data.check_ellipsoid(x))
        self.assertAlmostEqual(np.sum(((x-a)/s)**2), 1., places=7)
        # Условия ККТ достаточны для глобального минимума выпуклой задачи.
        grad = 2*w*(x-data.d)
        matrix = np.column_stack((np.ones(len(x)), 2*(x-a)/s**2))
        multipliers = np.linalg.lstsq(matrix, -grad, rcond=None)[0]
        self.assertGreaterEqual(multipliers[1], 0.)
        np.testing.assert_allclose(grad + matrix @ multipliers, 0., atol=1e-7)

    def test_norm_invariant_to_priority_scale(self):
        x, _ = pr_enorm.solve()
        value = data.objective_norm(x)
        with patch.object(data, "p", data.p * 7):
            np.testing.assert_allclose(pr_enorm.solve()[0], x, atol=1e-9)
            self.assertAlmostEqual(data.objective_norm(x), value)

    def test_linear_projection_criterion_matches_report(self):
        x, _ = pr_linear.solve()
        self.assertAlmostEqual(data.objective_projection_linear(x),
                               data.objective_linear(x))

    def test_invalid_and_boundary_capacity(self):
        with patch.object(data, "C", 0.):
            for _, method, *_ in methods:
                with self.assertRaises(ValueError):
                    method()
        for capacity in (float(data.l.sum()), float(np.minimum(data.d, data.u).sum()), 100.):
            with patch.object(data, "C", capacity):
                for method in (simplex.solve, piecewise.solve, gradient.solve):
                    self.assertTrue(data.check_constraints(method()[0]))
                with self.assertRaises(ValueError):
                    pr_linear.solve()
                with self.assertRaises(ValueError):
                    pr_enorm.solve()
        self.assertFalse(data.check_constraints(np.full(4, np.nan)))

    def test_csv_contains_all_methods_and_metrics(self):
        results = run_methods(repeats=1)
        with TemporaryDirectory() as directory:
            path = save_table(results, directory)
            with path.open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.reader(file, delimiter=";"))
            self.assertEqual(len(rows), 6)
            self.assertTrue(all(len(row) == 12 for row in rows))
            self.assertEqual([row[0] for row in rows[1:]], [r["name"] for r in results])

    def test_experiments_import_does_not_run_methods(self):
        import experiments
        with patch("main.run_methods", side_effect=AssertionError("Unexpected run")):
            with redirect_stdout(io.StringIO()) as output:
                importlib.reload(experiments)
        self.assertEqual(output.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
