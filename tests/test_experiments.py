import unittest
import numpy as np
import data
import gradient
from experiments import (capacity_experiment, convergence_experiment,
                         problem_data, quadratic_reference,
                         scaling_experiment, section_geometry)


class ExperimentsTest(unittest.TestCase):
    def test_capacity_plans_are_feasible_monotone_and_restore_data(self):
        original = data.C
        capacities, plans = capacity_experiment(points=10)
        self.assertEqual(data.C, original)
        self.assertTrue(np.all(np.diff(plans, axis=0) >= -1e-9))
        self.assertTrue(np.all(plans >= data.l-1e-9))
        self.assertTrue(np.all(plans <= np.minimum(data.d, data.u)+1e-9))
        self.assertTrue(np.all(plans.sum(axis=1) <= capacities+1e-9))
        np.testing.assert_allclose(plans[0], data.l)
        np.testing.assert_allclose(plans[-1], np.minimum(data.d, data.u))
        i = np.flatnonzero(capacities == original)[0]
        np.testing.assert_allclose(plans[i], [0.058, 3., 5., 1.942])

    def test_step_histories_reach_independent_quadratic_optimum(self):
        expected = quadratic_reference()
        for curve in convergence_experiment():
            np.testing.assert_allclose(curve["x"], expected, atol=1e-8)
            self.assertEqual(len(curve["gaps"]), curve["iterations"]+1)
            self.assertGreater(curve["gaps"][0], curve["gaps"][-1])
        history = []
        x, iterations = gradient.solve(history=history)
        np.testing.assert_allclose(history[0], data.l)
        np.testing.assert_allclose(history[-1], x)
        self.assertEqual(len(history), iterations+1)
        for start in (data.l, data.u, data.d):
            np.testing.assert_allclose(gradient.solve(x0=start)[0], expected, atol=1e-8)

    def test_temporary_data_restored_after_failure(self):
        original = data.C
        with self.assertRaises(RuntimeError):
            with problem_data(C=20.):
                raise RuntimeError("test")
        self.assertEqual(data.C, original)

    def test_scaling_uses_feasible_shared_tasks_and_restores_base(self):
        old_l, old_names, old_C = data.l, data.names, data.C
        for n, results in scaling_experiment(dimensions=(10,), repeats=1):
            self.assertTrue(all(len(r["x"]) == n and r["feasible"] for r in results))
            self.assertTrue(all(r["ellipsoid"] for r in results[-2:]))
            self.assertAlmostEqual(results[0]["quality"], results[1]["quality"], places=7)
        self.assertIs(data.l, old_l)
        self.assertIs(data.names, old_names)
        self.assertEqual(data.C, old_C)

    def test_section_points_belong_to_same_plane(self):
        g = section_geometry()
        for key in ("linear", "inner", "outer"):
            self.assertAlmostEqual(g[key].sum(), g["total"])
        for key in ("linear", "inner"):
            self.assertTrue(np.all(g[key] >= g["lower"]-1e-9))
            self.assertTrue(np.all(g[key] <= g["upper"]+1e-9))
        self.assertAlmostEqual(np.sum(((g["inner"]-g["center"])/g["axes"])**2), 1.)
        self.assertAlmostEqual(np.sum(((g["outer"]-g["outer_center"])/g["outer_axes"])**2), 1.)
        p = data.p[g["indices"]]
        self.assertGreaterEqual(p@g["linear"] + 1e-9, p@g["inner"])
        for x in (g["lower"][0], g["upper"][0]):
            for y in (g["lower"][1], g["upper"][1]):
                self.assertLessEqual(np.sum(((np.array([x,y])-g["outer_center"])/g["outer_axes"])**2), 1.+1e-9)


if __name__ == "__main__":
    unittest.main()
