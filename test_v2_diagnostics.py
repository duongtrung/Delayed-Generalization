import unittest

from v2.diagnostics import adamw_check, nuisance_pulse


class SyntheticMechanisms(unittest.TestCase):
    def test_population_mse_has_both_effect_signs(self):
        for initial, expected in ((1.0, (0.960932, 0.682970)), (0.1, (0.009770, 0.020688))):
            self.assertEqual(tuple(round(nuisance_pulse(initial, d), 6) for d in (.02, .20)), expected)

    def test_cloned_adamw_step_and_monitor_derivatives(self):
        result = adamw_check()
        self.assertLess(result["max_absolute_one_step_error"], 1e-14)
        self.assertEqual(result["zero_decay_bias_difference"], 0)
        self.assertAlmostEqual(result["relative_pure_shrink_factor"], .9802, places=4)
        negative, positive = result["monitor_derivatives"]
        self.assertLess(negative["analytic"], 0)
        self.assertGreater(positive["analytic"], 0)
