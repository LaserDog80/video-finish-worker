import unittest

import numpy as np

from finish_clip import route_temporal_pulse
from repairs import apply_window, normalize_repair_step


class RecipeTests(unittest.TestCase):
    def test_temporal_route(self):
        step = {"id": "repair.temporal_pulse", "parameters": {"coherent_pulse": True}}
        other = {"id": "repair.conform"}
        recipe = {"repairs": [other, step]}
        routed = route_temporal_pulse(recipe)
        self.assertEqual(routed["repairs"], [other])
        self.assertEqual(routed["repair"], step["parameters"])
        self.assertEqual(len(recipe["repairs"]), 2)
        for bad in [{"repairs": [step, step]}, {"repairs": [step, other]},
                    {"repair": {}, **recipe}, {"repairs": [dict(step, version=2)]},
                    {"repairs": [dict(step, parameters={"coherent_pulse": "false"})]}]:
            with self.assertRaises(ValueError):
                route_temporal_pulse(bad)

    def test_explicit_parameters(self):
        for name, kwargs in [('deflicker', dict(offsets=[-8, 0, 8])),
                             ('chroma_balance', dict(cb=-4, cr=2)),
                             ('pse_attenuate', dict(amount=0.5, fade_frames=1))]:
            params = dict(kwargs, start_frame=3, end_frame=5)
            step = {"id": "repair." + name, "parameters": params}
            op = normalize_repair_step(step)
            y = np.full((2, 4), 800, np.uint16)
            uv = np.full((2, 2, 2), 560, np.uint16)
            self.assertEqual(apply_window(y, uv, op, 2)[0][0, 0], 800)
            a, b = apply_window(y, uv, op, 3)
            self.assertFalse(np.array_equal(a, y) and np.array_equal(b, uv))
            with self.assertRaises(ValueError):
                normalize_repair_step(dict(step, parameters=dict(params, end_frame=1)))
            with self.assertRaises(ValueError):
                normalize_repair_step(dict(step, parameters=dict(params, unknown=4)))
