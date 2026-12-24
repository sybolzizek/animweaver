import unittest
from unittest.mock import patch
import numpy as np
from operators.choreography import propose, choose, compose

stage = ([0, -5.355, 1.38], [0, 4.5, 0], [0, -1.14, 1.02])


class Branches(unittest.TestCase):
    def test_proposals(self):
        items = list(propose(*stage))
        self.assertEqual(len(items), 12)
        self.assertEqual({r[0] for _, r in items}, {-1, 0, 1})
        self.assertEqual([r for _, r in items], [r for _, r in propose(*stage)])
        self.assertNotEqual(items[0][1], next(propose(*stage, seed=22))[1])
        for recipe, (side, end, _) in items:
            t = recipe["times"]
            self.assertTrue(np.all(np.diff(t) > 0))
            self.assertEqual(len(t), len(recipe["controls"]))
            self.assertEqual(recipe["tip_event"][1], end)
            for foot, start, stop, _, _ in recipe["steps"]:
                self.assertTrue(0 <= start < stop <= t[-1])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            next(propose(stage[0], [0, 0, 0], stage[2]))
        with self.assertRaises(ValueError):
            next(propose(*stage, length=np.nan))
        with self.assertRaises(ValueError):
            compose(None, None, *stage, count=0)

    def test_diversity(self):
        pool = [
            (s, np.array([pos]), n)
            for n, (s, pos) in enumerate([(2, 0), (1.99, 0.01), (1, 3)])
        ]
        self.assertEqual([r[2] for r in choose(pool, 2)], [0, 2])
        self.assertEqual(len(pool), 3)

    def test_filter(self):
        metrics = dict(
            knee_gap=0.1,
            error=0.001,
            gap=0.04,
            margin=0.01,
            ik=0.001,
            floor=0.25,
            rest=0.01,
            speed=5,
            frame=3,
        )

        def fake(*args, **kwargs):
            return dict(
                solved=np.zeros((8, 10)),
                axis=np.zeros((8, 3)),
                tool=np.zeros((8, 3)),
                feet=np.zeros((8, 2, 3)),
            )

        with (
            patch("operators.choreography.carry_path", side_effect=fake),
            patch(
                "operators.choreography.measure",
                side_effect=[
                    dict(metrics, knee_gap=-0.01),
                    dict(metrics, margin=-0.01),
                    metrics,
                ],
            ),
        ):
            selected, log = compose(None, None, *stage, budget=3)
        self.assertEqual([x["candidate"] for x in selected], [2])
        self.assertEqual(sum("reject" in row for row in log), 2)

    def test_directed_choice(self):
        def generate(*args, **kwargs):
            for i in range(3):
                yield {"times": list(range(10 + i))}, (0, 1, i)

        def solve(*args, times, **kwargs):
            n = len(times)
            return dict(
                solved=np.zeros((n, 10)),
                axis=np.zeros((n, 3)),
                tool=np.zeros((n, 3)),
                feet=np.zeros((n, 2, 3)),
            )

        metrics = dict(
            knee_gap=0.1,
            error=0.001,
            gap=0.04,
            margin=0.01,
            ik=0.001,
            floor=0.25,
            rest=0.01,
            speed=5,
            frame=3,
        )
        with (
            patch("operators.choreography.carry_path", side_effect=solve),
            patch("operators.choreography.measure", return_value=metrics),
        ):
            choices, log = compose(
                None,
                None,
                *stage,
                budget=2,
                count=2,
                generator=generate,
                preference=lambda m, a: m["loft"],
            )
        self.assertEqual(len(log), 2)
        self.assertEqual([a["candidate"] for a in choices], [1, 0])
