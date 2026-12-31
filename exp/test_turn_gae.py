import sys, types, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_autostone as T


def steps(turns): return [dict(Turn=t, Actions=[dict(ActionType=0)], ChosenIdx=0) for t in turns]


class TurnGae(unittest.TestCase):
    base = np.array([.5, .55, .4, .6, .7, .3], dtype=np.float32)

    def test_lambda_one_is_result_minus_value(self):
        np.testing.assert_allclose(T.turn_scale_advantages(steps([1, 1, 3, 3, 3, 5]), self.base, 1.0, 1.0), 1 - self.base, atol=1e-6)

    def test_one_decision_a_turn_is_decision_gae(self):
        np.testing.assert_allclose(T.turn_scale_advantages(steps([1, 3, 5, 7, 9, 11]), self.base, 0.0, .95),
                                   T.decision_gae(self.base, 0.0, 1.0, .95), atol=1e-6)

    def test_decay_counts_turns(self):
        got = T.turn_scale_advantages(steps([1, 1, 3, 3, 3, 5]), self.base, 1.0, .9)
        delta = np.append(self.base[1:], 1.0) - self.base
        want = [sum(delta[j] * .9 ** crossed for j, crossed in zip(range(i, 6), n)) for i, n in
                enumerate([[0, 0, 1, 1, 1, 2], [0, 1, 1, 1, 2], [0, 0, 0, 1], [0, 0, 1], [0, 1], [0]])]
        np.testing.assert_allclose(got, want, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
