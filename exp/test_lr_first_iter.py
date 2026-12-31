"""The cosine of the learning rate for a branch that goes on from a later round (--lr-first-iter)."""
import sys
from argparse import Namespace
from pathlib import Path
from unittest import TestCase, main

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_autostone as ta


class FirstIter(TestCase):
    def rate(self, iteration, **options):
        args = Namespace(lr=5e-5, lr_min_frac=.1, **options)
        return ta.schedule(args.lr, args.lr * args.lr_min_frac, ta.lr_fraction(args, iteration))

    def test_default_is_the_old_rule(self):
        for iteration in (1, 2, 60, 100):
            old = ta.schedule(5e-5, 5e-6, (iteration - 1) / 99)
            self.assertEqual(self.rate(iteration, total_iters=100), old)
            self.assertEqual(self.rate(iteration, total_iters=100, lr_first_iter=1), old)

    def test_branch(self):
        rates = [self.rate(i, total_iters=550, lr_first_iter=501) for i in range(501, 551)]
        self.assertAlmostEqual(rates[0], 5e-5, 12)
        self.assertAlmostEqual(rates[-1], 5e-6, 12)
        self.assertEqual(rates, sorted(rates, reverse=True))
        self.assertAlmostEqual(sum(rates) / 50, 2.75e-5, 12)


class Plan(TestCase):
    """Learning rate schedule: 5 rounds up, 25 down, 40 level, 30 of annealing."""
    PLAN = "802:2.5e-5 806:1e-4:linear 831:2.5e-5 871:2.5e-5 901:5e-6"

    def rate(self, iteration):
        return ta.round_lr(Namespace(lr=2.5e-5, lr_min_frac=1, total_iters=901, lr_plan=self.PLAN), iteration)

    def test_points(self):
        for iteration, wanted in ((802, 2.5e-5), (804, 6.25e-5), (806, 1e-4), (831, 2.5e-5), (850, 2.5e-5), (871, 2.5e-5), (901, 5e-6)):
            self.assertAlmostEqual(self.rate(iteration)[0], wanted, 12)
        down = [self.rate(i)[0] for i in range(806, 902)]
        self.assertEqual(down, sorted(down, reverse=True))

    def test_slot_head_only_falls_and_the_table_stays(self):
        self.assertAlmostEqual(self.rate(806)[1], 2.5e-5, 12)
        self.assertAlmostEqual(self.rate(901)[1], 5e-6, 12)
        self.assertEqual({self.rate(i)[2] for i in range(802, 902)}, {2.5e-5})

    def test_without_a_plan_nothing_changes(self):
        args = Namespace(lr=5e-5, lr_min_frac=.1, total_iters=100)
        self.assertEqual(ta.round_lr(args, 60), (ta.schedule(5e-5, 5e-6, 59 / 99),) * 3)

    def test_wrong_plans(self):
        for text in ("806:1e-4 802:2.5e-5", "802:0", "802"):
            with self.assertRaises((ValueError, IndexError)):
                ta.read_lr_plan(text)


if __name__ == "__main__":
    main()
