import random
import unittest

from agromind.baselines import fixed_policy, random_policy, threshold_policy
from agromind.environment import Action, Observation, Weather


class BaselineTests(unittest.TestCase):
    def test_fixed_policy_always_applies_five_mm(self) -> None:
        for humidity in (0, 44, 45, 100):
            observation = Observation(1, humidity, 80, Weather.SUNNY)
            self.assertEqual(fixed_policy(observation).millimeters, 5)

    def test_threshold_uses_exact_humidity(self) -> None:
        dry = Observation(1, 44, 80, Weather.SUNNY)
        adequate = Observation(1, 45, 80, Weather.SUNNY)
        self.assertEqual(threshold_policy(dry), Action.MEDIUM)
        self.assertEqual(threshold_policy(adequate), Action.NO_IRRIGATION)

    def test_random_policy_uses_independent_evaluation_seed(self) -> None:
        seed = 200_000
        observation = Observation(1, 50, 80, Weather.SUNNY)
        policy = random_policy(seed)
        expected = random.Random(seed + 300_000)
        self.assertEqual(
            [policy(observation) for _ in range(90)],
            [expected.randrange(4) for _ in range(90)],
        )


if __name__ == "__main__":
    unittest.main()
