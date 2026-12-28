import random
import unittest

from agromind.environment import (
    SEASON_DAYS,
    Action,
    EndReason,
    Observation,
    Season,
    SeasonMetrics,
    Weather,
    _humidity_effect,
)


def sunny_season() -> Season:
    return Season(0, weather_sequence=[Weather.SUNNY] * SEASON_DAYS)


class SeasonTests(unittest.TestCase):
    def test_three_days_from_spec(self) -> None:
        weather = [Weather.SUNNY, Weather.CLOUDY, Weather.LIGHT_RAIN]
        season = Season(0, weather_sequence=weather + [Weather.HEAVY_RAIN] * 87)
        self.assertEqual(season.metrics, SeasonMetrics())
        self.assertEqual(season.observation.state, (0, 2, 0, 3))

        expected_days = (
            # Acción, humedad, salud, crecimiento, agua, recompensa diaria y total
            (0, 42, 81, 1.0, 0, 4, 4),
            (2, 47, 84, 3.0, 10, 5, 9),
            (0, 49, 87, 5.0, 10, 7, 16),
        )
        for day, expected in enumerate(expected_days, start=1):
            action, humidity, health, growth, water, reward, total = expected
            with self.subTest(day=day):
                step = season.step(action)
                self.assertEqual(step.observation.weather, weather[day - 1])
                self.assertEqual(step.metrics.days, day)
                self.assertEqual(step.metrics.humidity, humidity)
                self.assertEqual(step.metrics.health, health)
                self.assertEqual(step.metrics.growth, growth)
                self.assertEqual(step.metrics.water, water)
                self.assertEqual(step.reward, reward)
                self.assertEqual(step.metrics.total_reward, total)
                self.assertEqual(step.next_observation.day, day + 1)

        self.assertEqual(season.metrics.optimal_days, 2)
        self.assertEqual(season.observation.weather, Weather.HEAVY_RAIN)

    def test_seeded_weather_and_reset(self) -> None:
        seed = 100_000
        season = Season(seed)
        expected_weather = random.Random(seed).choices(
            [0, 1, 2, 3], weights=[45, 30, 15, 10], k=90
        )
        phases = []
        for code in expected_weather:
            observation = season.observation
            self.assertEqual(observation.weather, code)
            phases.append(observation.phase)
            action = (
                Action.MEDIUM if observation.humidity < 50 else Action.NO_IRRIGATION
            )
            season.step(action)

        self.assertEqual(phases, [0] * 30 + [1] * 30 + [2] * 30)
        initial = season.reset(seed)
        self.assertEqual(initial, Observation(1, 50, 80, Weather(expected_weather[0])))
        self.assertEqual(season.metrics, SeasonMetrics())

    def test_completion_bonus_and_end_of_episode(self) -> None:
        season = sunny_season()
        for _ in range(90):
            action = Action.MEDIUM if season.observation.humidity < 51 else Action.LOW
            final = season.step(action)

        self.assertEqual(final.metrics.days, 90)
        self.assertEqual(final.metrics.health, 100)
        self.assertEqual(final.metrics.growth, 180)
        self.assertEqual(final.metrics.optimal_days, 90)
        self.assertTrue(final.metrics.survived)
        self.assertEqual(final.daily_reward, 3)
        self.assertEqual(final.terminal_bonus, 110)
        self.assertEqual(final.reward, 113)
        self.assertEqual(final.metrics.end, EndReason.COMPLETED)
        self.assertIsNone(final.next_observation)
        self.assertIsNone(season.observation)
        with self.assertRaises(RuntimeError):
            season.step(0)
        self.assertEqual(season.metrics, final.metrics)

    def test_early_death_and_lower_clipping(self) -> None:
        season = sunny_season()
        while season.observation is not None:
            growth_before = season.metrics.growth
            final = season.step(0)

        self.assertEqual(final.metrics.days, 17)
        self.assertEqual(final.metrics.humidity, 0)
        self.assertEqual(final.metrics.health, 0)
        self.assertEqual(final.metrics.growth, growth_before)
        self.assertEqual(final.metrics.growth, 4.8)
        self.assertEqual(final.metrics.end, EndReason.DEATH)
        self.assertFalse(final.metrics.survived)
        self.assertEqual(final.reward, -40)
        self.assertIsNone(final.next_observation)

    def test_death_on_day_90_takes_precedence(self) -> None:
        season = sunny_season()
        for _ in range(70):
            action = Action.MEDIUM if season.observation.humidity < 51 else Action.LOW
            season.step(action)
        for _ in range(20):
            final = season.step(0)

        self.assertEqual(final.metrics.days, 90)
        self.assertEqual(final.metrics.end, EndReason.DEATH)
        self.assertFalse(final.metrics.survived)
        self.assertEqual(final.terminal_bonus, -30)
        self.assertIsNone(final.next_observation)

    def test_upper_clipping_and_rain_excluded_from_irrigation(self) -> None:
        season = Season(0, weather_sequence=[Weather.HEAVY_RAIN] * 90)
        for _ in range(3):
            step = season.step(3)

        self.assertEqual(step.metrics.humidity, 100)
        self.assertEqual(step.metrics.water, 45)
        self.assertEqual(step.daily_reward, -13)

    def test_invalid_inputs_do_not_advance_or_replace_season(self) -> None:
        season = sunny_season()
        with self.assertRaises(ValueError):
            season.step(4)
        with self.assertRaises(ValueError):
            season.reset(0, weather_sequence=[0])
        with self.assertRaises(ValueError):
            season.reset(0, weather_sequence=[4] * SEASON_DAYS)
        self.assertEqual(season.observation, Observation(1, 50, 80, Weather.SUNNY))

    def test_humidity_regime_boundaries(self) -> None:
        bounds = (
            (0, 19, (-6, -8)),
            (20, 29, (-3, -3)),
            (30, 44, (1, 2)),
            (45, 75, (3, 5)),
            (76, 85, (1, 2)),
            (86, 95, (-3, -3)),
            (96, 100, (-6, -8)),
        )
        for low, high, expected in bounds:
            with self.subTest(low=low, high=high):
                self.assertEqual(_humidity_effect(low), expected)
                self.assertEqual(_humidity_effect(high), expected)


class StateTests(unittest.TestCase):
    def test_discretization_and_dimensions(self) -> None:
        states = set()
        humidity_bounds = [(0, 29), (30, 44), (45, 75), (76, 85), (86, 100)]
        health_bounds = [(1, 24), (25, 49), (50, 69), (70, 100)]
        for phase, days in enumerate([(1, 30), (31, 60), (61, 90)]):
            for humidity_level, humidities in enumerate(humidity_bounds):
                for health_level, health_values in enumerate(health_bounds):
                    for weather in Weather:
                        expected = phase, humidity_level, int(weather), health_level
                        for day, humidity, health in zip(days, humidities, health_values):
                            state = Observation(day, humidity, health, weather).state
                            self.assertEqual(state, expected)
                            states.add(state)
        self.assertEqual(len(states), 240)


if __name__ == "__main__":
    unittest.main()
