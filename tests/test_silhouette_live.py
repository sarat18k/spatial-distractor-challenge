"""Live accuracy of the silhouette agent. Needs Chromium; skipped otherwise."""
import pytest

from harness import make_bridge
from harness.challenge import PUZZLE_SETTINGS, ChallengeSpec
from harness.evaluate import score_episode
from harness.session import PuzzleSession

from distractor_agent.agent import SilhouetteAgent


def _run(settings, seeds):
    pytest.importorskip("playwright")
    bridge = make_bridge(mock=False, headless=True)
    try:
        bridge.start()
    except Exception as exc:
        pytest.skip(f"Chromium unavailable: {exc}")
    agent = SilhouetteAgent()
    misses = []
    calls = []
    try:
        for seed in seeds:
            spec = ChallengeSpec(settings=dict(settings))
            sess = PuzzleSession(bridge, spec, seed, vision=True)
            truth = sess._ground_truth_distractors()
            pred = agent.solve(sess.tools())
            scored = score_episode(pred, truth)
            calls.append(sess.calls_used)
            if not scored["exact"]:
                misses.append((seed, pred, truth, sess.calls_used))
    finally:
        bridge.close()
    return misses, calls


def test_public_seeds_and_neighbors():
    misses, calls = _run(PUZZLE_SETTINGS, [101, 202, 303, 404, 505, 7, 99, 1234, 42])
    assert not misses, misses
    assert max(calls) <= 20


def test_flat_and_irregular_cuts():
    seeds = [101, 202, 303, 404, 7]
    for settings in (
        {**PUZZLE_SETTINGS, "texture": "flat"},
        {**PUZZLE_SETTINGS, "cutIrr": "wild", "symmetry": "radial"},
    ):
        misses, calls = _run(settings, seeds)
        assert not misses, (settings.get("texture"), settings.get("symmetry"), misses)
        assert max(calls) <= 24


def test_large_cut_stays_inside_budget():
    # A large hole clips more of each fragment against the tray, so some seeds
    # need a silhouette re-measure. One seed in this set can still miss.
    misses, calls = _run({**PUZZLE_SETTINGS, "size": "large"}, [101, 202, 303, 404, 7])
    assert len(misses) <= 1, misses
    assert max(calls) <= 40
