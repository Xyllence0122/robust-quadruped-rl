import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("analyze_freeze", Path(__file__).parents[1] / "scripts/analyze_freeze.py")
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)


def test_kaplan_meier_without_censoring_is_the_empirical_survival():
    t, s = analyze.kaplan_meier(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1, 1, 1, 1], bool))
    assert t.tolist() == [0, 1, 2, 3, 4]
    assert s.tolist() == pytest.approx([1, 0.75, 0.5, 0.25, 0])


def test_censored_robots_leave_the_risk_set_without_a_fall():
    # Falls at 1 and 3; one robot censored at 2. At t=3 only 2 robots are at risk.
    t, s = analyze.kaplan_meier(np.array([1.0, 2.0, 3.0, 5.0]), np.array([1, 0, 1, 0], bool))
    assert t.tolist() == [0, 1, 3]
    assert s.tolist() == pytest.approx([1, 0.75, 0.375])


def test_rmst_is_area_under_survival_up_to_horizon():
    t, s = analyze.kaplan_meier(np.array([1.0, 2.0]), np.array([1, 1], bool))
    assert analyze.rmst(t, s, horizon=5.0) == pytest.approx(1 * 1 + 1 * 0.5)
    t, s = analyze.kaplan_meier(np.array([5.0, 5.0]), np.array([0, 0], bool))
    assert analyze.rmst(t, s, horizon=5.0) == pytest.approx(5.0)


def test_falls_after_the_horizon_are_censored():
    import pandas as pd

    df = pd.DataFrame({"time_s": [1.0, 6.0, 5.0], "event": [True, True, False]})
    out = analyze.censor(df, horizon=5.0)
    assert out["event"].tolist() == [True, False, False]
    assert out["time_s"].tolist() == [1.0, 5.0, 5.0]
