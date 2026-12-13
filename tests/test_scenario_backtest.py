import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from ml_pipeline.audit_models import cutoff_backtest  # noqa: E402


def test_cutoff_backtest_is_deterministic_and_labels_small_samples():
    rng = np.random.default_rng(7)
    years = np.arange(240)
    labels = ((years // 10) % 2).astype(float)
    frame = pd.DataFrame(
        {
            "year": years,
            "a": labels * 2.0 + rng.normal(0, 0.3, len(years)),
            "b": rng.normal(0, 1, len(years)),
            "war_label": labels,
        }
    )
    frame.loc[frame.index % 17 == 0, "a"] = np.nan

    result = cutoff_backtest(frame, ["a", "b"], cutoff_year=100, test_start=100, test_end=149)

    assert result["status"] == "ok"
    assert result["n"] == 50
    assert result["positives"] == int(labels[100:150].sum())
    assert 0.0 <= result["roc_auc"] <= 1.0
    assert 0.0 <= result["brier"] <= 1.0

    tiny = cutoff_backtest(frame, ["a", "b"], cutoff_year=100, test_start=100, test_end=104)
    assert tiny["status"] == "n/a"
    assert "过少" in tiny["reason"]
