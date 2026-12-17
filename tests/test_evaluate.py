from src import evaluate
from src.pipeline import build_pipeline


def test_evaluate_prints_metrics_and_saves_plots(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(evaluate, "ROOT", tmp_path)
    monkeypatch.setattr(evaluate, "build_pipeline", lambda: build_pipeline(n_estimators=20))

    evaluate.main()

    out = capsys.readouterr().out
    assert "MAE" in out and "R²" in out
    for name in ("actual_vs_predicted.png", "residuals.png"):
        plot = tmp_path / "reports" / name
        assert plot.is_file() and plot.stat().st_size > 0
