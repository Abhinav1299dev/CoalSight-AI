import joblib
import pytest

from src import predict
from src.pipeline import FEATURES, TARGET, build_pipeline, load_dataset

ARGS = ["--state", "Jharkhand", "--owner", "CCL", "--mine-type", "OC", "--lat", "23.7", "--lon", "85.6"]


def test_missing_model_gives_a_clear_message(tmp_path):
    with pytest.raises(SystemExit) as exc:
        predict.main(ARGS, model_path=tmp_path / "missing.joblib")
    assert "python -m src.train" in str(exc.value.code)


def test_predicts_with_a_saved_model(tmp_path, capsys):
    df = load_dataset()
    path = tmp_path / "model.joblib"
    joblib.dump(build_pipeline(n_estimators=20).fit(df[FEATURES], df[TARGET]), path)

    value = predict.main(ARGS, model_path=path)
    assert value >= 0
    assert "Predicted production:" in capsys.readouterr().out
