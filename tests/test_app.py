import logging

from sklearn.compose import TransformedTargetRegressor
from streamlit.testing.v1 import AppTest


def _app() -> AppTest:
    return AppTest.from_file("../app.py", default_timeout=120).run()


def test_app_runs_and_predicts():
    at = _app()
    assert not at.exception

    at.selectbox[0].set_value("Jharkhand")
    at.button[0].click().run()
    assert not at.exception
    assert any("MT" in m.value for m in at.markdown)
    assert not at.warning


def test_coordinates_outside_training_area_show_a_warning():
    at = _app()
    at.number_input[0].set_value(51.5)  # latitude
    at.number_input[1].set_value(-0.1)  # longitude
    at.button[0].click().run()
    assert not at.exception
    assert any("outside the area covered by the training data" in w.value for w in at.warning)


def test_prediction_failure_is_reported_and_logged(monkeypatch, caplog):
    def broken_predict(self, X, **kwargs):
        raise RuntimeError("model is broken")

    at = _app()
    monkeypatch.setattr(TransformedTargetRegressor, "predict", broken_predict)
    with caplog.at_level(logging.ERROR):
        at.button[0].click().run()
    assert not at.exception
    assert any("Prediction failed" in e.value for e in at.error)
    assert any(r.exc_info and "model is broken" in str(r.exc_info[1]) for r in caplog.records)
