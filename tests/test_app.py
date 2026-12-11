from streamlit.testing.v1 import AppTest


def test_app_runs_and_predicts():
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    assert not at.exception

    at.selectbox[0].set_value("Jharkhand")
    at.button[0].click().run()
    assert not at.exception
    assert any("MT" in m.value for m in at.markdown)
