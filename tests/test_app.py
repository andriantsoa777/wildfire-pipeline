from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
TABLE = APP.parents[1] / "data" / "processed" / "sites_daily.parquet"


@pytest.mark.skipif(not TABLE.exists(), reason="the sites table has not been built")
def test_app_starts_without_error():
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not app.exception
    assert app.title[0].value.startswith("Risque d'ignition")
    assert len(app.tabs) == 4
