import numpy as np
import pytest
from streamlit.testing.v1 import AppTest
from engine import *


@pytest.fixture(scope="module")
def prepared():
    return clean(load_data())


def test_schema(prepared):
    d = prepared
    assert len(d) == 6019 and d.City.nunique() == 11
    assert d.loc[0, "KmKg"] == 26.6 and np.isnan(d.loc[0, "Kmpl"])
    assert d.loc[1, "Age"] == 4 and d.loc[1, "KmPerYear"] == 10250
    assert not set(NUM + CAT) & {"Price", "New_Price"}
    assert d.Power.isna().sum() == 143


def test_source():
    with pytest.raises(ValueError):
        load_data(b"wrong dataset")


def test_fit(prepared):
    d = prepared
    m, r, s, t, f = train(d)
    assert not set(f.index) & set(t.index)
    assert len(t) == 903 and len(f) == 4213
    assert 0.8 < t.Covered.mean() < 0.98 and r > 0
    assert s.loc[s.Method == PRIMARY, "MAE (L)"].item() < s.iloc[0, 1]
    cap = m.regressor_[0].named_transformers_["distance"][0]
    assert cap.transform(d[["Km", "KmPerYear"]]).Km.max() == cap.high.Km
    row = f.iloc[1]
    q = city_quotes(m, row, d, 0.2)
    assert len(q) == 11 and q.loc[q.City == row.City, "Net change (L)"].item() == 0


def test_app():
    a = AppTest.from_file(str(LOCAL.parents[1] / "app.py"), default_timeout=120).run()
    assert not a.error and not a.exception and len(a.metric) == 4
    for page in a.sidebar.radio[0].options[1:]:
        a.sidebar.radio[0].set_value(page).run()
        assert not a.exception and not a.error
        if page == "Price drivers":
            a.selectbox[0].set_value("Fuel").run()
            assert not a.exception
        if page == "Vehicle valuation":
            next(w for w in a.number_input if w.label == "Odometer (km)").set_value(
                92000
            ).run()
            assert len(a.metric) == 3 and not a.exception


def test_interactive_views():
    a = AppTest.from_file(str(LOCAL.parents[1] / "app.py"), default_timeout=120).run()
    assert len(a.get("plotly_chart")) == 4
    a.multiselect[0].select("Mumbai").run()
    assert a.metric[0].value == "790"
    a.selectbox[1].set_value("Listing count").run()
    assert not a.exception
    a.button[0].click().run()
    assert a.metric[0].value == "6,019"
    a.sidebar.radio[0].set_value("Price drivers").run()
    a.toggle[0].set_value(False).run()
    assert len(a.get("plotly_chart")) == 3 and not a.exception
    a.sidebar.radio[0].set_value("Vehicle valuation").run()
    a.slider[0].set_value(24).run()
    assert len(a.get("plotly_chart")) == 3 and not a.exception
    a.sidebar.radio[0].set_value("Model performance").run()
    next(r for r in a.radio if r.label == "Model comparison").set_value("MAE (L)").run()
    assert len(a.get("plotly_chart")) == 3 and not a.exception
    a.sidebar.radio[0].set_value("Data quality").run()
    assert len(a.get("plotly_chart")) == 2 and not a.exception
