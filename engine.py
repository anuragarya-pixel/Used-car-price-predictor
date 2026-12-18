"""Historical Indian listing prices in lakh rupees."""

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SOURCE = "https://www.kaggle.com/datasets/avikasliwal/used-cars-price-prediction"
URL = SOURCE.replace("/datasets/", "/api/v1/datasets/download/")
SHA = "91b037f000d16b81bbc3e3d11486722ff167d07f54e96715b372018f54c5a631"
LOCAL = Path(__file__).parent / "data/train.csv"
NUM = ["Age", "Km", "KmPerYear", "Power", "Engine", "Seats", "Kmpl", "KmKg"]
CAT = ["Brand", "Model", "City", "Fuel", "Gearbox", "Owner"]
PRIMARY = "Ridge • log price"


def load_data(blob=None):
    if blob is None and LOCAL.exists():
        blob = LOCAL.read_bytes()
    if blob is None:
        response = requests.get(URL, timeout=35)
        response.raise_for_status()
        blob = zipfile.ZipFile(io.BytesIO(response.content)).read("train-data.csv")
    if hashlib.sha256(blob).hexdigest() != SHA:
        raise ValueError("Expected the original Kaggle train-data.csv, unchanged.")
    return pd.read_csv(io.BytesIO(blob), index_col=0)


def clean(raw):
    d = (
        raw.drop_duplicates()
        .rename(
            columns={
                "Location": "City",
                "Kilometers_Driven": "Km",
                "Transmission": "Gearbox",
                "Fuel_Type": "Fuel",
                "Owner_Type": "Owner",
            }
        )
        .copy()
    )
    d = d.loc[(d.Price > 0) & d.Year.between(1900, 2019) & (d.Km >= 0)].copy()
    d["Age"] = 2019 - d.Year
    d["KmPerYear"] = d.Km / d.Age.clip(lower=1)
    name = d.Name.str.replace("^Land Rover ", "Land-Rover ", regex=True).str.replace(
        "ISUZU", "Isuzu"
    )
    d["Brand"] = name.str.split().str[0]
    d["Model"] = name.str.split().str[:2].str.join(" ")
    for col in ["Engine", "Power", "Mileage", "Seats"]:
        values = pd.to_numeric(d[col].astype(str).str.split().str[0], errors="coerce")
        d[col] = values.where(values > 0)
    gas = raw.loc[d.index, "Mileage"].str.contains("km/kg", na=False)
    d["Kmpl"], d["KmKg"] = d.Mileage.mask(gas), d.Mileage.where(gas)
    return d.drop(columns=["New_Price", "Mileage"])


class IQRCap(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        self.low = q1 - 1.5 * (q3 - q1)
        self.high = q3 + 1.5 * (q3 - q1)
        return self

    def transform(self, X):
        return X.clip(self.low, self.high, axis=1)


def pipeline(reg):
    pre = ColumnTransformer(
        [
            (
                "distance",
                make_pipeline(IQRCap(), SimpleImputer(), StandardScaler()),
                ["Km", "KmPerYear"],
            ),
            (
                "spec",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True),
                    StandardScaler(),
                ),
                NUM[:1] + NUM[3:],
            ),
            ("category", OneHotEncoder(handle_unknown="ignore"), CAT),
        ]
    )
    return TransformedTargetRegressor(
        regressor=make_pipeline(pre, reg), func=np.log, inverse_func=np.exp
    )


def train(d):
    fit, rest = train_test_split(d, test_size=0.30, random_state=42)
    cal, test = train_test_split(rest, test_size=0.5, random_state=42)
    x = NUM + CAT
    scores = []
    for label, model in [
        ("Median baseline", DummyRegressor(strategy="median")),
        ("Multiple linear • log price", pipeline(LinearRegression(tol=1e-6))),
        (PRIMARY, pipeline(Ridge(alpha=2, solver="lsqr"))),
        (
            "Random forest • log price",
            pipeline(
                RandomForestRegressor(
                    n_estimators=60, min_samples_leaf=2, random_state=42, n_jobs=2
                )
            ),
        ),
    ]:
        model.fit(fit[x], fit.Price)
        p = model.predict(test[x])
        scores.append(
            [
                label,
                mean_absolute_error(test.Price, p),
                root_mean_squared_error(test.Price, p),
                r2_score(test.Price, p),
                100 * np.median(abs(1 - p / test.Price)),
            ]
        )
        if label == PRIMARY:
            main = model
            test = test.assign(Estimate=p, Error=abs(test.Price - p))
    residual = abs(np.log(cal.Price / main.predict(cal[x])))
    radius = np.sort(residual)[int(np.ceil(0.9 * (len(cal) + 1))) - 1]
    test["Covered"] = abs(np.log(test.Price / test.Estimate)) <= radius
    scores = pd.DataFrame(
        scores, columns=["Method", "MAE (L)", "RMSE (L)", "R²", "Median APE %"]
    )
    return main, radius, scores, test, fit


def city_quotes(model, row, d, cost):
    peers = d[
        (d.Model == row.Model)
        & (d.Fuel == row.Fuel)
        & (d.Gearbox == row.Gearbox)
        & (abs(d.Age - row.Age) <= 2)
    ]
    q = pd.DataFrame([row.to_dict() for _ in d.City.unique()])
    q["City"] = sorted(d.City.unique())
    q["Price (L)"] = model.predict(q[NUM + CAT])
    base = q.loc[q.City == row.City, "Price (L)"].iloc[0]
    q["Net change (L)"] = q["Price (L)"] - base - (q.City != row.City) * cost
    q["Peers"] = q.City.map(peers.City.value_counts()).fillna(0).astype(int)
    return q[["City", "Peers", "Price (L)", "Net change (L)"]].sort_values(
        "Net change (L)", ascending=False
    )


if __name__ == "__main__":
    data = clean(load_data())
    _, radius, scores, test, fit = train(data)
    print(scores.to_string(index=False), radius, test.Covered.mean())
    print(data.groupby("City").Price.agg(["size", "median"]))
    print(data[NUM + ["Price"]].corr("spearman").Price)
    print(data.groupby(["Fuel", "Gearbox"]).Price.agg(["size", "median"]))
