import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import pandas as pd

import streamlit as st
from scipy.stats import spearmanr
from engine import SOURCE, NUM, CAT, load_data, clean, train, city_quotes

TITLE = "Used Car Price Predictor"
st.set_page_config(page_title=TITLE, layout="wide", page_icon="🚗")
teal, navy, orange, blue, red = "#08847A", "#16365A", "#E49A31", "#4176C5", "#CA5260"
palette = [teal, blue, orange, red, "#8561B5", "#557587"]
labels = {
    "Price": "Price (₹ lakh)",
    "Power": "Power (bhp)",
    "Km": "Odometer (km)",
    "Age": "Age (years)",
    "Engine": "Engine (cc)",
    "Kmpl": "km/l",
    "KmKg": "km/kg",
    "KmPerYear": "Annual km",
    "Estimate": "Estimate (₹ lakh)",
}


@st.cache_resource(show_spinner=False)
def build(blob):
    raw = load_data(blob)
    d = clean(raw)
    return raw, d, *train(d)


def metrics(*pairs):
    for col, (label, value) in zip(st.columns(len(pairs)), pairs):
        with col:
            st.metric(label, value, border=True)


def chart(fig, height=350, **kwargs):
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=22, t=16, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=navy, size=13),
        colorway=palette,
        legend=dict(orientation="h", y=-0.24, title_text=""),
        hoverlabel=dict(bgcolor=navy, font_color="white"),
        bargap=0.3,
    )
    fig.update_xaxes(automargin=True, gridcolor="#E0E8F0")
    fig.update_yaxes(automargin=True, gridcolor="#E0E8F0")
    return st.plotly_chart(
        fig,
        theme=None,
        width="stretch",
        config={
            "displaylogo": False,
            "scrollZoom": False,
            "modeBarButtonsToRemove": ["lasso2d"],
        },
        **kwargs,
    )


def reset_filters():
    st.session_state["rank_version"] = st.session_state.get("rank_version", 0) + 1
    for key in list(st.session_state):
        if key.startswith("filter_"):
            del st.session_state[key]


def table(df, filename):
    st.dataframe(df.round(3), hide_index=True, width="stretch")
    st.download_button(
        "Export CSV", df.to_csv(index=False).encode(), filename, "text/csv"
    )


def lakh(x):
    return f"₹{x:,.2f} L"


st.sidebar.header(TITLE)
st.sidebar.caption("INDIA   /   USED CARS   •   2019")
page = st.sidebar.radio(
    "Workspace",
    [
        "Market overview",
        "Price drivers",
        "Vehicle valuation",
        "Model performance",
        "Data quality",
    ],
)
st.sidebar.divider()
st.sidebar.markdown(f"[Original Kaggle dataset ↗]({SOURCE})")
st.sidebar.caption(
    "Historical listing prices in ₹ lakh. Estimates do not represent today's resale values."
)
with st.sidebar.expander("Offline data fallback"):
    upload = st.file_uploader("Original train-data.csv", type="csv")
try:
    with st.spinner("Preparing Kaggle data and fitting models…"):
        raw, d, model, radius, scores, test, fit = build(
            upload.getvalue() if upload else None
        )
except Exception as e:
    st.error(
        "Could not prepare the data. Download the Kaggle ZIP, extract train-data.csv and upload it in the sidebar."
    )
    st.code(type(e).__name__ + " • " + str(e)[:160])
    st.stop()

st.markdown(
    f"""<div style="background:linear-gradient(110deg,#102843,#164D60);padding:22px 28px;border-radius:17px;color:white;margin-bottom:18px">
<div style="font-size:12px;letter-spacing:2px;color:#99E5D3;font-weight:600">INDIA &nbsp; / &nbsp; 2019 MARKET &nbsp; / &nbsp; ₹ LAKH</div>
<div style="font-size:clamp(24px,3vw,38px);font-weight:750;line-height:1.4">{TITLE}</div>
<div style="color:#D9EBF7">{page}</div></div>""",
    unsafe_allow_html=True,
)
if page in ["Market overview", "Price drivers"]:
    s = d
    with st.container(border=True):
        for col, key in zip(st.columns(4), ["City", "Brand", "Fuel", "Gearbox"]):
            values = col.multiselect(
                key, sorted(d[key].unique()), placeholder="All", key="filter_" + key
            )
            if values:
                s = s[s[key].isin(values)]
        a, b, c = st.columns([3, 3, 1.5], vertical_alignment="center")
        years = a.slider("Model year", 1998, 2019, (1998, 2019), key="filter_year")
        prices = b.slider(
            "Price range (₹ lakh)",
            0.0,
            float(d.Price.max()),
            (0.0, float(d.Price.max())),
            step=0.25,
            key="filter_price",
        )
        c.button("Reset filters", on_click=reset_filters, width="stretch")
        s = s[s.Year.between(*years) & s.Price.between(*prices)]
    if len(s) < 5:
        st.warning("Fewer than five listings. Broaden your selection.")
        st.stop()
    metrics(
        ("Listings", f"{len(s):,}"),
        ("Median price", lakh(s.Price.median())),
        ("Median age", f"{s.Age.median():g} years"),
        ("Median km", f"{s.Km.median():,.0f}"),
    )
    if page == "Market overview":
        st.subheader("Market segments")
        a, b, c = st.columns(3)
        group = a.selectbox(
            "Compare by", ["City", "Brand", "Model", "Fuel", "Gearbox", "Owner"]
        )
        measure = b.selectbox("Rank by", ["Median price", "Listing count"])
        minimum = c.slider("Minimum listings per group", 1, 100, 20, key="filter_min")
        field = "Median" if measure == "Median price" else "Listings"
        summary = (
            s.groupby(group)
            .Price.agg(
                Listings="size",
                Median="median",
                Q1=lambda v: v.quantile(0.25),
                Q3=lambda v: v.quantile(0.75),
            )
            .reset_index()
        )
        ranked = summary[summary.Listings >= minimum].sort_values(
            field, ascending=False
        )
        if ranked.empty:
            st.info("Lower the minimum count to display groups.")
        else:
            a, b = st.columns([1.55, 1])
            with a, st.container(border=True):
                st.markdown("**" + measure + " by " + group.lower() + "**")
                sub = ranked.head(12).iloc[::-1]
                fig = px.bar(
                    sub,
                    x=field,
                    y=group,
                    orientation="h",
                    custom_data=["Listings", "Median", "Q1", "Q3"],
                    labels={"Median": "Median price (₹ lakh)", group: ""},
                )
                fig.update_traces(
                    marker_color=[blue] * (len(sub) - 1) + [teal],
                    texttemplate="₹%{x:.2f} L" if field == "Median" else "%{x:,}",
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="<b>%{y}</b><br>%{customdata[0]:,} listings<br>Median ₹%{customdata[1]:.2f} L<br>Middle 50% ₹%{customdata[2]:.2f}–%{customdata[3]:.2f} L<extra></extra>",
                )
                fig.update_xaxes(range=[0, sub[field].max() * 1.35])
                event = chart(
                    fig,
                    370,
                    key=f"rank_{group}_{field}_{st.session_state.get('rank_version',0)}",
                    on_select="rerun",
                    selection_mode="points",
                )
                st.caption(
                    "Click a bar to explore its listings below. Up to 12 groups shown."
                )
            with b, st.container(border=True):
                split = st.selectbox("Inventory mix", ["Fuel", "Gearbox", "Owner"])
                counts = s[split].value_counts().reset_index()
                pie = px.pie(
                    counts,
                    names=split,
                    values="count",
                    hole=0.68,
                    color_discrete_sequence=palette,
                )
                pie.update_traces(
                    textposition="inside",
                    textinfo="percent",
                    hovertemplate="%{label}<br>%{value:,} cars · %{percent}<extra></extra>",
                )
                pie.add_annotation(
                    text=f"<b>{len(s):,}</b><br>cars",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font_size=18,
                )
                chart(pie, 348)
                st.caption("Share of all filtered listings.")
            selected = [
                p["y"]
                for p in event.selection.points
                if p.get("y") in sub[group].values
            ]
            detail = s[s[group].isin(selected)] if selected else s
            st.subheader("Listing profile")
            st.caption(
                (
                    "Selected groups • " + ", ".join(selected)
                    if selected
                    else "All filtered listings"
                )
                + f"   ·   {len(detail):,} cars"
            )
            a, b = st.columns(2)
            with a:
                st.markdown("**Price distribution**")
                hist = px.histogram(
                    detail,
                    x="Price",
                    nbins=40,
                    labels=labels,
                    color_discrete_sequence=[teal],
                )
                hist.add_vline(
                    x=detail.Price.median(),
                    line_dash="dot",
                    line_color=navy,
                    annotation_text="Median",
                )
                hist.update_yaxes(title="Listings")
                chart(hist, 300)
            with b:
                st.markdown("**Median price by model year**")
                trend = (
                    detail.groupby("Year")
                    .Price.agg(Median="median", Listings="size")
                    .reset_index()
                )
                chart(
                    px.line(
                        trend,
                        x="Year",
                        y="Median",
                        markers=True,
                        hover_data=["Listings"],
                        labels={"Median": "₹ lakh", "Year": "Model year"},
                        color_discrete_sequence=[blue],
                    ),
                    300,
                )
            st.caption(
                "Model years compare vehicles in one 2019 snapshot. They do not track price changes over time."
            )
            top = ranked.iloc[0]
            st.info(
                f"**{top[group]}** ranks first by {measure.lower()} with {top.Listings:,} listings. Its median is {lakh(top.Median)} and the middle 50% spans {lakh(top.Q1)} to {lakh(top.Q3)}. Compare similar vehicles before setting a purchase budget."
            )
            with st.expander("Explore matching listings"):
                st.dataframe(
                    detail[
                        ["Name", "City", "Year", "Km", "Fuel", "Gearbox", "Price"]
                    ].sort_values("Price"),
                    hide_index=True,
                )
            table(ranked, "segments.csv")
    else:
        x = st.selectbox(
            "Driver",
            [
                "Power",
                "Age",
                "Km",
                "Engine",
                "Kmpl",
                "KmKg",
                "KmPerYear",
                "Seats",
                "Fuel",
                "Gearbox",
                "Owner",
                "City",
            ],
        )
        t = s.dropna(subset=[x])
        if t[x].nunique() < 2 or t.Price.nunique() < 2:
            st.info(
                "Choose a driver with more than one observed value in this selection."
            )
            st.stop()
        color = st.selectbox("Colour by", ["Gearbox", "Fuel", "Owner"])
        log = st.toggle("Logarithmic price scale", value=True)
        a, b = st.columns(2)
        with a:
            st.subheader("Distribution")
            chart(
                px.histogram(
                    t,
                    x=x,
                    color=color,
                    labels=labels,
                    color_discrete_sequence=palette,
                    nbins=32,
                )
            )
        with b:
            st.subheader("Relationship with price")
            if x in NUM:
                fig = px.scatter(
                    t,
                    x=x,
                    y="Price",
                    color=color,
                    hover_name="Name",
                    hover_data=["City", "Year"],
                    opacity=0.55,
                    labels=labels,
                    log_y=log,
                    color_discrete_sequence=palette,
                )
            else:
                fig = px.box(
                    t,
                    x=x,
                    y="Price",
                    color=color,
                    labels=labels,
                    log_y=log,
                    color_discrete_sequence=palette,
                )
            chart(fig)
        st.caption(
            "Hover for details, click a legend label to hide a series, or drag to zoom."
        )
        if x in NUM:
            r, p = spearmanr(t[x], t.Price)
            st.info(
                f"Spearman ρ = {r:.3f}  ·  p {'< 0.001' if p<.001 else f'= {p:.3f}'}  ·  {len(t):,} observations. This measures rank association, without adjusting for other features."
            )
        else:
            st.dataframe(t.groupby(x).Price.describe().round(2))
        st.caption(
            "Power in bhp • Engine in cc • Kmpl in km/l • KmKg in km/kg. Missing measurements are excluded per chart."
        )
        st.subheader("Rank correlations")
        corr = s[NUM + ["Price"]].corr(method="spearman", min_periods=10)
        chart(
            px.imshow(
                corr,
                zmin=-1,
                zmax=1,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale=[red, "#F3F6FB", teal],
                labels={"color": "ρ"},
            ),
            480,
        )
        st.caption("Blank cells have insufficient paired values or no variation.")
elif page == "Vehicle valuation":
    st.write(
        "Start with a recorded variant, then adjust its specifications. All figures use the 2019 market."
    )
    a, b = st.columns(2)
    family = a.selectbox("Model family", fit.Model.value_counts().index)
    versions = fit[fit.Model == family]
    variant = b.selectbox("Variant", versions.Name.value_counts().index)
    options = versions[versions.Name == variant].sort_values("Year")
    idx = st.selectbox(
        "Reference vehicle",
        options.index,
        index=len(options) // 2,
        format_func=lambda i: f"{options.at[i,'Year']} • {options.at[i,'City']} • {options.at[i,'Fuel']} • {options.at[i,'Gearbox']} • {options.at[i,'Km']:,} km • #{i}",
    )
    row = options.loc[idx].copy()
    a, b, c = st.columns(3)

    def pick(col, key):
        items = sorted(d[key].unique())
        return col.selectbox(key, items, index=items.index(row[key]), key=f"{idx}{key}")

    row["City"] = pick(a, "City")
    row["Owner"] = pick(b, "Owner")
    year = c.number_input("Model year", 1998, 2019, int(row.Year), key=f"year{idx}")
    row["Age"] = 2019 - year
    row["Km"] = a.number_input("Odometer (km)", 0, 6500000, int(row.Km), key=f"km{idx}")
    row["KmPerYear"] = row.Km / max(1, row.Age)
    unit = "KmKg" if row.Fuel in ["CNG", "LPG"] else "Kmpl"
    for col, key, label in [
        (b, "Power", "Power (bhp)"),
        (c, "Engine", "Engine (cc)"),
        (a, "Seats", "Seats"),
        (b, unit, "Efficiency (km/kg)" if unit == "KmKg" else "Efficiency (km/l)"),
    ]:
        if row.Fuel == "Electric" and key == unit:
            continue
        val = col.number_input(
            label,
            min_value=0.0,
            max_value=float(d[key].max()),
            value=float(row[key]) if pd.notna(row[key]) else None,
            key=f"{idx}{key}",
            step=1.0,
        )
        row[key] = val or np.nan
    st.caption(
        f"{row.Fuel} • {row.Gearbox} fixed by reference vehicle. Blank or zero specs use training medians. Verify that edits match a real trim."
    )
    pred = model.predict(pd.DataFrame([row])[NUM + CAT])[0]
    lo, hi = pred * np.exp(np.array([-radius, radius]))
    metrics(
        ("Estimated price", lakh(pred)),
        ("90% range • lower", lakh(lo)),
        ("90% range • upper", lakh(hi)),
    )
    if len(versions) < 20 or any(
        row[k] < fit[k].min() or row[k] > fit[k].max() for k in NUM
    ):
        st.warning(
            "Sparse model family or input outside training limits. Treat this estimate as exploratory."
        )
    st.caption(
        "The range targets 90% coverage across similar historical samples. Individual segments may differ."
    )
    st.subheader("Dealer acquisition budget")
    a, b, c = st.columns(3)
    ask = a.number_input(
        "Seller quote (₹ lakh)", 0.0, value=round(pred, 2), key=f"ask{idx}"
    )
    fixes = b.number_input("Repairs & fees (₹ lakh)", 0.0, value=0.25)
    margin = c.slider("Target gross margin (%)", 0, 50, 12)
    limit = pred * (1 - margin / 100) - fixes
    st.write(
        f"At the estimated resale price, the maximum purchase budget is **{lakh(limit)}**. After the seller quote and costs, projected gross profit is **{lakh(pred-ask-fixes)}**."
    )
    st.info(
        "Quote meets the target under these assumptions. Verify condition and local comparables."
        if ask <= limit
        else f"Reduce the quote by {lakh(ask-limit)} to meet the target, or pass."
    )
    a, b = st.columns(2)
    with a:
        st.markdown("**Profit at different resale prices**")
        resale = np.linspace(lo, hi, 51)
        profit = resale - ask - fixes
        fig = go.Figure()
        fig.add_scatter(x=resale, y=profit, name="Projected profit", line_color=teal)
        fig.add_scatter(
            x=resale,
            y=resale * margin / 100,
            name="Target profit",
            line=dict(color=orange, dash="dash"),
        )
        fig.add_vline(x=pred, line_dash="dot", annotation_text="Estimate")
        fig.add_hline(y=0, line_color=navy)
        fig.update_layout(
            xaxis_title="Resale price (₹ lakh)",
            yaxis_title="Gross profit (₹ lakh)",
            hovermode="x unified",
        )
        chart(fig)
        st.caption(f"Break-even resale price including costs • {lakh(ask+fixes)}")
    with b:
        st.markdown("**Estimated price at different odometer readings**")
        scenarios = pd.DataFrame([row.to_dict()] * 61)
        scenarios["Km"] = np.linspace(0, max(150000, row.Km), 61)
        scenarios["KmPerYear"] = scenarios.Km / max(1, row.Age)
        scenarios["Estimate"] = model.predict(scenarios[NUM + CAT])
        fig = px.line(
            scenarios,
            x="Km",
            y="Estimate",
            labels=labels,
            color_discrete_sequence=[blue],
        )
        fig.add_scatter(
            x=[row.Km],
            y=[pred],
            mode="markers",
            marker=dict(size=12, color=orange),
            showlegend=False,
        )
        chart(fig)
        st.caption(
            "Orange marks your entry. Flat sections can occur when the model caps extreme distances."
        )
    st.subheader("Same vehicle across cities")
    cost = st.number_input("Additional cost to sell elsewhere (₹ lakh)", 0.0, value=0.4)
    q = city_quotes(model, row, d, cost)
    st.caption(
        "Peers share model family, fuel and gearbox within two model years. Net change compares each city with the selected city after extra costs. All city effects are additive on log price."
    )
    viable = q[(q.Peers >= 5) & (q["Net change (L)"] > 0)]
    if not viable.empty and q.loc[q.City == row.City, "Peers"].iloc[0] >= 5:
        st.success(
            f"Review {viable.iloc[0].City} first. Its modelled net uplift is {lakh(viable.iloc[0]['Net change (L)'])}. Validate with local quotes before moving inventory."
        )
    else:
        st.info(
            "No positive move supported by five or more peers at both ends. Verify local prices before relocating."
        )
    value = st.radio(
        "Compare cities by", ["Net change (L)", "Price (L)"], horizontal=True
    )
    cities = q.sort_values(value).copy()
    cities["Scenario"] = np.select(
        [cities.City == row.City, cities[value] < 0],
        ["Home city", "Negative"],
        default="Other cities",
    )
    fig = px.bar(
        cities,
        x=value,
        y="City",
        orientation="h",
        color="Scenario",
        hover_data=["Peers"],
        color_discrete_map={"Home city": navy, "Negative": red, "Other cities": teal},
    )
    fig.update_yaxes(categoryorder="array", categoryarray=cities.City.tolist())
    fig.add_vline(x=0, line_color=navy)
    chart(fig, 430)
    table(q, "city_scenarios.csv")
elif page == "Model performance":
    st.write(
        "The valuation tool uses Ridge regression on log prices. Regularisation stabilises estimates for overlapping brand and model features."
    )
    metrics(
        ("Training", len(fit)),
        ("Calibration", len(d) - len(test) - len(fit)),
        ("Test", len(test)),
        ("90% range coverage", f"{test.Covered.mean():.1%}"),
    )
    metric = st.radio(
        "Model comparison", list(scores.columns[1:]), horizontal=True, index=2
    )
    ranked = scores.sort_values(metric, ascending=metric == "R²")
    fig = px.bar(ranked, x=metric, y="Method", orientation="h", text_auto=".3f")
    fig.update_traces(marker_color=[blue] * 3 + [teal], textposition="auto")
    chart(fig, 265)
    st.caption(
        "Higher R² and lower error measures are better. Teal marks the leading model for the selected metric."
    )
    table(scores, "model_scores.csv")
    st.caption(
        "MAE measures average absolute error in lakh. RMSE penalises large misses. Median APE measures typical percentage error. R² measures explained variance."
    )
    a, b = st.columns(2)
    with a:
        st.subheader("Actual vs estimated")

        fig = px.scatter(
            test,
            x="Price",
            y="Estimate",
            color="Covered",
            color_discrete_map={True: teal, False: red},
            hover_name="Name",
            hover_data=["City", "Error"],
            labels=labels,
            opacity=0.7,
        )
        high = max(test.Price.max(), test.Estimate.max())
        fig.add_scatter(
            x=[0, high],
            y=[0, high],
            mode="lines",
            line=dict(color=navy, dash="dot"),
            showlegend=False,
        )
        chart(fig)
        st.caption(
            "The diagonal marks a perfect prediction. Red points fall outside the 90% interval."
        )
    with b:
        st.subheader("Prediction errors")
        errors = test.assign(Residual=test.Price - test.Estimate)
        chart(
            px.histogram(
                errors,
                x="Residual",
                nbins=60,
                labels={"Residual": "Actual minus estimate (₹ lakh)"},
                color_discrete_sequence=[blue],
            )
        )
        st.caption("Positive errors indicate underpricing.")
    with st.container():
        st.subheader("Where errors are largest")
        key = st.selectbox("Break down by", ["City", "Fuel", "Gearbox", "Brand"])
        table(
            test.groupby(key)
            .agg(
                N=("Price", "size"), MAE=("Error", "mean"), Coverage=("Covered", "mean")
            )
            .sort_values("MAE", ascending=False)
            .reset_index(),
            "error_audit.csv",
        )
    st.write(
        "A fixed random split tests similar listings from the same period. Variants can appear in multiple splits. Future prices and unseen models require separate validation."
    )
else:
    cap = model.regressor_[0].named_transformers_["distance"][0]
    metrics(
        ("Original rows", len(raw)),
        ("Source fields", len(raw.columns)),
        ("Exact duplicates", int(raw.duplicated().sum())),
        ("Usable rows", len(d)),
    )
    st.write(
        "The CSV contains 13 named fields and one row index. New_Price is excluded because most entries are missing. Age is 2019 minus model year. Annual distance uses at least one year."
    )
    st.subheader("Distance outliers")
    dist = st.radio("Distance measure", list(cap.high.index), horizontal=True)
    capped = cap.transform(d[["Km", "KmPerYear"]])
    fig = go.Figure()
    for title, vals, col in [
        ("Recorded", d[dist], blue),
        ("Capped", capped[dist], teal),
    ]:
        fig.add_box(x=vals, name=title, marker_color=col, orientation="h")
    fig.update_xaxes(type="log", title="Distance in km • log scale")
    chart(fig, 275)
    for k in cap.high.index:
        st.write(
            f"**{k}** · {int((~d[k].between(cap.low[k],cap.high[k])).sum())} values outside the training IQR fences ({cap.low[k]:,.0f} to {cap.high[k]:,.0f})."
        )
    st.write(
        "Model inputs are capped at Q1 − 1.5 × IQR and Q3 + 1.5 × IQR. Charts retain raw values. High prices and powerful vehicles remain in the sample."
    )
    st.subheader("Missing values before imputation")
    st.write(
        "Invalid and zero specifications become missing values. Efficiency units stay separate, so one efficiency field is usually empty. Models learn medians and missing indicators from training rows."
    )
    missing = d[NUM + CAT].isna().mean().mul(100).sort_values()
    missing = missing[missing > 0]
    chart(
        px.bar(
            x=missing.values,
            y=missing.index,
            orientation="h",
            labels={"x": "Missing (%)", "y": "Feature"},
            text_auto=".2f",
            color_discrete_sequence=[blue],
        ),
        260,
    )
    table(
        pd.DataFrame(
            {"Feature": NUM + CAT, "Missing": d[NUM + CAT].isna().sum().values}
        ),
        "quality.csv",
    )
