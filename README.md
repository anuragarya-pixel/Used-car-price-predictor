# Used Car Price Predictor

[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://used-car-price-predictor-anurag.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python)

![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?style=for-the-badge&logo=scikitlearn)

![Plotly](https://img.shields.io/badge/Plotly-Interactive%20EDA-3F4F75?style=for-the-badge&logo=plotly)

**Anurag Arya** · [GitHub](https://github.com/anuragarya-pixel) · [LinkedIn](https://www.linkedin.com/in/anurag-arya-iitd/)

How much can a dealer pay for a used car while preserving a target margin? Used Car Price Predictor connects an exploratory analysis of 6,019 vehicles in 11 Indian cities to a pricing model, purchase budget and relocation scenario. All prices refer to the **2019 sample** in ₹ lakh (1 lakh = ₹100,000).

[Explore the executed analysis](analysis.ipynb) · [Model metrics](reports/metrics.csv) · [Setup and deployment](DEPLOY.md)

![Power and city analysis](reports/market.png)

## Explore the dashboard

- **Market overview** • Filter by price, model year and four vehicle attributes. Click a ranking bar to inspect the price distribution, model years and individual listings for that segment. The inventory chart stays on the full filtered selection.
- **Price drivers** • Switch between linear and logarithmic price axes, colour by owner, fuel or gearbox, and hover over the correlation matrix.
- **Vehicle valuation** • Change the quote, repairs, margin or relocation costs. Compare the profit line with the target and review the same car across cities.
- **Model performance** • Rank models by error or R². Inspect actual versus predicted prices and the distribution of residuals.
- **Data quality** • Compare raw and capped distances and review missing values by feature.

Plotly powers interactive charts in Streamlit. The notebook retains Seaborn and Matplotlib for reproducible static analysis.

## Decisions supported

- **Plan inventory.** Coimbatore's median was ₹8.305 lakh and Kolkata's was ₹3.75 lakh. Compare similar cars before using this gap to plan transfers. City medians combine different mixes of vehicles.
- **Set comparable groups.** Power ranked strongly with price (Spearman ρ = 0.760), followed by engine capacity (0.677). Older cars tended to cost less (−0.491). Start with model, fuel and transmission, then check age and power. These are unadjusted associations.
- **Screen a purchase.** At ₹6 lakh estimated resale, a 12% target gross margin and ₹25,000 in costs imply a ₹5.03 lakh ceiling. Lower the expected resale price to stress-test the deal. The app also compares cities after a user-defined relocation cost and flags thin peer groups.
- **Review uncertainty.** Compare errors by city, brand, fuel and gearbox. Require an inspection and recent verified sales before acting. No sale dates, demand, condition reports or realised margins are available.

## Reproduce locally

Use Python 3.12. On Windows, extract the project and double-click **run.cmd**. For manual setup see [DEPLOY.md](DEPLOY.md).

The app fetches [Used Cars Price Prediction by Avi Kasliwal on Kaggle](https://www.kaggle.com/datasets/avikasliwal/used-cars-price-prediction) at startup unless a local copy exists. No API key is required for the tested public download. The archive is excluded because redistribution terms are unclear. Keep raw files out of Git. If Kaggle blocks cloud requests, open the sidebar fallback and provide the original train-data.csv. Only the verified snapshot is accepted.

## Data and methods

The labelled CSV has 14 columns including a row index, leaving 13 named fields including Price. The unlabelled Kaggle test file is excluded from scoring. The model uses 14 inputs after feature engineering. Brand and model family come from the name, with a two-token heuristic that can merge different trims. Age uses 2019 as reference. Distance per year uses a minimum denominator of one. Missing or nonpositive specifications are treated as unknown. Efficiency in km/kg and km/l stays separate. New_Price is excluded due to 5,195 missing values.

Pandas and NumPy handle profiling and cleaning. Seaborn and Matplotlib show distributions, rank correlations and error patterns. Scikit-learn pipelines fit IQR caps on odometer and annual distance, median specification imputation, scaling and one-hot encoding on training data only. Power and price extremes are kept to represent luxury vehicles.

| Method | MAE (₹ lakh) | RMSE (₹ lakh) | R² | Median absolute % error |
|---|---:|---:|---:|---:|
| Median | 6.03 | 11.49 | −0.119 | 51.66 |
| Multiple linear regression | 1.35 | 3.53 | 0.894 | 9.71 |
| Ridge regression | 1.39 | 3.24 | 0.911 | 10.02 |
| Random forest | 1.50 | 3.51 | 0.896 | 11.23 |

All three fitted models predict log price and return rupee-lakh estimates. The dashboard uses Ridge for regularisation and lower RMSE. Multiple linear regression had the best MAE. A random split with seed 42 gives 4,213 training, 903 calibration and 903 test rows. Split-conformal intervals use the 814th smallest absolute log residual on calibration data and cover 89.8% of test listings. Coverage depends on comparable future data. Repeated variants across splits can make results optimistic for unfamiliar vehicles.

## Repository guide

| File | Purpose |
|---|---|
| app.py | Streamlit dashboard, filters, scenario tools and exports |
| engine.py | Data validation, transformations, estimation and evaluation |
| fetch.py | Optional offline cache with SHA-256 verification |
| analysis.ipynb | Executed EDA, validation and a worked dealer example |
| tests/test_project.py | Data, modelling, scenario and dashboard tests |
| .github/workflows/tests.yml | Run tests on pushes and pull requests |

The app retrains in memory once per cached dataset and process. The optional notebook can be run with JupyterLab installed in the same environment. For live use, collect newer listings, separate train and test by date, validate by model family and recalibrate intervals.
