# Run and publish Used Car Price Predictor

## Updating an existing deployment

Keep your current repository, branch, Streamlit address and local environment. Copy the contents of the extracted folder into your existing repository root beside app.py. Include .streamlit/config.toml and tests/test_project.py. Preserve .git and any local secrets. Review any local edits before replacing files.

With your existing environment activated, run these commands from the repository root.

```powershell
python -m pip install -r requirements.txt pytest
python -m pytest -q
python -m streamlit run app.py
```

Check the dashboard and press Ctrl+C. Review the changes before committing.

```powershell
git add app.py requirements.txt .streamlit/config.toml README.md DEPLOY.md analysis.ipynb tests/test_project.py
git diff --cached --stat
git commit -m "Rename Used Car Price Predictor and add interactive Plotly charts"
git push
```

Streamlit will rebuild from the connected branch. The steps below apply to new repositories.

## 1. Windows and VS Code

Extract the ZIP first. Open the used-car-price-predictor folder containing app.py in VS Code. Install Python 3.12 and Git if needed. Double-click run.cmd for an automatic launch or use the following commands in a PowerShell terminal.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt pytest
.\.venv\Scripts\python.exe fetch.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Expect five passing tests. Open http://localhost:8501 and allow the models to train. Stop with Ctrl+C. On later runs use only the final command. On Linux or macOS use python3.12 and .venv/bin/python in place of the Windows commands.

If the download fails, get the ZIP from [Kaggle](https://www.kaggle.com/datasets/avikasliwal/used-cars-price-prediction). Create a data folder and copy train-data.csv there as train.csv without editing or saving in Excel. The original bytes are checked. Keep the file untracked.

## 2. GitHub

Sign in as anuragarya-pixel and [create an empty repository](https://github.com/new) named used-car-price-predictor. Leave README, licence and gitignore unchecked. Choose visibility. Run from the extracted folder.

```powershell
git init
git add .
git status --short
```

Confirm app.py, .github/workflows/tests.yml and .streamlit/config.toml appear. Verify that no data folder, virtual environment or secrets are staged. Then run

```powershell
git commit -m "Build used car pricing and dealer analytics dashboard"
git branch -M main
git remote add origin https://github.com/anuragarya-pixel/used-car-price-predictor.git
git remote -v
git push -u origin main
```

Complete browser authentication. Open the repository's Actions tab and check Tests. CI downloads Kaggle data and requires network access. If Git requests identity, configure your own Git name and verified email before retrying the commit.

## 3. Streamlit Community Cloud

1. Sign in at [Community Cloud](https://share.streamlit.io/) and connect the GitHub account that administers the repository.
2. Select **Create app** and choose deployment from GitHub.
3. Select **anuragarya-pixel/used-car-price-predictor**, branch **main**, entrypoint **app.py**.
4. In Advanced settings choose Python **3.12**. No secrets are needed. Choose an available subdomain and deploy.
5. Check the logs for dependency or Kaggle errors. Confirm that Market overview shows 6,019 listings. Open Vehicle valuation and change the odometer. Verify the model scores and CSV downloads.
6. Add your actual app URL to the repository About section. Check app visibility from a private browser before sharing with recruiters.

If the host blocks Kaggle, use the original train-data.csv in the sidebar for that session. For unattended hosting verify the host can download the dataset. Do not commit credentials or raw data. For later updates run tests, stage only intended changes, commit and push to main. Community Cloud follows the connected branch.

[Streamlit deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
