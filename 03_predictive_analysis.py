"""
Netflix Titles — Predictive Analysis
=======================================
Two ML tasks with scikit-learn:
  A) Classification — predict content type (Movie / TV Show) from
     catalog metadata (rating, genres, country, release year...).
  B) Forecast — project how many titles Netflix will add per year,
     extrapolating the historical trend with linear regression.
Run 01_data_cleaning.py and 02_eda_dashboards.py first.
"""

import os
import json
import warnings
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")

DATA_PATH = r"D:\João Vitor\Documents\Programas\netflix-analysis\data"
OUT_PATH = r"D:\João Vitor\Documents\Programas\netflix-analysis\outputs"
FRAG_PATH = os.path.join(OUT_PATH, "fragments")
os.makedirs(FRAG_PATH, exist_ok=True)

RED, GOLD, TEAL, PURPLE = "#E50914", "#F5C518", "#2CB1BC", "#B565D8"
BG, PANEL, GRID, TEXT = "#141414", "#1F1F1F", "#2E2E2E", "#F5F5F1"

LAYOUT_BASE = dict(
    paper_bgcolor=BG, plot_bgcolor=PANEL,
    font=dict(color=TEXT, family="Helvetica Neue, Segoe UI, Arial", size=13),
    title_font=dict(size=18, color=TEXT),
    legend=dict(bgcolor=BG, bordercolor=GRID, borderwidth=1),
    margin=dict(t=60, l=50, r=30, b=50),
)


def save_fragment(fig, name):
    fig.update_layout(**LAYOUT_BASE)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    path = os.path.join(FRAG_PATH, f"{name}.html")
    fig.write_html(path, full_html=False, include_plotlyjs=False, config={"displaylogo": False})
    print(f"  [saved] {name}.html")


print("Loading clean data...")
df = pd.read_csv(os.path.join(DATA_PATH, "netflix_clean.csv"))
print(f"  {len(df):,} rows loaded")

kpis = {}

# ══════════════════════════════════════════════════════════════════════════
# A) CLASSIFICATION — Movie vs TV Show
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("MODEL A — Classification: Movie vs TV Show")
print("=" * 60)

top_countries = df["primary_country"].value_counts().head(9).index
model_df = df.copy()
model_df["country_grp"] = np.where(model_df["primary_country"].isin(top_countries),
                                    model_df["primary_country"], "Other")

le_rating = LabelEncoder().fit(model_df["rating"])
le_country = LabelEncoder().fit(model_df["country_grp"])
le_target = LabelEncoder().fit(model_df["type"])  # Movie=0, TV Show=1

features = pd.DataFrame({
    "rating_enc": le_rating.transform(model_df["rating"]),
    "country_enc": le_country.transform(model_df["country_grp"]),
    "release_year": model_df["release_year"],
    "genre_count": model_df["genre_count"],
    "country_count": model_df["country_count"],
    "years_to_add": model_df["years_to_add"].fillna(model_df["years_to_add"].median()),
})
target = le_target.transform(model_df["type"])

X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.25, random_state=42, stratify=target
)

clf = RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42, n_jobs=-1)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
kpis["classifier_accuracy"] = round(acc * 100, 1)
print(f"  Accuracy: {acc * 100:.1f}%")
print(classification_report(y_test, y_pred, target_names=le_target.classes_))

# Feature importance chart
importances = pd.Series(clf.feature_importances_, index=features.columns).sort_values()
fig10 = go.Figure(go.Bar(
    x=importances.values, y=importances.index, orientation="h",
    marker=dict(color=TEAL), text=[f"{v:.1%}" for v in importances.values], textposition="outside",
))
fig10.update_layout(title="Feature Importance — Movie/TV Show Classifier", xaxis_title="Importance")
save_fragment(fig10, "10_feature_importance")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
fig11 = go.Figure(go.Heatmap(
    z=cm, x=[f"Pred: {c}" for c in le_target.classes_], y=[f"Real: {c}" for c in le_target.classes_],
    colorscale=[[0, PANEL], [1, RED]], text=cm, texttemplate="%{text}",
    textfont=dict(size=16, color=TEXT),
))
fig11.update_layout(title=f"Confusion Matrix (Accuracy: {acc*100:.1f}%)")
save_fragment(fig11, "11_confusion_matrix")

# ══════════════════════════════════════════════════════════════════════════
# B) FORECAST — titles added per year
# ══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("MODEL B — Forecast: Titles Added per Year")
print("=" * 60)

yearly = df.groupby("year_added").size()
# Trailing sparse years (a couple of stray rows in an otherwise-empty year)
# distort the trend line — keep only years with meaningful volume.
yearly = yearly[yearly >= yearly.max() * 0.05]

X_years = yearly.index.values.reshape(-1, 1)
y_counts = yearly.values

lr = LinearRegression().fit(X_years, y_counts)
future_years = np.arange(X_years.min(), X_years.max() + 6).reshape(-1, 1)
forecast = lr.predict(future_years)
forecast = np.clip(forecast, 0, None)

residuals = y_counts - lr.predict(X_years)
std_res = np.std(residuals)

kpis["forecast_next_year"] = int(round(forecast[-5]))
kpis["forecast_trend"] = "growth" if lr.coef_[0] > 0 else "decline"

fig12 = go.Figure()
fig12.add_trace(go.Scatter(
    x=future_years.flatten().tolist() + future_years.flatten().tolist()[::-1],
    y=(forecast + 1.5 * std_res).tolist() + np.clip(forecast - 1.5 * std_res, 0, None).tolist()[::-1],
    fill="toself", fillcolor="rgba(229,9,20,0.15)", line=dict(color="rgba(0,0,0,0)"),
    name="Confidence interval",
))
fig12.add_trace(go.Scatter(
    x=X_years.flatten(), y=y_counts, mode="lines+markers", name="Historical",
    line=dict(color=GOLD, width=3), marker=dict(size=8),
))
fig12.add_trace(go.Scatter(
    x=future_years.flatten(), y=forecast, mode="lines", name="Forecast (linear regression)",
    line=dict(color=RED, width=3, dash="dash"),
))
fig12.update_layout(title="Forecast of Titles Added per Year", xaxis_title="Year", yaxis_title="Number of titles")
save_fragment(fig12, "12_forecast_titles")

# ── export KPIs ────────────────────────────────────────────────────────────────

with open(os.path.join(OUT_PATH, "kpis_predictive.json"), "w", encoding="utf-8") as f:
    json.dump(kpis, f, ensure_ascii=False, indent=2)

print(f"\n  Classifier accuracy    : {kpis['classifier_accuracy']}%")
print(f"  Growth trend           : {kpis['forecast_trend']}")
print("\n[DONE] Models trained and 3 charts exported -> outputs/fragments/")
