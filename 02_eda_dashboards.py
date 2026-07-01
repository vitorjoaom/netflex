"""
Netflix Titles — Exploratory Data Analysis
=============================================
Computes catalog KPIs with pandas/numpy and generates interactive Plotly
figures (donut, trend, bars, heatmap). Figures are exported as HTML
fragments + a KPI json, both consumed by 04_generate_dashboard.py.
Run 01_data_cleaning.py first.
"""

import os
import json
import warnings
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

warnings.filterwarnings("ignore")

DATA_PATH = r"D:\João Vitor\Documents\Programas\netflix-analysis\data"
OUT_PATH = r"D:\João Vitor\Documents\Programas\netflix-analysis\outputs"
FRAG_PATH = os.path.join(OUT_PATH, "fragments")
os.makedirs(FRAG_PATH, exist_ok=True)

# ── Netflix-inspired dark palette ────────────────────────────────────────────

RED = "#E50914"
GOLD = "#F5C518"
TEAL = "#2CB1BC"
PURPLE = "#B565D8"
GRAY = "#8C8C8C"
BG = "#141414"
PANEL = "#1F1F1F"
GRID = "#2E2E2E"
TEXT = "#F5F5F1"

PALETTE = [RED, GOLD, TEAL, PURPLE, "#4C9F70", "#E58E26", "#5B8DEF", "#D65DB1"]

LAYOUT_BASE = dict(
    paper_bgcolor=BG,
    plot_bgcolor=PANEL,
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


# ── load ──────────────────────────────────────────────────────────────────────

print("Loading clean data...")
df = pd.read_csv(os.path.join(DATA_PATH, "netflix_clean.csv"))
df["date_added"] = pd.to_datetime(df["date_added"])
df["genre_list"] = df["listed_in"].str.split(",").apply(lambda lst: [g.strip() for g in lst])
print(f"  {len(df):,} rows loaded")

kpis = {}
kpis["total_titles"] = int(len(df))
kpis["pct_movies"] = round((df["type"] == "Movie").mean() * 100, 1)
kpis["pct_tv"] = round((df["type"] == "TV Show").mean() * 100, 1)
kpis["n_countries"] = int(df["primary_country"].replace("Unknown", np.nan).nunique())
kpis["n_genres"] = int(df["genre_list"].explode().nunique())
kpis["avg_movie_duration"] = round(df["duration_minutes"].mean(), 0)
kpis["avg_tv_seasons"] = round(df["duration_seasons"].mean(), 1)

# ── 01 — Content type donut ───────────────────────────────────────────────────

print("\n[01] Content type split...")
type_counts = df["type"].value_counts()
fig1 = go.Figure(go.Pie(
    labels=type_counts.index, values=type_counts.values, hole=0.55,
    marker=dict(colors=[RED, GOLD], line=dict(color=BG, width=2)),
    textinfo="label+percent", textfont=dict(size=14, color=TEXT),
))
fig1.update_layout(title="Movies vs. TV Shows in the Catalog")
save_fragment(fig1, "01_content_type_donut")

# ── 02 — Titles added by year (stacked area) ─────────────────────────────────

print("[02] Titles added per year...")
year_type = df.groupby(["year_added", "type"]).size().unstack(fill_value=0)
peak_year = int(year_type.sum(axis=1).idxmax())
kpis["peak_year_added"] = peak_year

yoy = year_type.sum(axis=1)
# Drop trailing sparse years (e.g. a handful of stray rows logged in an
# otherwise-unpopulated year) so growth is measured between two full years.
valid_years = yoy[yoy >= yoy.max() * 0.05]
last_two = valid_years.tail(2)
if len(last_two) == 2:
    prev, curr = last_two.values
    kpis["yoy_growth"] = round(((curr - prev) / prev) * 100, 1) if prev else 0.0
else:
    kpis["yoy_growth"] = 0.0

fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=year_type.index, y=year_type.get("Movie", pd.Series(dtype=float)),
                           name="Movies", mode="lines", stackgroup="one",
                           line=dict(color=RED, width=0.5), fillcolor="rgba(229,9,20,0.6)"))
fig2.add_trace(go.Scatter(x=year_type.index, y=year_type.get("TV Show", pd.Series(dtype=float)),
                           name="TV Shows", mode="lines", stackgroup="one",
                           line=dict(color=GOLD, width=0.5), fillcolor="rgba(245,197,24,0.6)"))
fig2.update_layout(title="Titles Added per Year", xaxis_title="Year", yaxis_title="Number of titles")
save_fragment(fig2, "02_titles_by_year_added")

# ── 03 — Top 10 countries ─────────────────────────────────────────────────────

print("[03] Top countries...")
country_exp = df.assign(country=df["country"].str.split(",")).explode("country")
country_exp["country"] = country_exp["country"].str.strip()
country_exp = country_exp[country_exp["country"] != "Unknown"]
top_countries = country_exp["country"].value_counts().head(10).sort_values()
kpis["top_country"] = top_countries.idxmax()

fig3 = go.Figure(go.Bar(
    x=top_countries.values, y=top_countries.index, orientation="h",
    marker=dict(color=top_countries.values, colorscale=[[0, PANEL], [1, RED]]),
    text=top_countries.values, textposition="outside",
))
fig3.update_layout(title="Top 10 Countries by Number of Titles", xaxis_title="Number of titles")
save_fragment(fig3, "03_top_countries_bar")

# ── 04 — Top 15 genres ────────────────────────────────────────────────────────

print("[04] Top genres...")
genre_counts = df["genre_list"].explode().value_counts().head(15).sort_values()
kpis["top_genre"] = genre_counts.idxmax()

fig4 = go.Figure(go.Bar(
    x=genre_counts.values, y=genre_counts.index, orientation="h",
    marker=dict(color=genre_counts.values, colorscale=[[0, PANEL], [1, GOLD]]),
    text=genre_counts.values, textposition="outside",
))
fig4.update_layout(title="Top 15 Most Frequent Genres", xaxis_title="Number of titles")
save_fragment(fig4, "04_top_genres_bar")

# ── 05 — Rating distribution ──────────────────────────────────────────────────

print("[05] Rating distribution...")
rating_order = ["G", "TV-Y", "TV-G", "PG", "TV-Y7", "TV-Y7-FV", "TV-PG", "PG-13",
                 "TV-14", "R", "TV-MA", "NC-17", "NR", "UR"]
rating_counts = df["rating"].value_counts()
rating_counts = rating_counts.reindex([r for r in rating_order if r in rating_counts.index])

fig5 = go.Figure(go.Bar(
    x=rating_counts.index, y=rating_counts.values,
    marker=dict(color=PALETTE * 3),
    text=rating_counts.values, textposition="outside",
))
fig5.update_layout(title="Distribution by Content Rating", xaxis_title="Rating", yaxis_title="Number of titles")
save_fragment(fig5, "05_rating_distribution")

# ── 06 — Movie duration histogram ─────────────────────────────────────────────

print("[06] Movie duration...")
movie_dur = df.loc[df["type"] == "Movie", "duration_minutes"].dropna()
fig6 = go.Figure(go.Histogram(
    x=movie_dur, nbinsx=50, marker=dict(color=RED, line=dict(color=BG, width=0.5)),
))
fig6.add_vline(x=movie_dur.median(), line_dash="dash", line_color=GOLD,
               annotation_text=f"Median: {movie_dur.median():.0f} min", annotation_font_color=TEXT)
fig6.update_layout(title="Movie Duration Distribution", xaxis_title="Duration (min)", yaxis_title="Number of movies")
save_fragment(fig6, "06_movie_duration_hist")

# ── 07 — TV seasons bar ───────────────────────────────────────────────────────

print("[07] TV seasons...")
seasons = df.loc[df["type"] == "TV Show", "duration_seasons"].dropna().astype(int)
seasons_capped = seasons.clip(upper=8).replace(8, "8+")
seasons_counts = seasons_capped.value_counts().reindex(
    [1, 2, 3, 4, 5, 6, 7, "8+"], fill_value=0
)

fig7 = go.Figure(go.Bar(
    x=[str(s) for s in seasons_counts.index], y=seasons_counts.values,
    marker=dict(color=TEAL),
    text=seasons_counts.values, textposition="outside",
))
fig7.update_layout(title="Number of Seasons per TV Show", xaxis_title="Seasons", yaxis_title="Number of shows")
save_fragment(fig7, "07_tv_seasons_bar")

# ── 08 — Heatmap: titles added by month x year ────────────────────────────────

print("[08] Month x year heatmap...")
recent = df[df["year_added"] >= df["year_added"].max() - 9]
month_order = ["January", "February", "March", "April", "May", "June", "July",
                "August", "September", "October", "November", "December"]
heat = recent.groupby(["month_added", "year_added"]).size().unstack(fill_value=0)
heat = heat.reindex(month_order)

fig8 = go.Figure(go.Heatmap(
    z=heat.values, x=heat.columns, y=heat.index,
    colorscale=[[0, PANEL], [0.5, "#7A1014"], [1, RED]],
    colorbar=dict(title="Titles"),
))
fig8.update_layout(title="Seasonality: Titles Added by Month/Year (last 10 years)")
save_fragment(fig8, "08_heatmap_month_year")

# ── 09 — Top directors ────────────────────────────────────────────────────────

print("[09] Top directors...")
top_directors = df[df["director"] != "Unknown"]["director"].value_counts().head(10).sort_values()

fig9 = go.Figure(go.Bar(
    x=top_directors.values, y=top_directors.index, orientation="h",
    marker=dict(color=PURPLE),
    text=top_directors.values, textposition="outside",
))
fig9.update_layout(title="Top 10 Directors by Number of Titles", xaxis_title="Number of titles")
save_fragment(fig9, "09_top_directors_bar")

# ── export KPIs ────────────────────────────────────────────────────────────────

with open(os.path.join(OUT_PATH, "kpis_eda.json"), "w", encoding="utf-8") as f:
    json.dump(kpis, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 60)
print("INSIGHTS")
print("=" * 60)
print(f"  Total titles           : {kpis['total_titles']:,}")
print(f"  Movies / TV Shows      : {kpis['pct_movies']}% / {kpis['pct_tv']}%")
print(f"  Countries represented  : {kpis['n_countries']}")
print(f"  Unique genres          : {kpis['n_genres']}")
print(f"  Avg. duration (movie)  : {kpis['avg_movie_duration']:.0f} min")
print(f"  Avg. seasons (TV)      : {kpis['avg_tv_seasons']}")
print(f"  Peak year (added)      : {kpis['peak_year_added']}")
print(f"  YoY growth             : {kpis['yoy_growth']}%")
print(f"  Leading country        : {kpis['top_country']}")
print(f"  Leading genre          : {kpis['top_genre']}")
print("\n[DONE] 9 charts + KPIs exported -> outputs/fragments/")
