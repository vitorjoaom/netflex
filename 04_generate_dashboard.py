"""
Netflix Titles — Dashboard Builder
=====================================
Assembles the KPI json files + Plotly chart fragments produced by
02_eda_dashboards.py and 03_predictive_analysis.py into a single
self-contained, interactive HTML dashboard.
Run 01, 02 and 03 first.
"""

import json
import os

OUT_PATH = r"D:\João Vitor\Documents\Programas\netflix-analysis\outputs"
FRAG_PATH = os.path.join(OUT_PATH, "fragments")
DASHBOARD_PATH = r"D:\João Vitor\Documents\Programas\netflix-analysis\netflix_dashboard.html"


def load_json(name):
    with open(os.path.join(OUT_PATH, name), encoding="utf-8") as f:
        return json.load(f)


def load_fragment(name):
    with open(os.path.join(FRAG_PATH, f"{name}.html"), encoding="utf-8") as f:
        return f.read()


print("Loading KPIs and chart fragments...")
kpis = {**load_json("kpis_eda.json"), **load_json("kpis_predictive.json")}

kpi_cards = [
    ("🎬", f"{kpis['total_titles']:,}", "Titles in the catalog"),
    ("🎞️", f"{kpis['pct_movies']}%", "Are movies"),
    ("📺", f"{kpis['pct_tv']}%", "Are TV shows"),
    ("🌎", f"{kpis['n_countries']}", "Countries represented"),
    ("🏷️", f"{kpis['n_genres']}", "Unique genres"),
    ("⏱️", f"{kpis['avg_movie_duration']:.0f} min", "Average movie duration"),
    ("📚", f"{kpis['avg_tv_seasons']}", "Average seasons per show"),
    ("📈", f"{kpis['peak_year_added']}", "Peak year for additions"),
    ("📊", f"{kpis['yoy_growth']:+.1f}%", "Growth (last 2 years)"),
    ("🇺🇸", kpis["top_country"], "Leading country by titles"),
    ("🎭", kpis["top_genre"], "Most frequent genre"),
    ("🤖", f"{kpis['classifier_accuracy']}%", "Predictive model accuracy"),
]

sections = [
    ("01_content_type_donut", "Catalog Breakdown", "Share of movies vs. TV shows available on the platform."),
    ("02_titles_by_year_added", "Catalog Growth", "Volume of titles added per year, split by content type."),
    ("03_top_countries_bar", "Content Origin", "Countries that contribute the most titles to the global catalog."),
    ("04_top_genres_bar", "Top Genres", "Most recurring content categories on the platform."),
    ("05_rating_distribution", "Content Rating", "Distribution of titles by recommended age rating."),
    ("06_movie_duration_hist", "Movie Duration", "How movie runtimes (in minutes) are distributed across the catalog."),
    ("07_tv_seasons_bar", "TV Show Seasons", "Number of shows grouped by how many seasons they released."),
    ("08_heatmap_month_year", "Release Seasonality", "Months and years with the highest volume of additions over the last 10 years."),
    ("09_top_directors_bar", "Most Frequent Directors", "Directors with the highest number of titles in the catalog."),
    ("10_feature_importance", "Predictive Model — Features", "Which variables most influence the content-type prediction (Movie vs. TV Show)."),
    ("11_confusion_matrix", "Predictive Model — Performance", "Confusion matrix of the Random Forest classifier on the test set."),
    ("12_forecast_titles", "Future Projection", "Historical trend and forecast of titles added in the coming years."),
]

kpi_html = "\n".join(
    f"""      <div class="kpi-card">
        <div class="kpi-icon">{icon}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-label">{label}</div>
      </div>"""
    for icon, value, label in kpi_cards
)

section_html = "\n".join(
    f"""    <section class="chart-section">
      <h2>{title}</h2>
      <p class="chart-desc">{desc}</p>
      <div class="chart-box">{load_fragment(frag)}</div>
    </section>"""
    for frag, title, desc in sections
)

html = f"""<!DOCTYPE html>
<html lang="pt-br">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Netflix Titles — Insights Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{
    --red: #E50914;
    --gold: #F5C518;
    --bg: #0B0B0B;
    --panel: #1A1A1A;
    --panel-alt: #1F1F1F;
    --grid: #2E2E2E;
    --text: #F5F5F1;
    --muted: #A6A6A6;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: "Helvetica Neue", "Segoe UI", Arial, sans-serif;
  }}
  header {{
    padding: 40px 6vw 24px;
    background: linear-gradient(180deg, rgba(229,9,20,0.15), transparent);
    border-bottom: 1px solid var(--grid);
  }}
  header h1 {{
    margin: 0;
    font-size: 2.4rem;
    letter-spacing: -0.5px;
  }}
  header h1 span {{ color: var(--red); }}
  header p {{
    color: var(--muted);
    max-width: 720px;
    margin-top: 10px;
  }}
  main {{ padding: 10px 6vw 60px; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 16px;
    margin: 24px 0 48px;
  }}
  .kpi-card {{
    background: var(--panel);
    border: 1px solid var(--grid);
    border-radius: 12px;
    padding: 20px 16px;
    text-align: center;
    transition: transform 0.15s ease, border-color 0.15s ease;
  }}
  .kpi-card:hover {{
    transform: translateY(-4px);
    border-color: var(--red);
  }}
  .kpi-icon {{ font-size: 1.6rem; }}
  .kpi-value {{
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--gold);
    margin: 6px 0 2px;
  }}
  .kpi-label {{
    font-size: 0.8rem;
    color: var(--muted);
  }}
  .chart-section {{
    background: var(--panel-alt);
    border: 1px solid var(--grid);
    border-radius: 14px;
    padding: 24px 24px 8px;
    margin-bottom: 28px;
  }}
  .chart-section h2 {{
    margin: 0 0 4px;
    font-size: 1.3rem;
  }}
  .chart-desc {{
    color: var(--muted);
    margin: 0 0 12px;
    font-size: 0.9rem;
  }}
  .chart-box {{ width: 100%; }}
  .chart-box .plotly-graph-div {{ width: 100% !important; }}
  footer {{
    text-align: center;
    color: var(--muted);
    padding: 30px;
    font-size: 0.85rem;
    border-top: 1px solid var(--grid);
  }}
</style>
</head>
<body>
  <header>
    <h1><span>NETFLIX</span> Titles — Insights Dashboard</h1>
    <p>Data cleaning with pandas, exploratory analysis with NumPy and Plotly, and
    predictive models with scikit-learn (Movie/TV Show classification and catalog
    growth forecasting). Every chart below is interactive: hover, zoom, or click a
    legend entry to filter series.</p>
  </header>
  <main>
    <div class="kpi-grid">
{kpi_html}
    </div>
{section_html}
  </main>
  <footer>Netflix Titles Dataset · Pipeline: pandas → numpy → scikit-learn → Plotly</footer>
</body>
</html>
"""

with open(DASHBOARD_PATH, "w", encoding="utf-8") as f:
    f.write(html)

print(f"\n[DONE] Dashboard generated -> {DASHBOARD_PATH}")
