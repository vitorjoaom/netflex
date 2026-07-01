# Netflix Titles — Data Analysis & Interactive Dashboard

An end-to-end data pipeline over the Netflix titles catalog (8,809 movies
and TV shows): data cleaning with **pandas**, exploratory analysis with
**NumPy**, predictive modeling with **scikit-learn**, and interactive
visualization with **Plotly** — all wrapped up in a single self-contained
HTML dashboard with 12 charts and 12 KPI cards.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![pandas](https://img.shields.io/badge/pandas-data%20cleaning-150458)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E)
![Plotly](https://img.shields.io/badge/Plotly-interactive%20charts-3F4F75)

## Dataset

`netflix_titles.csv` — a public catalog snapshot with columns such as
`type`, `title`, `director`, `cast`, `country`, `date_added`,
`release_year`, `rating`, `duration`, `listed_in` (genres) and
`description`.

The raw file has a couple of real-world data quality issues that are
handled explicitly in the cleaning step:

- **Encoding**: the export is not valid UTF-8 (Windows/Excel artifact) —
  read with `latin-1` to decode every byte losslessly.
- **Trailing empty columns**: every row has 14 stray trailing commas,
  producing all-NaN `Unnamed: 12..25` columns — dropped.
- **`rating`/`duration` column swap**: a handful of rows (e.g. the Louis
  C.K. comedy specials) have the duration ("74 min") stuck in the
  `rating` column with a blank `duration` — detected and fixed.

## Pipeline

| Script | What it does |
|---|---|
| [`01_data_cleaning.py`](01_data_cleaning.py) | Fixes encoding, drops empty columns, repairs the rating/duration swap, handles missing values, parses dates, and engineers features (`year_added`, `month_added`, `duration_minutes`, `duration_seasons`, `primary_country`, `genre_count`, `country_count`, `decade`, `years_to_add`). Exports `data/netflix_clean.csv`. |
| [`02_eda_dashboards.py`](02_eda_dashboards.py) | Exploratory analysis with pandas/NumPy: content-type split, yearly growth, top countries/genres/directors, content ratings, movie duration, TV seasons, and release seasonality. Produces 9 interactive Plotly charts and `outputs/kpis_eda.json`. |
| [`03_predictive_analysis.py`](03_predictive_analysis.py) | Two scikit-learn models: **(A)** a `RandomForestClassifier` predicting Movie vs. TV Show from catalog metadata (rating, genre count, country, release year) — reports accuracy, feature importance, and a confusion matrix; **(B)** a linear regression forecasting how many titles will be added per year over the next 5 years, with a confidence band. Produces 3 charts and `outputs/kpis_predictive.json`. |
| [`04_generate_dashboard.py`](04_generate_dashboard.py) | Assembles all KPIs and chart fragments into a single self-contained page, [`netflix_dashboard.html`](netflix_dashboard.html), with a dark Netflix-inspired theme. |
| [`run_all.py`](run_all.py) | Runs the four scripts above in order. |

## How to run

```bash
pip install pandas numpy scikit-learn plotly
python run_all.py
```

Then open `netflix_dashboard.html` in your browser — every chart is
interactive (hover for details, scroll/drag to zoom, click a legend
entry to toggle a series).

## Key insights

- The catalog is ~70% movies and ~30% TV shows.
- The United States is the leading country of origin; **International
  Movies** is the most frequent genre tag.
- Catalog additions grew sharply through 2019, then declined in the
  following years.
- A Random Forest classifier predicts content type (Movie vs. TV Show)
  from metadata alone with **78.7% accuracy** — content rating and
  country of origin are the most influential features.

## Project structure

```
netflix-analysis/
├── 01_data_cleaning.py
├── 02_eda_dashboards.py
├── 03_predictive_analysis.py
├── 04_generate_dashboard.py
├── run_all.py
├── data/
│   └── netflix_clean.csv
├── outputs/
│   ├── kpis_eda.json
│   ├── kpis_predictive.json
│   └── fragments/          # individual Plotly chart HTML fragments
└── netflix_dashboard.html  # final interactive dashboard
```
