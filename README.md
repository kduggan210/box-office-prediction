# Predicting Domestic Box Office Revenue


Regression models that predict a wide-release movie's total
domestic (North America) gross from information available before release (budget,
genre, runtime, MPAA rating, studio, release timing, franchise status, and director /
lead actor track records). We build the dataset ourselves, then examine four
algorithms by applying each one to it: Linear Regression, Ridge Regression, Random
Forest, and XGBoost.

## Status

| Step | Script | Status |
|------|--------|--------|
| Box Office Mojo yearly lists (cross-check data) | `src/bom_import.py years` | done |
| Weekend charts -> complete wide-release list | `src/bom_weekends.py` | done |
| BOM release pages (gross, budget, MPAA, runtime, dates, IMDb ID) | `src/bom_releases.py` | done |
| TMDB join (budget, franchise, studios, cast, crew) | `src/tmdb_import.py` | done |
| Export joined data to CSV | `src/export_csv.py` | done |
| Cleaning (re-releases, wide-release date, genres) | `src/build_dataset.py` | done |
| CPI inflation adjustment | `src/adjust_cpi.py` | done |
| Franchise release dates (for the sequel flag) | `src/tmdb_collections.py` | done |
| Feature engineering (56 features, 7 groups) | `src/build_features.py` | done |
| Exploratory data analysis | `src/eda.py` | done |
| Linear regression | `src/model_linear.py` | done |
| Ridge regression | `src/model_ridge.py` | done |
| Random forest | `src/model_random_forest.py` | done |
| XGBoost | `src/model_xgboost.py` | done |
| Time split vs random split (cost of the market shift) | `src/model_random_split.py` | done |
| Error analysis (by year, by budget band, worst misses) | `src/model_error_analysis.py` | done |
| Lasso regression (extra; shows which features survive a penalty) | `src/model_lasso.py` | done |
| Follow-up analyses (missing-budget bias, bootstrap intervals, feature-group importance) | `src/followup_analysis.py` | done |

## Setup

Python 3.10+ recommended (results in this README were produced with Python 3.15.2).

```
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
python -m pip install -r requirements.txt
```

`requirements.txt` includes pandas, scikit-learn, xgboost and matplotlib.

Get a TMDB API key and set it as an environment variable (never commit it).
Only the TMDB steps need it (`tmdb_import.py`, `tmdb_collections.py`):

```
$env:TMDB_API_KEY = "your_key_here"   # PowerShell, current session only
```

**Always run scripts from the repository root**, because paths like `data/raw/...`
are relative to the working directory.

## Running the pipeline

Each download step caches raw HTML/JSON under `data/raw/`, so reruns are fast and
polite to the source sites (2-second delay between uncached requests to Box Office
Mojo).

```
python src/bom_import.py years        # yearly lists (cross-check data)
python src/bom_weekends.py            # all weekends 2000-2025 -> table bom_wide
python src/bom_releases.py            # per-film details for every wide release
python src/tmdb_import.py             # budget, franchise, studios, cast and crew from TMDB
python src/export_csv.py              # small CSVs of the joined data for git
python src/build_dataset.py           # cleaned modeling table -> movies_clean.csv
python src/adjust_cpi.py              # constant-dollar columns -> movies_adjusted.csv
python src/tmdb_collections.py        # release dates of every film in each franchise
python src/build_features.py          # features.csv, feature_groups.csv
python src/eda.py                     # figures and summary tables for exploration
```

Then the four models. Each is a short, standalone script (no shared helper file):

```
python src/model_linear.py
python src/model_ridge.py
python src/model_random_forest.py     # about a minute or two
python src/model_xgboost.py           # needs: python -m pip install xgboost
```

And the two follow-up analyses, which refit all four models with the settings
chosen above (a few minutes each):

```
python src/model_random_split.py      # same models, time split vs random split
python src/model_error_analysis.py    # error by year and budget band, worst misses
```

Two scripts were added after the final report (a few minutes in total):

```
python src/model_lasso.py             # lasso: an extra model that also shows which features survive a penalty
python src/followup_analysis.py       # missing-budget bias, bootstrap intervals, feature-group importance
                                      # (writes CSV tables to reports/tables/)
```

Everything from `build_dataset.py` onward reads only the committed CSVs, so it can
run without the database or the raw cache. Random seeds are fixed, so the model
scripts reproduce the results below. (XGBoost uses row subsampling and can differ
slightly across xgboost versions and thread counts, so pin versions with
`python -m pip freeze` if you need exact numbers.)

Notes:

- `bom_releases.py` takes about 3 hours for ~4,100 films. It is resumable
  (films already saved are skipped), retries failed requests, logs bad pages
  instead of crashing, and stops itself after 25 failures in a row. Rerun the
  same command to continue or to retry failed pages.
- Test first with `python src/bom_releases.py --limit 20`.
- After changing the parser, `python src/bom_releases.py --reset` drops the
  detail tables and reparses from the cached HTML (no new requests). Do not use
  `--reset` to resume a run; it deletes saved progress.
- Do not run `bom_weekends.py` with a single year after a full run: it rebuilds
  `bom_wide` from only the years given.
- `tmdb_import.py` takes roughly 15-40 minutes. It is resumable and caches raw
  JSON; test first with `--limit 20`. Each IMDb ID is fetched once, and
  `bom_tmdb_match` compares TMDB's title and year against Box Office Mojo's to
  catch wrong matches and re-releases.
- `tmdb_collections.py` reads `movies_clean.csv` and makes about 590 requests
  (one per franchise), cached under `data/raw/tmdb_collection/`.
- `adjust_cpi.py` needs `data/external/CPIAUCNS.csv` (see Data sources).
- `src/check_bom_years.py` is a small diagnostic that counts wide releases near the
  bottom of the yearly lists; it is not part of the pipeline.

All parsed tables are stored in `data/processed/movies.db` (SQLite):

| Table | Contents |
|-------|----------|
| `bom_years` | Yearly top-200 lists (Box Office Mojo) |
| `bom_weekends` | One row per (weekend, release) |
| `bom_wide` | One row per wide release; input to the release-page step |
| `bom_release_details` | Per-film details from release pages (gross, budget, MPAA, runtime, dates, IMDb ID, plus `summary_json` with every label found on the page) |
| `bom_release_failures` | Pages that failed to fetch or parse, for retrying |
| `tmdb_movies` | One row per IMDb ID: budget, collection (franchise), studios, directors, lead actor |
| `tmdb_people` | Directors and the top 10 billed cast per film |
| `tmdb_failures` | IMDb IDs TMDB could not match |
| `bom_tmdb_match` | Title and year checks between each Box Office Mojo film and its TMDB match |

## Data decisions

- **Wide release** = played in 600 or more theaters on a weekend chart.
- **Why weekend charts:** yearly lists stop at rank 200 by gross, which drops
  low-grossing wide releases (flops) and biases the dataset toward hits. The
  weekend data found 314 wide releases (of 4,141 total) that the yearly lists
  missed. Weekend pages list 100+ releases each and are not truncated.
- **Yearly vs. weekend theater counts:** the yearly lists report peak theaters
  on any day, so one-night events and special screenings can look "wide" there
  but never reach 600 theaters on a weekend. The weekend definition excludes
  them.
- **Long holiday weekends** (3-, 4-, and 5-day versions share a week number):
  we keep the page with the most releases for each week.
- **Target:** final domestic gross (`domestic_gross`) from each release page,
  converted to constant 2025 dollars and modeled on the log scale.
  `total_gross_seen` in `bom_wide` is only a lower bound taken from weekend
  charts and is used as a sanity check.
- **Budget** is missing on Box Office Mojo for 41% of films. TMDB fills most of
  the gaps, and 92% of the cleaned films (3,600 of 3,911) have a budget from one
  source or the other.
- **Films without a budget are left out of the models, and they are not a random
  subset** (`src/followup_analysis.py`). The 311 films without a budget are about
  3% of releases before 2018, 8-11% in 2018-2019 and 22-23% from 2020 on, so 151 of
  the 656 wide releases in the 2022-2025 test period are excluded. They are much
  smaller films: median inflation-adjusted gross $2.8M against $52.7M for films
  with a budget, 26% from big-six studios against 67%, and 8% sequels against 16%.
  Weighting the test films by their estimated chance of having a budget lowers test
  R2 by about 0.06 (for example 0.34 to 0.28 for the random forest), and a
  budget-free model misses the unbudgeted test films by a typical factor of 11-13.
  The reported scores therefore describe films with a reported budget and probably
  overstate accuracy across all wide releases. A budget-based forecast should not be
  applied to a film whose budget is unknown.

## Data cleaning

`src/build_dataset.py` turns the exported CSVs into `data/processed/movies_clean.csv`
(3,911 of 4,141 films). Each removed film is logged with its reason in
`removed_rows.csv`.

**Removed (first matching reason, in this order):**

- **No TMDB record (19):** opera broadcasts, TV episodes and live events that
  TMDB does not list as movies.
- **Before 2000 (24):** late-1999 films still in theaters in January 2000.
- **Live events (17):** unambiguous cases such as Met Opera, concert broadcasts,
  stage recordings and TV episode screenings.
- **Re-releases (154):** a film is dropped if it is (1) a later run of an IMDb ID
  already in the data (only the earliest run is kept), (2) labeled as a
  re-release and 2+ years after TMDB's original release year, or (3) 10+ years
  after TMDB's original release year with no label. The label alone is not
  enough: some films labeled "Re-release" are the only wide run of that film
  (e.g., *Splice*, *Conviction*), so they are kept and flagged (`label_release`).
- **Manual exclusions (16):** films whose theatrical run was not their primary
  release (e.g., Disney+-first Pixar films with a small 2024 theatrical run),
  plus concert films, filmed stage shows and TV specials. They are listed in
  `manual_exclude.csv` (a column of `release_path`); `manual_exclude_suggested.csv`
  is the candidate list it was built from.

**Kept but flagged for review:** `delayed_release` (foreign or festival films
with a 2-9 year gap to TMDB's date), `event_review` (possible event cinema, such
as major-studio concert films), and `budget_disagree` (TMDB and Box Office Mojo
budgets differ by more than 2x). The `review_*.csv` files list them.

**Fields:**

- **Release date:** the page's release date is missing for about 10% of films
  and can be a limited-release date (e.g., *Defiance* opened in 2 theaters). The
  wide-release date is instead the first weekend with 600+ theaters. Week N is
  the Nth Friday of the year, and the result is within 3 days of the page date
  for 99.7% of films that opened wide.
- **Budget:** TMDB first, Box Office Mojo as a fallback; 92% of films have one.
  TMDB values under $1,000 are treated as missing.
- **Genres** are stored pipe-separated (`Action|Drama`).
- **Inflation:** `adjust_cpi.py` converts gross and budget to constant 2025
  dollars using the CPI of the wide-release month. The 2025 level is the average
  of its twelve months; October 2025 (not collected by BLS) is interpolated.
- **No leakage:** columns starting with `post_` (opening gross, opening
  theaters, widest-release theaters) are only known after release and are never
  used as features.

## Features

`src/build_features.py` builds 56 numeric features in seven groups. The model
scripts read the feature list from `feature_groups.csv`.

| Group | Features |
|-------|----------|
| budget (2) | log inflation-adjusted budget, has-budget flag |
| content (26) | runtime, MPAA rating, genre indicators, genre count |
| timing (7) | release month (plus sine/cosine), holiday-weekend flags |
| studio (10) | distributor group (Disney, Warner, Universal, Sony, Paramount, Fox, Lionsgate, MGM, Other), big-six flag |
| franchise (5) | is a sequel, number of earlier films in the series, log gross of the previous film and of earlier films in the data |
| director (3) | number of earlier films, mean and max log gross of earlier films |
| actor (3) | the same, for the lead actor (billed in the top 3) |

Rules that keep the features honest:

- Track-record and franchise features only use films that opened **at least 8
  weeks before** the film being predicted, so their gross is essentially known.
  The script asserts this on every row.
- **"Belongs to a collection" is deliberately not a feature.** A series' first
  film only joins a collection if sequels were made later, so for first films it
  leaks hindsight about success (44% of collection films are first films). The
  sequel flag (an *earlier* film exists) carries the legitimate franchise signal.
  Removing the collection flag lowered test R² by 0.03-0.07, which shows how much
  of the apparent franchise effect it was.
- Histories only count wide releases from 2000 onward, so early films and
  newcomers have thin or empty histories. Missing values stay missing; the
  count features say how thin a history is.

## Modeling approach

The four model scripts share one simple recipe, so they can be compared fairly:

1. **Data:** films with a recorded budget (3,600 films), all 56 features.
2. **Target:** ln(domestic gross in 2025 dollars). In logs, an error is a
   percentage miss, which suits grosses from $0.1M to $1B.
3. **Split by time**, so nothing from the future predicts the past: learn from
   the 2,965 films released 2000-2019, test on the 505 films from 2022-2025.
   (2020-2021, the pandemic years, are left out of both.)
4. **Choosing settings:** a model's one or two settings (Ridge's penalty, the
   forest's tree depth, XGBoost's depth and number of rounds) are chosen by
   learning from the 2,360 films of 2000-2015 and checking on the 605 films of
   2016-2019, then the model is refit on all of 2000-2019. The chosen settings
   are ridge alpha 10, a random forest of 300 trees with depth 12, and XGBoost
   with depth 6 and 167 rounds (learning rate 0.05).
5. **Score on the test films** with three easy numbers: R2 (1 = perfect, 0 = no
   better than guessing the average), the typical miss as a multiple (2.0 = off by
   a factor of 2), and the share of films predicted within a factor of 2. An
   "always guess the average" baseline is shown for comparison.
6. **Look inside:** coefficients for the linear models; for the tree models, how
   much the score drops when one feature is shuffled.
7. **Pictures** are saved to `reports/figures/basic/`: predicted vs actual
   gross for every model, plus a tuning or loss curve (ridge's penalty curve, the
   forest's depth and tree-count curves, XGBoost's training-vs-validation loss).

Missing values are filled with the training median for linear, Ridge and the
forest; XGBoost handles them natively.

## Results

Films with a recorded budget, scored on the 2022-2025 films (n = 505):

| Model | R2 | Typical miss | Within 2x |
|-------|----|--------------|-----------|
| Always guess the average | -0.32 | 3.41x | 27.1% |
| Linear regression, budget only | 0.21 | 2.33x | 41.8% |
| Linear regression, all 56 features | 0.28 | 2.15x | 45.9% |
| Ridge regression (alpha = 10) | 0.28 | 2.15x | 45.9% |
| Random forest (depth 12) | 0.34 | 2.17x | 45.1% |
| XGBoost (depth 6, 167 rounds) | 0.34 | 2.09x | 47.1% |

- All four models beat the baseline by a wide margin. The random forest and
  XGBoost add about 0.06 of R2 over the linear models. XGBoost has the smallest
  typical miss and the random forest the highest R2; the difference between the two
  is within the noise of a 505-film test set.
- Budget alone carries most of the signal: a 10% bigger budget goes with about a
  6% bigger gross, and it is by far the most important feature in the tree models
  as well. The other 55 features add about 0.07 of R2 to the linear model.
- Ridge scores the same as plain linear regression. With ~3,000 films and 56
  features there is little to shrink; its error is flat across small penalties
  (about 0.83 on 2000-2015 films and 0.93 on the unseen 2016-2019 films).
- The "always guess the average" baseline scores below zero because recent films
  earn less than the 2000-2019 average: the market changed between the training
  and test years.

**Cost of the market shift** (`model_random_split.py`): the same models and
settings on a random split with the same sizes (average of 5 draws).

| Model | R2 time split | R2 random split | Within 2x time | Within 2x random |
|-------|---------------|-----------------|----------------|------------------|
| Always guess the average | -0.32 | 0.00 | 27.1% | 43.1% |
| Linear regression | 0.28 | 0.45 | 45.9% | 57.6% |
| Ridge regression | 0.28 | 0.45 | 45.9% | 57.5% |
| Random forest | 0.34 | 0.46 | 45.1% | 58.6% |
| XGBoost | 0.34 | 0.48 | 47.1% | 60.1% |

The random split is optimistic because it lets the models see the market they are
tested on; the time split is the honest estimate for forecasting new films.

**Error analysis** (`model_error_analysis.py`, XGBoost on the 2022-2025 films):

- The models over-predict by about 1.9x on average, and the bias is similar in every
  test year (about 1.6x to 2.0x).
- The error is concentrated in films with budgets under $60M (typical miss about
  2.4-2.6x, predicted about twice actual). Films over $60M are predicted better
  (typical miss 1.6-1.8x).
- The biggest under-predictions are breakout hits (e.g., *Top Gun: Maverick*,
  *Barbie*, *Sound of Freedom*); the biggest over-predictions are mostly niche,
  streaming-first or event releases (e.g., *Wake Up Dead Man*, a Netflix film with a
  short theatrical run in about 600 theaters).

**Uncertainty and feature importance** (`followup_analysis.py`, `model_lasso.py`):

- Resampling the 505 test films 5,000 times, the tree models beat linear regression
  on R2 by about 0.06 (95% interval roughly 0.02 to 0.10), the only clearly separated
  difference. Differences in typical miss and in the share within 2x are not
  distinguishable from zero, and the random forest and XGBoost are tied. Across ten
  random seeds, XGBoost's within-2x share moves between about 45% and 47%.
- Studio is the clear second factor after budget: adding it to budget alone raises
  test R2 by about 0.10 in both tree models, then franchise history (about +0.02 to
  +0.04). Timing, director and lead-actor groups add little. Models without budget
  reach only R2 0.09-0.18. These ablations score the test films, so they are
  descriptive and should not be used to choose settings.
- Lasso keeps 46 of 56 features at its chosen penalty (test R2 0.27, about the same as
  ridge). The features that survive its strongest penalties are budget, sequel,
  big-six studio, non-major studio, director track record and the previous film's
  gross.

## Data sources

- Box Office Mojo (boxofficemojo.com) — domestic gross, theaters, MPAA rating
- TMDB (themoviedb.org) — metadata, cast, crew, franchise collections. 
- FRED CPIAUCNS (fred.stlouisfed.org/series/cpiaucns) — Consumer Price Index for
  All Urban Consumers, all items, not seasonally adjusted. Download the CSV and
  save it as `data/external/CPIAUCNS.csv`.

## Known limitations

- One test window (2022-2025); results may differ for other periods.
- A clear era shift: models trained on 2000-2019 over-predict recent films, and
  the random-split comparison above shows what it costs.
- The test set is modest (505 films). The model scripts print single scores;
  `followup_analysis.py` adds bootstrap intervals, which show that most differences
  between models are not distinguishable, so small differences should not be
  over-interpreted. The bootstrap covers only the sampling of test films, not
  year-to-year market shifts.
- Films with no recorded budget (about 23% of 2020s films) are left out of the
  modeling, and they are much smaller films than the ones kept (see Data decisions),
  so the scores describe films with a reported budget.
- Feature importance is descriptive: studio features partly stand in for budget and
  marketing, and correlated features share credit.
- A few streaming-first or event releases (e.g., *Wake Up Dead Man*, the *Eras Tour*
  concert film) reach the 600-theater cutoff without a normal theatrical run, and
  the cleaning rules do not catch all of them.
- No audience signals (marketing spend, trailer views, search interest) are in the
  features, so breakout hits are not predictable.
- Director and actor histories are thin early in the data (the data starts in
  2000) and for newcomers.
- A day-and-date-streaming flag for 2020-2021 Warner Bros. and Disney releases
  is not included.

## Data not included in the repo

`data/raw/` (cached HTML and JSON), the SQLite database and `reports/` (figures and
summary text files, regenerated by `eda.py` and the model scripts) are excluded via
`.gitignore`. To rebuild from scratch, run the pipeline above (several hours of
requests). The small CSV exports in `data/processed/` are committed
(`bom_movies.csv`, `tmdb_movies.csv`, `tmdb_people.csv`, `bom_tmdb_match.csv`,
`bom_wide_weekend.csv`, `movies_clean.csv`, `movies_adjusted.csv`,
`tmdb_collections.csv`, `features.csv`, `feature_groups.csv`, `removed_rows.csv`,
the `review_*.csv` files and the `manual_exclude*.csv` files), so cleaning, feature
engineering and modeling can be done without the raw cache or the database.

## Repository layout

```
src/              data pipeline, features, EDA, the four model scripts, lasso,
                  and the analysis scripts (random split, error analysis, follow-up analysis)
data/external/    CPIAUCNS.csv (inflation index from FRED)
data/processed/   small CSV exports
reports/tables/   CSV outputs of followup_analysis.py: missing-budget comparison,
                  bootstrap intervals and model differences, feature-group importance
```
Figures are written to reports/figures/ when the scripts run and are not committed.

## Credits

<a href="https://www.themoviedb.org/">
  <img src="docs/images/tmdb-logo.svg" alt="TMDB logo" height="20">
</a>

This product uses the TMDB API but is not endorsed or certified by TMDB.