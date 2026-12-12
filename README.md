# Predicting Netflix Top 10s Across Countries

**How predictable is a title's success in one country, given how it's doing everywhere else?**

Netflix publishes its weekly Top 10 movies and TV shows for every country it operates in. We train ML models to predict whether a title charts in a target country in a given week, using its rankings in other countries that week, its rankings over the previous two weeks, and IMDb metadata.

**Short answer: very predictable, and almost entirely from one or two neighboring markets.** For Germany as an example country, a pruned decision tree that only looks at Austria's chart reaches a test F1 of 0.884, while a tree trained on IMDb metadata alone reaches just 0.245. A similar pattern holds across 26 target countries.

![Test F1 by target country](figures/f1_by_country.png)

## Results (target country: Germany)

| Model | Test F1 | Notes |
|---|---|---|
| Predict "not charting" for everything | 0.000 | RMSE 1.816 on rank; ~92% of rows don't chart |
| Charts if it charts in Austria or Switzerland | 0.867 | Hard-coded baseline |
| Unrestricted decision tree | 0.851 | Train F1 1.000 (overfit) |
| Depth-1 tree (splits only on Austria) | 0.912 | |
| Pruned decision tree (CCP, α = 0.0004) | 0.884 | Selected by CV; depth 3, 4 leaves, AUC 0.962; top-10 precision 0.815 |
| Pruned tree, IMDb features only | 0.251 | Top feature: number of IMDb votes |
| MLP (1 hidden layer, 64 units) | 0.893 | AUC 0.99; top-10 precision 0.820 |

Top-10 precision is the share of the 10 highest-scored titles that actually charted, computed separately for films and TV in each test week and then averaged. Numbers may differ slightly from the course report due to library and data versions.

The final tree was chosen by cross-validation rather than test score, which is why the depth-1 tree's slightly higher test F1 doesn't make it the selected model. With only 20 test weeks, a gap of this size is likely within noise.

Across 26 countries, the pruned tree beats the best single-country rule in 22 of 26 cases, but only by a small margin. The single most similar country does most of the work everywhere.

## Avoiding data leakage

Most of the care in this project went into making sure the models couldn't cheat:

- **Test weeks are buffered.** We hold out 20 random weeks and drop all rows within two weeks of a test week, since the lag features would otherwise expose test-week information.
- **Test titles are held out of training.** This keeps the model from simply memorizing which titles are popular in the target country.
- **Cross-validation is grouped by title.** We use `GroupKFold` (k = 5) for all hyperparameter selection.
- **Leaky columns are removed.** `cumulative_weeks_in_top_ten` reveals chart status directly.
- **Rows charting only in the target country are dropped.** The dataset only contains titles that charted somewhere, so these rows would give away the answer.

## Data

The data files are not included in this repo. Please download them from the original sources, subject to their terms of use.

- **Netflix Top 10, country-by-country weekly data** (July 2021 – October 2026), from [Kaggle](https://www.kaggle.com/datasets/vidhyaw/netflix-top-10-country-by-country-weekly-data), originally sourced from [Netflix Tudum](https://www.netflix.com/tudum/top10). Download `most-popular_country_weekly.tsv` into `data/`.
- **IMDb non-commercial datasets** (`title.basics.tsv.gz` and `title.ratings.tsv.gz`), from [datasets.imdbws.com](https://datasets.imdbws.com/). The notebook reads these directly from the web, so no download is needed.

Netflix titles are matched to IMDb by normalized title, category (film/TV), and release year no later than the charting year, taking the most-voted match. This matches 10,770 of 12,286 titles and retains about 95% of chart rows.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook netflix_top10.ipynb
```

Random seeds are fixed (`split_data(seed=0)`, `random_state=42`, `torch.manual_seed(42)`), so results should reproduce.

## Repository structure

```
├── README.md
├── report.pdf                 # Full write-up
├── requirements.txt
├── netflix_top10.ipynb        # Data cleaning, matching, modeling
├── figures/                   # Key plots
└── data/                      # (not tracked) place Kaggle TSV here
```

## Limitations

- **This is a nowcast, not a forecast.** The models use the same week's rankings in other countries, and removing current-week data increases error dramatically.
- **The "not charted" encoding is fixed at 11.** We didn't test other values.
- **Results come from a single train/test split.** Repeating across random seeds would give more reliable estimates.

## Authors

- **William Opich**: data cleaning and joining, report write-up, presentation
- **John Zhao**: data analysis, modeling and visualizations, results and interpretation

Final project for *Machine Learning Fundementals: Theory and Practice*,  at the University of Chicago, Autumn 2026. The full report is in [`report.pdf`](report.pdf).

## Related work

- Kwak, H. (2026). *What crosses borders on Netflix? Origins, markets, and genre signatures.* [arXiv:2612.04986](https://arxiv.org/abs/2612.04986v1)
- Lee, N., Lim, J., Choi, M., & Jeong, H.-C. (2025). *Global streams, local currents: A data analysis on global VOD content consumption.* [arXiv:2502.19043](https://arxiv.org/abs/2502.19043)
- Wayne, M. L., & Ribke, N. (2024). *Loved everywhere?: Netflix's top 10 and the popularity of geographically diverse content.* Convergence, 30(4). [doi:10.1177/13548565241265504](https://doi.org/10.1177/13548565241265504)
