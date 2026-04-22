# Tableau integration

This project ships three different ways to drive a Tableau dashboard from
the model:

| Path                  | Best for                         | What you get                               |
|-----------------------|----------------------------------|--------------------------------------------|
| **CSV drag-and-drop** | Tableau Public (free), one-shot  | Static snapshot, refresh by re-running export |
| **Web Data Connector**| Tableau Desktop / Public, live   | Pull from `/api/tableau/data` on demand    |
| **.hyper extract**    | Tableau Desktop, large datasets  | Native, fast Tableau extract               |

All three route to the same table: cleaned features + `shares` (target),
`predicted_shares`, `popular`, and **`pca_x` / `pca_y` / `pca_z`**. The 3D
PCA projection that makes a knockout scatter.

---

## 1. CSV drag-and-drop (fastest path to Tableau Public)

Start the API, then visit:

```
http://localhost:8000/api/tableau/data.csv
```

Save the CSV, drop it onto Tableau Public. Suggested sheets for a great
dashboard:

1. **3D-style scatter**: `pca_x`, `pca_y` on Columns/Rows, `pca_z` sizes or
   colours the marks, `predicted_shares` on colour with a sequential palette.
2. **Channel performance**: `channel` on Rows, `AVG(predicted_shares)` and
   `AVG(shares)` as bars.
3. **Weekend effect**: `day_of_week` on Columns, `AVG(popular)` as bar.
4. **Top content drivers**: a packed-bubble worksheet using `num_imgs`,
   `num_videos`, `num_hrefs` sized by `AVG(predicted_shares)`.
5. **Predicted vs actual**: scatter of `shares` vs `predicted_shares` with
   a 45° reference line.

When you publish the workbook to Tableau Public, copy the embed URL
(ends with `?:embed=y`) and either:

- Pass it as a query param: `http://localhost:8000/dashboard?tableau=<url>`
- Or hard-code it in `app/static/dashboard.html` (look for `tableau-container`).

## 2. Web Data Connector (live pull)

In **Tableau Desktop** (or Tableau Public Desktop):

1. **Connect → To a Server → Web Data Connector**
2. Paste `http://localhost:8000/tableau`
3. Click *Get the data*. Tableau pulls from `/api/tableau/data`

The connector serves the same enriched table (predictions + PCA). Refresh
it at any time to pick up newly-trained models.

## 3. Hyper extract

On a machine where you can install `tableauhyperapi`:

```bash
pip install tableauhyperapi
python -m ripplpredict.export
```

This writes `data/tableau_dataset.hyper` which you can open directly in
Tableau. The same command always also writes
`data/tableau_dataset.csv` as a fallback.

## Refreshing after retrain

After every `python -m ripplpredict.train`:

- **CSV / Hyper**: re-run `python -m ripplpredict.export`
- **WDC**: hit `POST /dashboard/refresh` then re-fetch in Tableau. The API
  rebuilds its in-memory Tableau rows lazily on the next `/api/tableau/*`
  call.

## Why not ship a pre-built .twbx?

A workbook is tied to a specific data-source path on your machine. Pointing
it at `data/tableau_dataset.csv` would work locally but break the moment you
publish or move the file. The three paths above give you freedom to build
the dashboard the way *you* want. The CSV + PCA columns take most of
the work out of it.
