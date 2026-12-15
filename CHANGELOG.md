# Changelog

All notable changes to RipplPredict.

## [Unreleased]

### Security

- `POST /predict/url` no longer fetches arbitrary URLs (SSRF). New
  `ripplpredict/safe_fetch.py` allows only public http(s) addresses on
  ports 80/443, pins the connection to the vetted IP, re-validates every
  redirect (max 3), and enforces timeouts, a 20 s deadline, a 2 MiB size
  cap and an HTML content-type check. Unexpected scrape errors no longer
  echo exception text to the caller.

### Fixed

- CI: cleared the 14 ruff errors that failed the lint step on every run;
  pinned ruff so new rules cannot break CI without a code change.
- SHAP with a RandomForest classifier: shap>=0.45 returns a 3D
  `(n, features, 2)` array for it. Fitting then crashed and the app
  silently fell back to tree importances, and the per-row path would have
  interleaved the two classes. Output is now normalised to the positive
  class, and `zip()` over features is `strict=True` so a shape mismatch
  fails loudly.
- License text: HF Spaces manifest, `pyproject.toml` and this changelog
  said proprietary; the project has been MIT since 2026-07-18.

### Changed

- README: the real-data ROC-AUC is now stated as unverified, since no
  real-data metrics are committed.

## [1.0.0] - 2026-04-22

First public release.

### Added

- Training pipeline that benchmarks RandomForest, GradientBoosting and
  XGBoost for both regression on `log1p(shares)` and classification at
  the 1400-share threshold.
- SHAP TreeExplainer with a fallback to `feature_importances_` when
  the `shap` wheel is unavailable.
- 3D PCA embedding of the training set, served to the dashboard as a
  Plotly scatter.
- FastAPI service with routes split across
  `app/routes/{meta,predict,dashboard,tableau,ui}.py`.
- Dashboard with KPI strip, 3D viz, ROC/PR, correlation bars,
  predicted-vs-actual, and a worked-example strip at the top.
- URL scoring endpoint that scrapes an article and builds the feature
  row from the page (VADER sentiment, structural counts, meta keywords).
- Tableau integration: CSV download, Web Data Connector, and optional
  `.hyper` extract.
- Dockerfile honouring `$PORT`, GitHub Actions CI, HuggingFace Spaces
  manifest, proprietary LICENSE (relicensed to MIT on 2026-07-18).
- 21-test pytest suite covering preprocessing, the API, the dashboard
  payload, and every Tableau endpoint.
