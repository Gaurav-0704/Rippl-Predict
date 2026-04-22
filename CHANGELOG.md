# Changelog

All notable changes to RipplPredict.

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
  manifest, proprietary LICENSE.
- 21-test pytest suite covering preprocessing, the API, the dashboard
  payload, and every Tableau endpoint.
