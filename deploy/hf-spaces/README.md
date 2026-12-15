---
title: RipplPredict
emoji: 🌊
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Article popularity prediction with 3D PCA, SHAP and Tableau.
---

# RipplPredict on HuggingFace Spaces

This file is the Spaces manifest. Spaces reads the frontmatter, builds
the Docker image from the repo's Dockerfile, and runs it on port 7860.

> **License.** RipplPredict is open source under the MIT License. See the
> LICENSE file at the repo root.

## Deploy

1. Create a Space: https://huggingface.co/new-space, SDK = Docker.
2. Add Spaces as a remote and push:

```bash
git remote add space https://huggingface.co/spaces/<your-username>/ripplpredict
git push space main
```

3. Spaces builds the image and starts uvicorn. The /, /dashboard,
   /predict, and /tableau routes come online at the Space URL.

## Shipping the model files

`models/regressor.joblib` is ~40 MB, which is above GitHub's 25 MB
soft limit but well under 100 MB. Two options:

Option A - Git LFS (recommended):

```bash
git lfs install
git lfs track "models/*.joblib"
git add .gitattributes models/
git commit -m "Track model artefacts with LFS"
git push space main
```

Option B - train at image-build time. In the Dockerfile, uncomment the
line `RUN python -m ripplpredict.train --synthetic`. No LFS needed, but
every rebuild re-trains. **Note:** `--synthetic` trains on toy data, so
the deployed predictions are meaningless. Use it only to smoke-test the
Space, and say so on the Space page if you leave it that way.

## Environment variables

| Var                  | What it does                             | Default |
|----------------------|------------------------------------------|---------|
| `PORT`               | Port uvicorn binds to                    | 7860    |
| `TABLEAU_PUBLIC_URL` | Pre-fill `/dashboard?tableau=` embed     | unset   |
