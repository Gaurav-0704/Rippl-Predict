---
title: RipplPredict
emoji: 🌊
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: other
short_description: Article popularity prediction with 3D PCA, SHAP and Tableau.
---

# RipplPredict on HuggingFace Spaces

This file is the Spaces manifest. Spaces reads the frontmatter, builds
the Docker image from the repo's Dockerfile, and runs it on port 7860.

> **License note.** RipplPredict is *not* open source. The license field
> above is set to `other` so Spaces shows a custom-license notice instead
> of claiming MIT. See the LICENSE file at the repo root for the actual
> terms.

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
every rebuild re-trains.

## Environment variables

| Var                  | What it does                             | Default |
|----------------------|------------------------------------------|---------|
| `PORT`               | Port uvicorn binds to                    | 7860    |
| `TABLEAU_PUBLIC_URL` | Pre-fill `/dashboard?tableau=` embed     | unset   |
