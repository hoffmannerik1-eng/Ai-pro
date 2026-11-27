# AI PRO — GitHub-only neural learning project

AI PRO is an experimental learning prototype. It uses **GitHub only**: no Cloudflare, no hosted LLM, and no external AI API.

## Architecture
- **GitHub Pages** hosts the chat interface.
- **Browser neural core** loads the small trained model from `model.json`.
- **Local memory** stores facts and personal notes in the browser's localStorage. Use the export button to back it up.
- **GitHub Actions** runs `train.mjs` every six hours and commits the updated model and training report.

## Enable GitHub Pages
Open repository **Settings → Pages** and choose **GitHub Actions** under Build and deployment. The `Publish AI PRO dashboard` workflow publishes `index.html`.

## Automatic training
The `AI PRO automatic neural training` workflow runs every six hours (UTC), when training data changes, or manually from **Actions → AI PRO automatic neural training → Run workflow**. GitHub scheduled workflows are best-effort and can be delayed; they are not a guaranteed clock.

## What this AI can and cannot do
The model is a small neural intent classifier (256 hashed input features, 32 hidden units). It can classify short messages into a limited set of intents. The interface can retrieve locally taught question/answer pairs. It is **not** a general-purpose language model and cannot independently reason or generate broad factual answers like ChatGPT. Training accuracy is measured on the same small training set, so it is not an independent benchmark.

Personal browser memory is not automatically uploaded to GitHub or shared between devices. The scheduled GitHub runner cannot read local browser storage. To add shared training examples, edit `training-data.json` in the repository.

## Files
- `index.html`: dashboard and browser runtime.
- `training-data.json`: curated examples for the shared model.
- `train.mjs`: pure JavaScript training script using Node built-ins.
- `model.json`: trained model loaded by the dashboard.
- `training-report.json`: latest training run report.
