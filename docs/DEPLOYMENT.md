# Deployment guide (GitHub → Vercel)

The web app lives in `web/` and needs no environment variables, database or Python at runtime: the model is
already exported to `web/src/data/`. Deploying takes about 5 minutes.

## 1. Push the project to GitHub

```bash
cd customer-churn-prediction
git init
git add .
git commit -m "Customer churn prediction: ML pipeline + Next.js app"
git branch -M main
# create an empty repository on github.com first (no README), e.g. customer-churn-prediction
git remote add origin https://github.com/<your-username>/customer-churn-prediction.git
git push -u origin main
```

## 2. Import it into Vercel

1. Sign in at <https://vercel.com> with your GitHub account.
2. **Add New… → Project** → pick the `customer-churn-prediction` repository → **Import**.
3. In *Configure Project* set **Root Directory → `web`** (click *Edit*). This is the only setting that matters.
4. Framework preset is detected as **Next.js**; leave build command (`next build`) and output as default.
5. Click **Deploy**. After ~1 minute you get a URL such as `https://customer-churn-prediction.vercel.app`.
6. Optional: *Settings → Domains* to rename the subdomain (e.g. `churnscope.vercel.app`).

Every `git push` to `main` now redeploys automatically; pull requests get preview URLs.

## Alternative: Vercel CLI

```bash
npm i -g vercel
cd web
vercel          # first time: log in, accept defaults → preview URL
vercel --prod   # production URL
```

## 3. After deploying

- Put the live URL in `README.md` (the "Live demo" line) and in your CV / LinkedIn.
- Test: open `/predict`, change the contract; open `/batch` and click *Try the 60-customer sample*;
  run `curl https://<your-url>/api/predict` to see the API example.

## Updating the model

```bash
python ml/run_pipeline.py        # retrains and rewrites web/src/data/*.json
cd web && npm run verify-model   # must print OK
git commit -am "Retrain model" && git push   # Vercel redeploys
```

## Troubleshooting

| Problem | Fix |
|---|---|
| Vercel says "No Next.js version detected" | Root Directory is not set to `web` |
| Build fails on Node version | *Settings → General → Node.js Version* → 20.x or 22.x |
| Charts empty locally | Run `python ml/run_pipeline.py` once so `web/src/data/*.json` exist (they are committed by default) |
