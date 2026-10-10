# Kaggle auxiliary sources

The initial environment had neither Kaggle credentials nor token files. Both requested datasets are marked `manual_access_required`. Use the official Kaggle interface/API, not an unofficial mirror or scraping.

1. Sign in to Kaggle and open your account settings. Use the API section to create/download credentials using Kaggle's currently offered token mechanism.
2. Store the credential file outside the repository, traditionally `%USERPROFILE%\.kaggle\kaggle.json`, or configure `KAGGLE_API_TOKEN` in your own environment. The adapter also detects `.kaggle/access_token` and the legacy `KAGGLE_USERNAME` plus `KAGGLE_KEY`. Do not paste secrets into this project or commit them.
3. Install the optional official client: `python -m pip install -e ".[kaggle]"`.
4. Open each dataset page and review/accept any terms required by Kaggle or the uploader.
5. Run:

```powershell
python scripts/download_data.py --source fifa21
python scripts/download_data.py --source market_values
python scripts/build_interim.py --source fifa21
python scripts/build_interim.py --source market_values
```

Alternatively download from the dataset pages and place one original ZIP (or extracted CSV/JSON files, not both representations) under `data/raw/fifa21/` and `data/raw/market_values/`. The native adapter reads ZIP members without extracting archive paths onto the filesystem.

- [FIFA 21, stefanoleone992](https://www.kaggle.com/datasets/stefanoleone992/fifa-21-complete-player-dataset): the inspected public Kaggle metadata states CC0 Public Domain. These are EA/SoFIFA game attributes; they are not observed match actions. Verify which year's file you use if the archive contains multiple editions.
- [European Football Market Values, aricht1995](https://www.kaggle.com/datasets/aricht1995/european-football-market-values): the inspected public metadata literally states **Unknown** for licence. Clarify reuse terms before redistribution. Market value does not demonstrate positional ability.

The source files are ingested losslessly as native record payloads with row lineage and schema inventories under `data/processed/auxiliary/`. This prepares inspection without inventing an unseen schema. There is no automatic identity join, performance-feature import or model-label import from either source. If credentials fail or access is denied, the error is visible and other providers continue.
