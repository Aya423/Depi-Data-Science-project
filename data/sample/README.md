# Sample dataset (synthetic)

These files are a small **synthetic** dataset shaped exactly like the Kaggle Rossmann
files: same column names, same dtypes, closed store-days, missing `Open` values and
missing competition fields. They exist so a reviewer can run the whole pipeline in
seconds without the 119 MB competition download.

They are not real retail data. Any report or submission generated from them is a demo,
not a result.

Regenerate with:

```bash
python scripts/make_sample.py
```

Run the pipeline on the sample:

```bash
python sql/02_ingest_data.py --raw-dir data/sample --db data/processed/retail_sales.db
python -m src.train_model --trials 4
python dashboard/build_cache.py
python -m src.predict
```
