# GameKee Dataset Pipeline

## Schema

SQLite schema is defined in [gamekee_dataset.sql](/home/void0312/AIGC/VMaker/configs/schema/gamekee_dataset.sql).

Core tables:

- `character_pages`: one row per crawled GameKee page sample
- `profile_fields`: normalized `student_profile.detail_fields` and `description_fields`
- `weapons`: first-class weapon payload for `tj_character`
- `love_items`: first-class love item payload for `tj_character`
- `voice_metadata`: voice actors, alignment note, warnings
- `voice_categories`: voice category headers such as `通常` or `大厅及咖啡馆`
- `voice_lines`: normalized JP/CN voice text and local audio paths
- `gallery_groups`: logical gallery sections such as `回忆大厅` or `立绘(冬装)`
- `media_assets`: all downloaded image/audio/video assets with local paths

## Scripts

Database import module:

- [gamekee_db.py](/home/void0312/AIGC/VMaker/keyframe_studio/gamekee_db.py)

Unified pipeline script:

- [gamekee_dataset_pipeline.py](/home/void0312/AIGC/VMaker/scripts/gamekee/gamekee_dataset_pipeline.py)

## Usage

Initialize database:

```bash
python scripts/gamekee/gamekee_dataset_pipeline.py init-db
```

Import existing sample files:

```bash
python scripts/gamekee/gamekee_dataset_pipeline.py import-sample \
  --db outputs/gamekee_dataset/gamekee.sqlite3 \
  --sample data/gamekee_samples/gamekee_sample_hoshino_46680/sample.json \
  --sample data/gamekee_samples/gamekee_sample_hoshino_2nd_year_619744/sample.json
```

Discover URLs from the default index:

```bash
python scripts/gamekee/gamekee_dataset_pipeline.py discover-index --limit 20
```

Crawl, download assets, and import:

```bash
python scripts/gamekee/gamekee_dataset_pipeline.py run \
  --db outputs/gamekee_dataset/gamekee.sqlite3 \
  --output-root outputs/gamekee_dataset_samples \
  --index-url https://www.gamekee.com/ba/second/23941
```

Single URL smoke run without asset download:

```bash
python scripts/gamekee/gamekee_dataset_pipeline.py run \
  --db outputs/gamekee_dataset/e2e_gamekee.sqlite3 \
  --output-root outputs/gamekee_dataset_e2e \
  --url https://www.gamekee.com/ba/619744.html \
  --skip-assets
```
