# PFF FC World Cup 2022: manual access

Status: `manual_access_required`. The [official announcement](https://www.blog.fc.pff.com/blog/pff-fc-release-2022-world-cup-data) directs visitors to fill out its form. It lists tracking as `{game_id}.jsonl.bz2`, events as `events.json`, metadata as `metadata.csv`, `players.csv`, `rosters.csv`, `competitions.csv`, and PDF specifications. No public automated download endpoint was established from that announcement.

1. Open the official announcement and complete the provider's request form yourself. If the form does not render or access instructions are missing, contact the listed provider support address through your own email client.
2. Read the supplied access/licence terms and retain their text with your project records. Public availability of the announcement does not establish unrestricted redistribution rights.
3. Follow the provider's download instructions. Extract any container archive yourself while retaining the original archive outside the ingestion directory if it duplicates extracted files.
4. Place supplied files under `data/raw/pff/`. Subdirectories per match are supported. Preserve the original filenames and contents. Do not rename guessed field mappings or synthesize missing files.
5. Run `python scripts/build_interim.py --source pff --force`, then the main pipeline.

The adapter detects CSV, JSON arrays/objects, JSONL and bz2-compressed JSONL, writes native record payloads to `data/processed/tracking/pff/`, and records `outputs/reports/pff_schema_inventory.json`. CSV empty strings remain exactly represented in the native payload; semantic missing-value decisions await schema review. A nested unknown JSON object is preserved as one original document rather than guessed event rows. The provenance timestamp for a manually supplied file is its local registration time, not a claim about the original download time.

**Native ingestion is not validated semantic integration.** Inspect supplied specifications and actual field names before adding typed PFF event/roster/tracking mappings. This first version makes no claim to have inspected unavailable PFF football records. It never mixes PFF rows into the primary event or modelling tables, and the full pipeline works without any PFF files.
