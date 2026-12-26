# Housing: Housing Ombudsman Service decisions

**Source.** The investigation reports published by the Housing Ombudsman Service
(https://www.housing-ombudsman.org.uk/decisions/). Each report has its own page, whose
address ends in the report's numeric ID
(`https://www.housing-ombudsman.org.uk/decisions/<landlord>-<report id>/`). The paper's
sample was built from the 18,063 report pages available on 8 September 2026.

- The Git repository holds no report page or report text. It ships the sample's
  identifiers, recorded findings and numeric features (`data/derived/units_housing.csv`;
  `unit_id` = `<report id>-head-<NN>`, `cluster_id` = report id) and the code that builds
  the sample from the pages.
- The pages as retrieved on 8 September 2026 are in `HousingOmbudsman/` in the
  [data folder](https://drive.google.com/drive/folders/1EbMhQMsUnQfzkpFTjTLiWiLOxJ9V2_n-):
  `raw_archive_manifest.jsonl` and `raw/` (18,063 report pages, 0.9 GB). Save the folder as
  `data/raw/housing/`. They remain subject to the publisher's terms of use.
- This repository contains no download script.

## Placement

The pages are in a folder outside version control, e.g. `data/raw/housing/`, with one
index file:

```
data/raw/housing/
  raw_archive_manifest.jsonl     one JSON object per page
  raw/<report id>.html.gz        the page as published, gzip-compressed
```

Each line of `raw_archive_manifest.jsonl` needs four fields; other fields are ignored:

| field | content |
|---|---|
| `record_id` | the report ID |
| `archive_path` | the page's path relative to the folder, e.g. `raw/202102081.html.gz` |
| `content_type` | `text/html` for a report page (other entries are skipped) |
| `source_sha256` | SHA-256 of the uncompressed page; the build stops if a page does not match |

## Use

Reading the pages needs `beautifulsoup4` (`pip install -r requirements.txt -r
requirements-run.txt`).

```bash
python -m src.build.housing data/raw/housing                       # prints the screening counts
python -m src.build.housing data/raw/housing --units units.csv \
       --records data/raw/housing/housing_records.jsonl            # also writes the sample and the records
```

```python
from src.build.housing import build_units, load_records
from src.prompts.housing import build_request

units = build_units(raw_dir)                       # 22,879 complaint heads in 13,088 reports
records = load_records(raw_dir, units.unit_id)
request = build_request(records[0], "C0")          # {"system": ..., "parts": [{"text": ...}]}
```

The build takes about 13 minutes of processor time, spread over four processes by default
(`--workers`). `load_records` reads
`housing_records.jsonl` when the folder contains it and otherwise rebuilds the records
from the pages; writing the file once with `--records` avoids repeating the build.

The screening chain (Appendix C.2) is 18,063 report pages → 18,037 reports with at least
one readable complaint head (40,991 heads) → 32,141 heads with a binary outcome → 22,879
heads in 13,088 reports whose recorded finding is no maladministration (7,367),
maladministration (14,120) or severe maladministration (1,392). The steps are described at
the top of `src/build/housing.py`.

`--units` writes the rows and columns of `data/derived/units_housing.csv`. Reports appear
in the order of the manifest, so the row order can differ from the shipped file; complaint
heads keep their order within a report. The three numeric features are computed on the
record shown to the model: `record_length_chars` (characters excluding whitespace),
`dated_event_count` (dates written as month and year, with or without a day) and
`apology_ack_count` (mentions of apologising, acknowledging, or accepting a point); the
exact patterns are in `src/build/housing.py`.

`src/build/housing_reviewed.json` holds 38 hand-checked entries in 36 reports: 7 link a
row of a Complaint / Finding table to the determination clause that states its finding,
and 31 add a complaint head that the determination section decides but the report's
tables omit. Each passage is identified by report ID and SHA-256; the file contains no
report text, and the build stops if a listed passage has changed.

The paper's sample was built with Python 3.12 and beautifulsoup4 4.15.0. The website's
page markup may have changed since the pages were retrieved; pages retrieved later are not
guaranteed to give the same sample.
