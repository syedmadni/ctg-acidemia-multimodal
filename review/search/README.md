# Review search code

Protocol: `review/PROTOCOL_REVIEW.md` (section 3). Queries, verbatim: `review/search/queries.json`.

## Automated sources (run once, after the public time stamp)

```bash
python -m review.search.run_search     # PubMed, Europe PMC, arXiv, OpenAlex (citing + title/abstract)
python -m review.search.dedup          # deduplication; merges the Scopus and IEEE exports when present
```

`run_search.py` refuses to run until `review/REGISTRATION_REVIEW.md` exists. It saves every raw response to
`review/raw/<source>_<UTC timestamp>.json`, writes `review/records_all.csv` and appends the run time and hit counts
to `review/search_log.md`. `dedup.py` writes `review/records_dedup.csv` and `review/dedup_log.csv`.

## Scopus and IEEE Xplore (run by the authors through university access)

Run each string exactly as written below (copied verbatim from the protocol, section 3), on the same day as the
automated search if possible, and record the date and the number of hits in `review/search_log.md`.

### Scopus

Advanced search (Documents), string:

```
TITLE-ABS-KEY("CTU-UHB" OR "CTU UHB" OR ("intrapartum" AND "cardiotocograph*" AND ("database" OR "dataset")))
```

Export: select all results, then Export, CSV. Include at least: citation information (authors, title, year, source
title, DOI, link, EID) and abstract & keywords (abstract). Save the file as **`review/raw/scopus.csv`**
(UTF-8, header row as exported; do not edit it). If the export uses RIS instead, also export CSV.

### IEEE Xplore

Advanced search, command search, string:

```
("All Metadata":"CTU-UHB") OR ("All Metadata":"CTU UHB") OR (("All Metadata":cardiotocography) AND ("All Metadata":intrapartum))
```

Export: select all results (Export, Search Results, CSV). Save the file as **`review/raw/ieee.csv`**
(UTF-8, header row as exported; do not edit it). If there are more results than one export allows, export in parts
and concatenate the rows under one header.

`dedup.py` reads these columns when present. Scopus: Title, Abstract, Year, Source title, Authors, DOI, PubMed ID,
Link, EID. IEEE: Document Title, Abstract, Publication Year, Publication Title, Authors, DOI, PDF Link.
