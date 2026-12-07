"""Deduplication of the review records (review/PROTOCOL_REVIEW.md, section 4, step 1).

    python -m review.search.dedup

Reads review/records_all.csv (from run_search.py) and, when present, the exports run by the authors:
review/raw/scopus.csv (Scopus CSV export) and review/raw/ieee.csv (IEEE Xplore CSV export).
Deduplicates by DOI first, then by normalised title and year. Within a duplicate group the kept record is the first
by source priority (pubmed, europepmc, scopus, ieee, openalex_citing, openalex_search, arxiv), then by input order;
empty fields of the kept record are filled from the removed ones, and each filled field is logged.

Writes review/records_dedup.csv (same columns as records_all.csv plus 'sources' and 'merged_ids') and
review/dedup_log.csv (every removed record, the record it was merged into, the match rule and the fields filled).
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

REVIEW = Path("review")
COLUMNS = ["id", "source", "doi", "pmid", "arxiv_id", "title", "abstract", "year", "venue", "authors", "url",
           "is_preprint"]
PRIORITY = ["pubmed", "europepmc", "scopus", "ieee", "openalex_citing", "openalex_search", "arxiv"]

# CSV export column names (first match wins)
SCOPUS_MAP = {"title": ["Title"], "abstract": ["Abstract"], "year": ["Year"], "venue": ["Source title"],
              "authors": ["Authors", "Author full names"], "doi": ["DOI"], "pmid": ["PubMed ID"], "url": ["Link"],
              "doc_type": ["Document Type"], "eid": ["EID"]}
IEEE_MAP = {"title": ["Document Title"], "abstract": ["Abstract"], "year": ["Publication Year"],
            "venue": ["Publication Title"], "authors": ["Authors"], "doi": ["DOI"], "url": ["PDF Link", "Document Link"],
            "doc_type": ["Document Identifier"]}


def clean_doi(d) -> str:
    if not isinstance(d, str) or not d.strip():
        return ""
    d = d.strip()
    for p in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:"):
        if d.lower().startswith(p):
            d = d[len(p):]
    return d.lower()


def norm_title(t) -> str:
    if not isinstance(t, str):
        return ""
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
    t = re.sub(r"<[^>]+>", " ", t.lower())
    return " ".join(re.sub(r"[^a-z0-9]+", " ", t).split())


def _pick(df: pd.DataFrame, names) -> pd.Series:
    for n in names:
        if n in df.columns:
            return df[n]
    return pd.Series([""] * len(df), index=df.index)


def load_export(path: Path, source: str, mapping: dict) -> pd.DataFrame:
    x = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    out = pd.DataFrame({k: _pick(x, v) for k, v in mapping.items() if k not in ("doc_type", "eid")})
    key = _pick(x, mapping.get("eid", [])) if source == "scopus" else pd.Series(range(len(x)), index=x.index).astype(str)
    out["id"] = [f"{source}:{k if k else i}" for i, k in enumerate(key)]
    out["source"] = source
    for c in COLUMNS:                                    # e.g. IEEE exports have no PubMed ID
        if c not in out.columns:
            out[c] = ""
    out["is_preprint"] = False
    return out[COLUMNS]


def main():
    frames = [pd.read_csv(REVIEW / "records_all.csv", dtype=str, keep_default_na=False)]
    added = []
    for name, mapping in (("scopus", SCOPUS_MAP), ("ieee", IEEE_MAP)):
        p = REVIEW / "raw" / f"{name}.csv"
        if p.exists():
            frames.append(load_export(p, name, mapping))
            added.append(f"{name} ({len(frames[-1])} records)")
    df = pd.concat(frames, ignore_index=True)[COLUMNS].fillna("")
    df["doi"] = df["doi"].map(clean_doi)
    df["year"] = df["year"].astype(str).str.extract(r"(\d{4})", expand=False).fillna("")
    df["_t"] = df["title"].map(norm_title)
    df["_rank"] = df["source"].map({s: i for i, s in enumerate(PRIORITY)}).fillna(len(PRIORITY))
    df["_order"] = range(len(df))
    df = df.sort_values(["_rank", "_order"]).reset_index(drop=True)

    parent = list(range(len(df)))                        # union-find; the root is the kept record
    rule = {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(keep, drop, why):
        a, b = find(keep), find(drop)
        if a == b:
            return
        if b < a:
            a, b = b, a
        parent[b] = a
        rule.setdefault(b, why)

    for key, why in ((["doi"], "doi"), (["_t", "year"], "title+year")):
        sub = df[(df[key] != "").all(axis=1)]
        for _, g in sub.groupby(key, sort=False):
            idx = list(g.index)
            for j in idx[1:]:
                union(idx[0], j, why)

    roots = [find(i) for i in range(len(df))]
    kept = df.loc[sorted(set(roots))].copy()
    log_rows, sources, merged = [], {r: {df.at[r, "source"]} for r in kept.index}, {r: [] for r in kept.index}
    for i, r in enumerate(roots):
        if i == r:
            continue
        filled = []
        for c in ("doi", "pmid", "arxiv_id", "abstract", "venue", "authors", "year", "url"):
            if not kept.at[r, c] and df.at[i, c]:
                kept.at[r, c] = df.at[i, c]
                filled.append(c)
        sources[r].add(df.at[i, "source"])
        merged[r].append(df.at[i, "id"])
        log_rows.append({"removed_id": df.at[i, "id"], "removed_source": df.at[i, "source"],
                         "merged_into_id": df.at[r, "id"], "merged_into_source": df.at[r, "source"],
                         "match_rule": rule.get(i, "transitive"), "removed_doi": df.at[i, "doi"],
                         "removed_title": df.at[i, "title"], "removed_year": df.at[i, "year"],
                         "fields_filled_from_removed": ";".join(filled)})
    kept["sources"] = [";".join(sorted(sources[r])) for r in kept.index]
    kept["merged_ids"] = [";".join(merged[r]) for r in kept.index]
    kept = kept.sort_values("_order")[COLUMNS + ["sources", "merged_ids"]]
    kept.to_csv(REVIEW / "records_dedup.csv", index=False)
    pd.DataFrame(log_rows, columns=["removed_id", "removed_source", "merged_into_id", "merged_into_source",
                                    "match_rule", "removed_doi", "removed_title", "removed_year",
                                    "fields_filled_from_removed"]).to_csv(REVIEW / "dedup_log.csv", index=False)
    print(f"input {len(df)} records{' incl. ' + ', '.join(added) if added else ''}; removed {len(log_rows)} "
          f"duplicates; kept {len(kept)} -> review/records_dedup.csv, review/dedup_log.csv")


if __name__ == "__main__":
    main()
