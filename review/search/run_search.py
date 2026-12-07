"""Systematic review search (review/PROTOCOL_REVIEW.md, section 3). Run once, after the public time stamp.

    python -m review.search.run_search            # refuses to run before review/REGISTRATION_REVIEW.md exists

Sources (queries verbatim in review/search/queries.json):
  pubmed           NCBI E-utilities: esearch (all PMIDs), then efetch XML in batches
  europepmc        Europe PMC REST search (all fields incl. full text; includes preprints), cursor paging
  arxiv            arXiv API (export.arxiv.org), paging, 3 s between requests
  openalex_citing  OpenAlex: works citing Chudacek et al. 2014 and the PhysioNet record doi:10.13026/C22013
  openalex_search  OpenAlex: title/abstract search for "CTU-UHB"
Polite use: mailto/email parameter on every request, fixed pauses between requests, retries with back-off.

Writes:
  review/raw/<source>_<UTC timestamp>.json   every raw response of that source (list of pages, verbatim text)
  review/records_all.csv                     one normalised row per retrieved record: id, source, doi, pmid,
                                             arxiv_id, title, abstract, year, venue, authors, url, is_preprint
  review/search_log.md                       appended: run time, query, reported hit count, records retrieved
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

REVIEW = Path("review")
RAW = REVIEW / "raw"
QUERIES = REVIEW / "search" / "queries.json"
REGISTRATION = REVIEW / "REGISTRATION_REVIEW.md"
MAILTO = "madniali@mail.dlut.edu.cn"
TOOL = "ctg_review_search"
COLUMNS = ["id", "source", "doi", "pmid", "arxiv_id", "title", "abstract", "year", "venue", "authors", "url",
           "is_preprint"]
PAUSE = {"pubmed": 0.4, "europepmc": 0.5, "arxiv": 3.0, "openalex": 0.2}


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def stamp(t: dt.datetime) -> str:
    return t.strftime("%Y%m%dT%H%M%SZ")


def get(url: str, pause: float, tries: int = 5) -> str:
    """GET with a User-Agent naming the tool and contact, a fixed pause after every request, and retries."""
    req = urllib.request.Request(url, headers={"User-Agent": f"{TOOL} (mailto:{MAILTO})"})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                text = r.read().decode("utf-8")
            time.sleep(pause)
            return text
        except Exception as e:                                  # network error or HTTP 429/5xx
            if k == tries - 1:
                raise
            wait = pause * 2 ** (k + 1) + 2
            print(f"  retry {k + 1} after {type(e).__name__}: {e}; waiting {wait:.0f} s", flush=True)
            time.sleep(wait)


def clean_doi(d) -> str:
    if not isinstance(d, str) or not d.strip():
        return ""
    d = d.strip()
    for p in ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "doi:"):
        if d.lower().startswith(p):
            d = d[len(p):]
    return d.lower()


def rec(**kw) -> dict:
    r = {c: "" for c in COLUMNS}
    r.update({k: ("" if v is None else v) for k, v in kw.items()})
    r["doi"] = clean_doi(r["doi"])
    r["is_preprint"] = bool(r["is_preprint"])
    return r


# ---------------------------------------------------------------- PubMed (E-utilities)
def search_pubmed(query: str):
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    common = f"tool={TOOL}&email={urllib.parse.quote(MAILTO)}"
    raw, recs = [], []
    url = f"{base}esearch.fcgi?db=pubmed&retmode=json&retmax=10000&term={urllib.parse.quote(query)}&{common}"
    txt = get(url, PAUSE["pubmed"])
    raw.append({"url": url, "body": txt})
    res = json.loads(txt)["esearchresult"]
    count, ids = int(res["count"]), res["idlist"]
    if len(ids) < count:
        raise SystemExit(f"PubMed returned {len(ids)} of {count} IDs; paging beyond 10000 is not implemented")
    for i in range(0, len(ids), 200):
        url = f"{base}efetch.fcgi?db=pubmed&retmode=xml&id={','.join(ids[i:i + 200])}&{common}"
        txt = get(url, PAUSE["pubmed"])
        raw.append({"url": url, "body": txt})
        for art in ET.fromstring(txt).iter("PubmedArticle"):
            pmid = art.findtext(".//MedlineCitation/PMID") or ""
            a = art.find(".//Article")
            title = "".join(a.find("ArticleTitle").itertext()) if a is not None and a.find("ArticleTitle") is not None else ""
            abstract = " ".join("".join(t.itertext()) for t in art.iter("AbstractText"))
            year = (art.findtext(".//JournalIssue/PubDate/Year") or art.findtext(".//ArticleDate/Year")
                    or (art.findtext(".//JournalIssue/PubDate/MedlineDate") or "")[:4])
            venue = art.findtext(".//Journal/Title") or ""
            authors = "; ".join(f"{x.findtext('LastName') or ''} {x.findtext('Initials') or ''}".strip()
                                or (x.findtext("CollectiveName") or "") for x in art.iter("Author"))
            doi = next((x.text for x in art.iter("ArticleId") if x.get("IdType") == "doi"), "")
            ptypes = [x.text or "" for x in art.iter("PublicationType")]
            recs.append(rec(id=f"pubmed:{pmid}", source="pubmed", doi=doi, pmid=pmid, title=title, abstract=abstract,
                            year=year, venue=venue, authors=authors, url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                            is_preprint=any("Preprint" in p for p in ptypes)))
    return raw, recs, count


# ---------------------------------------------------------------- Europe PMC
def search_europepmc(query: str):
    base = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    raw, recs, cursor, count = [], [], "*", None
    while True:
        url = (f"{base}?query={urllib.parse.quote(query)}&resultType=core&format=json&pageSize=1000"
               f"&cursorMark={urllib.parse.quote(cursor)}&email={urllib.parse.quote(MAILTO)}")
        txt = get(url, PAUSE["europepmc"])
        raw.append({"url": url, "body": txt})
        d = json.loads(txt)
        count = int(d.get("hitCount", 0)) if count is None else count
        for r in d.get("resultList", {}).get("result", []):
            src, rid = r.get("source", ""), r.get("id", "")
            ptypes = r.get("pubTypeList", {}).get("pubType", [])
            venue = (r.get("journalInfo", {}).get("journal", {}).get("title")
                     or r.get("bookOrReportDetails", {}).get("publisher") or "")
            recs.append(rec(id=f"europepmc:{src}:{rid}", source="europepmc", doi=r.get("doi", ""),
                            pmid=r.get("pmid", ""), title=r.get("title", ""), abstract=r.get("abstractText", ""),
                            year=r.get("pubYear", ""), venue=venue, authors=r.get("authorString", ""),
                            url=f"https://europepmc.org/article/{src}/{rid}",
                            is_preprint=(src == "PPR") or any("preprint" in p.lower() for p in ptypes)))
        nxt = d.get("nextCursorMark")
        if not d.get("resultList", {}).get("result") or not nxt or nxt == cursor:
            break
        cursor = nxt
    return raw, recs, count


# ---------------------------------------------------------------- arXiv
def search_arxiv(query: str):
    ns = {"a": "http://www.w3.org/2005/Atom", "os": "http://a9.com/-/spec/opensearch/1.1/",
          "arxiv": "http://arxiv.org/schemas/atom"}
    raw, recs, start, count = [], [], 0, None
    while True:
        url = (f"https://export.arxiv.org/api/query?search_query={urllib.parse.quote(query)}"
               f"&start={start}&max_results=200")
        txt = get(url, PAUSE["arxiv"])
        raw.append({"url": url, "body": txt})
        root = ET.fromstring(txt)
        if count is None:
            count = int(root.findtext("os:totalResults", default="0", namespaces=ns))
        entries = root.findall("a:entry", ns)
        for e in entries:
            aid = (e.findtext("a:id", default="", namespaces=ns) or "").rsplit("/abs/", 1)[-1]
            recs.append(rec(id=f"arxiv:{aid}", source="arxiv", doi=e.findtext("arxiv:doi", default="", namespaces=ns),
                            arxiv_id=aid, title=" ".join((e.findtext("a:title", default="", namespaces=ns)).split()),
                            abstract=" ".join((e.findtext("a:summary", default="", namespaces=ns)).split()),
                            year=(e.findtext("a:published", default="", namespaces=ns))[:4],
                            venue=e.findtext("arxiv:journal_ref", default="arXiv", namespaces=ns) or "arXiv",
                            authors="; ".join(x.findtext("a:name", default="", namespaces=ns)
                                              for x in e.findall("a:author", ns)),
                            url=f"https://arxiv.org/abs/{aid}", is_preprint=True))
        start += len(entries)
        if not entries or start >= count:
            break
    return raw, recs, count


# ---------------------------------------------------------------- OpenAlex
def _openalex_pages(filter_: str):
    raw, results, cursor, count = [], [], "*", None
    while cursor:
        url = (f"https://api.openalex.org/works?filter={urllib.parse.quote(filter_, safe=':,|')}&per-page=200"
               f"&cursor={urllib.parse.quote(cursor)}&mailto={urllib.parse.quote(MAILTO)}")
        txt = get(url, PAUSE["openalex"])
        raw.append({"url": url, "body": txt})
        d = json.loads(txt)
        count = int(d["meta"]["count"]) if count is None else count
        results += d.get("results", [])
        cursor = d["meta"].get("next_cursor") if d.get("results") else None
    return raw, results, count


def _abstract(inv) -> str:
    if not inv:
        return ""
    pos = sorted((p, w) for w, ps in inv.items() for p in ps)
    return " ".join(w for _, w in pos)


def _openalex_rec(w: dict, source: str) -> dict:
    ids = w.get("ids") or {}
    loc = w.get("primary_location") or {}
    src = loc.get("source") or {}
    pmid = (ids.get("pmid") or "").rsplit("/", 1)[-1]
    doi = w.get("doi") or ""
    arxiv = clean_doi(doi).split("arxiv.", 1)[-1] if clean_doi(doi).startswith("10.48550/arxiv.") else ""
    return rec(id=f"{source}:{w['id'].rsplit('/', 1)[-1]}", source=source, doi=doi, pmid=pmid, arxiv_id=arxiv,
               title=w.get("display_name") or "", abstract=_abstract(w.get("abstract_inverted_index")),
               year=w.get("publication_year") or "", venue=src.get("display_name") or "",
               authors="; ".join((a.get("author") or {}).get("display_name") or "" for a in w.get("authorships") or []),
               url=w.get("id"), is_preprint=(w.get("type") == "preprint") or (src.get("type") == "repository"))


def search_openalex_citing(cites_doi: list):
    raw, recs, counts = [], [], {}
    for doi in cites_doi:
        url = f"https://api.openalex.org/works/doi:{doi}?mailto={urllib.parse.quote(MAILTO)}"
        try:
            txt = get(url, PAUSE["openalex"])
        except Exception as e:                                  # e.g. the dataset DOI is not indexed (HTTP 404)
            raw.append({"url": url, "error": f"{type(e).__name__}: {e}"})
            counts[doi] = f"not found in OpenAlex ({type(e).__name__}: {e})"
            continue
        raw.append({"url": url, "body": txt})
        wid = json.loads(txt)["id"].rsplit("/", 1)[-1]
        r, res, n = _openalex_pages(f"cites:{wid}")
        raw += r
        counts[doi] = f"{wid}: {n} citing works"
        recs += [_openalex_rec(w, "openalex_citing") for w in res]
    return raw, recs, counts


def search_openalex_search(term: str):
    raw, res, n = _openalex_pages(f"title_and_abstract.search:{term}")
    return raw, [_openalex_rec(w, "openalex_search") for w in res], n


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="pubmed,europepmc,arxiv,openalex_citing,openalex_search")
    args = ap.parse_args()
    if not REGISTRATION.exists():
        raise SystemExit(f"{REGISTRATION} does not exist: the search runs only after the public time stamp")
    q = {x["source"]: x["query"] for x in json.loads(QUERIES.read_text(encoding="utf-8"))["queries"]}
    RAW.mkdir(parents=True, exist_ok=True)
    fn = {"pubmed": search_pubmed, "europepmc": search_europepmc, "arxiv": search_arxiv,
          "openalex_citing": lambda x: search_openalex_citing(x["cites_doi"]),
          "openalex_search": search_openalex_search}
    t_run = utc_now()
    log = [f"\n## Search run {t_run:%Y-%m-%d %H:%M:%S} UTC\n",
           "| Source | Query | Started (UTC) | Finished (UTC) | Hits reported by the source | Records retrieved | Raw file |",
           "|---|---|---|---|---|---|---|"]
    all_recs = []
    for s in [x.strip() for x in args.sources.split(",")]:
        t0 = utc_now()
        print(f"{s} ...", flush=True)
        raw, recs, count = fn[s](q[s])
        t1 = utc_now()
        rf = RAW / f"{s}_{stamp(t0)}.json"
        rf.write_text(json.dumps({"source": s, "query": q[s], "started_utc": t0.isoformat(),
                                  "finished_utc": t1.isoformat(), "responses": raw}, ensure_ascii=False),
                      encoding="utf-8")
        all_recs += recs
        qtxt = json.dumps(q[s], ensure_ascii=False) if not isinstance(q[s], str) else q[s]
        log.append(f"| {s} | `{qtxt}` | {t0:%Y-%m-%d %H:%M:%S} | {t1:%H:%M:%S} | {count} | {len(recs)} | `{rf.as_posix()}` |")
        print(f"  {s}: reported {count}, retrieved {len(recs)}", flush=True)
    df = pd.DataFrame(all_recs, columns=COLUMNS)
    df.to_csv(REVIEW / "records_all.csv", index=False)
    log.append(f"\nTotal records retrieved: {len(df)} (`review/records_all.csv`). Search date: {t_run:%Y-%m-%d}.\n")
    with open(REVIEW / "search_log.md", "a", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print(f"wrote {REVIEW / 'records_all.csv'} ({len(df)} records)")


if __name__ == "__main__":
    main()
