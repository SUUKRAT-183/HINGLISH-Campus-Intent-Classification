"""Collect real FAQ questions from public web pages (web-scraping collection code).

Run from the project root:
    python src/scrape_faq.py --urls data/raw/scrape_urls.txt

What it does
  1. Reads page URLs (one per line, '#' = comment) from --urls.
  2. For every URL it fetches and obeys robots.txt. Disallowed or unreachable robots -> page skipped and logged.
  3. Extracts question-like text only (not answers), drops anything that looks like personal data.
  4. Writes:
       data/raw/scraped/faq_questions_raw.csv   all kept questions + url, access date, page sha256
       data/raw/scraped/scrape_log.csv           one row per URL: status, robots decision, counts
       data/processed/external_eval.csv          subset that got an UNAMBIGUOUS keyword label
  5. Appends/updates source SRC08 in data/raw/source_log.csv.

IMPORTANT
  * Labels here are keyword-rule guesses (flag=auto_keyword), not human labels. Say so in the report.
  * Scraped rows are an EXTERNAL EVALUATION SET. They are never mixed into train/val/test splits.
  * Only scrape pages whose terms allow it. Record terms in source_log.csv (terms_url / terms_summary).
"""
import argparse, csv, hashlib, re, sys, time, unicodedata, urllib.parse, urllib.robotparser
from datetime import date, datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
UA = "UCS551-student-project-bot/1.0 (coursework; contact: see project README)"
SOURCE_ID = "SRC08"

QWORDS = ("what", "how", "when", "where", "who", "why", "which",
          "क्या", "कैसे", "कब", "कहाँ", "कहां", "कौन", "कितना", "कितनी", "कितने", "क्यों")  # count even without '?'
PREFIX = re.compile(r"^\s*(?:q(?:uestion)?\s*[#.]?\s*\d*\s*[.:)\-]?\s+|q(?:uestion)?\s*[#.]?\s*\d+\s*[.:)\-]\s*|q\s*:\s*|\d+\s*[.)]\s*|[a-z]\s*[.)]\s+)", re.I)
PII = re.compile(r"(@[\w.-]+\.\w+)|(\b\d{10}\b)|(\+91[\s-]?\d{5})|(\b\d{3,4}[-\s]\d{6,8}\b)")

# Provisional keyword labels. Order of tie-break follows docs/annotation_guide.md (money -> fees).
KW = {
    "fees": ["fee", "fees", "payment", "refund", "tuition", "installment", "फीस", "शुल्क"],
    "hostel": ["hostel", "mess", "warden", "accommodation", "dormitory", "हॉस्टल", "छात्रावास"],
    "exams": ["exam", "examination", "result", "admit card", "date sheet", "re-evaluation", "backlog",
              "supplementary", "marksheet", "परीक्षा", "रिज़ल्ट", "परिणाम"],
    "placement": ["placement", "recruit", "internship", "package", "campus drive", "प्लेसमेंट", "नौकरी"],
    "scholarships": ["scholarship", "financial aid", "fellowship", "freeship", "छात्रवृत्ति"],
    "admission": ["admission", "eligibility", "cutoff", "cut-off", "counselling",
                  "counseling", "entrance", "प्रवेश", "दाखिला", "एडमिशन"],
}


def norm(s):
    s = unicodedata.normalize("NFC", s)
    return re.sub(r"\s+", " ", s).strip()


def clean_question(t):
    """Strip 'Q1.' / '3.' prefixes and cut off a trailing answer after the first '?'."""
    t = PREFIX.sub("", t).strip()
    i = t.find("?")
    if 0 < i < 200 and len(t) > i + 1:
        t = t[: i + 1].strip()
    return t


def looks_like_question(t):
    if not (8 <= len(t) <= 200) or len(t.split()) < 3:
        return False
    low = t.lower()
    return t.endswith(("?", "？")) or low.startswith(QWORDS)


def keyword_label(t):
    low = t.lower()
    hits = [lab for lab, words in KW.items() if any(w in low for w in words)]
    if len(hits) == 1:
        return hits[0], "auto_keyword"
    if set(hits) == {"fees", "hostel"}:
        return "fees", "auto_keyword_rule_money"
    return "", "ambiguous" if hits else "no_keyword"


def robots_allows(url, session):
    p = urllib.parse.urlparse(url)
    robots_url = f"{p.scheme}://{p.netloc}/robots.txt"
    try:
        r = session.get(robots_url, timeout=15)
    except requests.RequestException as e:
        return False, f"robots_unreachable:{type(e).__name__}"
    if r.status_code in (404, 410):
        return True, "no_robots_txt"
    if r.status_code != 200:
        return False, f"robots_status_{r.status_code}"
    rp = urllib.robotparser.RobotFileParser()
    rp.parse(r.text.splitlines())
    return (rp.can_fetch(UA, url), "robots_ok" if rp.can_fetch(UA, url) else "robots_disallow")


def extract_questions(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer"]):
        tag.decompose()
    seen, out = set(), []
    for el in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "summary", "dt", "button", "a", "li", "p",
                             "span", "strong", "b", "div"]):
        if el.name == "div" and not any(k in " ".join(el.get("class", [])).lower() for k in ("faq", "question", "accordion")):
            continue
        t = clean_question(norm(el.get_text(" ", strip=True)))
        if t in seen or not looks_like_question(t):
            continue
        # skip containers that merely wrap long answers
        if len(t) > 200:
            continue
        seen.add(t)
        out.append(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urls", default=str(ROOT / "data/raw/scrape_urls.txt"))
    ap.add_argument("--delay", type=float, default=3.0, help="seconds between requests")
    ap.add_argument("--out-dir", default=str(ROOT / "data/raw/scraped"))
    ap.add_argument("--eval-out", default=str(ROOT / "data/processed/external_eval.csv"))
    ap.add_argument("--source-log", default=str(ROOT / "data/raw/source_log.csv"))
    ap.add_argument("--terms-note", default="", help="where you checked the site terms (URL or note)")
    a = ap.parse_args()

    urls = [u.strip() for u in Path(a.urls).read_text(encoding="utf-8").splitlines()
            if u.strip() and not u.strip().startswith("#")]
    if not urls:
        sys.exit("No URLs found. Put one public FAQ page URL per line in " + a.urls)

    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    Path(a.eval_out).parent.mkdir(parents=True, exist_ok=True)
    s = requests.Session(); s.headers["User-Agent"] = UA
    today = date.today().isoformat()
    rows, log = [], []

    for i, url in enumerate(urls):
        if i:
            time.sleep(a.delay)
        ok, why = robots_allows(url, s)
        rec = dict(url=url, access_date=today, robots_decision=why, http_status="", n_questions=0, page_sha256="")
        if not ok:
            log.append(rec); print(f"SKIP  {url}  ({why})"); continue
        try:
            r = s.get(url, timeout=20)
            rec["http_status"] = r.status_code
            if r.status_code != 200:
                log.append(rec); print(f"SKIP  {url}  (HTTP {r.status_code})"); continue
            try:
                html = r.content.decode("utf-8")      # most Indian sites; avoids mojibake when charset is undeclared
            except UnicodeDecodeError:
                html = r.text
        except requests.RequestException as e:
            rec["http_status"] = f"error:{type(e).__name__}"; log.append(rec); print(f"SKIP  {url}  ({e})"); continue
        rec["page_sha256"] = hashlib.sha256(r.content).hexdigest()
        qs = [q for q in extract_questions(html) if not PII.search(q)]
        rec["n_questions"] = len(qs); log.append(rec)
        print(f"OK    {url}  -> {len(qs)} questions")
        for q in qs:
            lab, flag = keyword_label(q)
            rows.append(dict(text=q, label_intended=lab, flag=flag, source_id=SOURCE_ID, author="scraper",
                             date=today, url=url, page_sha256=rec["page_sha256"]))

    # de-duplicate by lowercase text across pages
    uniq, seen = [], set()
    for r in rows:
        k = r["text"].lower()
        if k not in seen:
            seen.add(k); uniq.append(r)

    cols = ["text", "label_intended", "flag", "source_id", "author", "date", "url", "page_sha256"]
    with open(out_dir / "faq_questions_raw.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(uniq)
    with open(out_dir / "scrape_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys())); w.writeheader(); w.writerows(log)
    labelled = [r for r in uniq if r["label_intended"]]
    with open(a.eval_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(labelled)
    print(f"\nkept {len(uniq)} unique questions; {len(labelled)} have an unambiguous keyword label")
    print(f"wrote {out_dir/'faq_questions_raw.csv'}, {out_dir/'scrape_log.csv'}, {a.eval_out}")

    # source log row
    import pandas as pd
    p = Path(a.source_log)
    if p.exists():
        sl = pd.read_csv(p, dtype=str, keep_default_na=False)
        row = {c: "" for c in sl.columns}
        row.update(source_id=SOURCE_ID, source_type="web_scrape_public_faq",
                   description="Question text scraped from public FAQ pages; used ONLY as an external evaluation set",
                   collector="scrape_faq.py", collection_method="requests + BeautifulSoup, robots.txt obeyed, 3 s delay",
                   collection_start=today, collection_end=today, n_rows_raw=str(len(uniq)),
                   usage_conditions="Question text only, for coursework; terms checked by authors",
                   consent_basis="public web pages, no personal data", robots_txt_checked="Y",
                   robots_checked_date=today, terms_url=a.terms_note, text_copied_verbatim="Y (questions only)",
                   redactions_applied="emails/phone numbers dropped", status="collected",
                   notes="Labels are keyword-rule guesses (not human); see scrape_log.csv for per-URL robots decision")
        sl = sl[sl.source_id != SOURCE_ID]
        pd.concat([sl, pd.DataFrame([row])], ignore_index=True).to_csv(p, index=False)
        print(f"updated {p} ({SOURCE_ID})")


if __name__ == "__main__":
    main()
