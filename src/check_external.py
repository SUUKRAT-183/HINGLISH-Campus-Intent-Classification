"""Check the scraped external evaluation set: class spread, flag counts, and a sample to eyeball.

Run from the project root (the folder containing src/ and data/):
    python src/check_external.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ev_path = ROOT / "data/processed/external_eval.csv"
raw_path = ROOT / "data/raw/scraped/faq_questions_raw.csv"

ev = pd.read_csv(ev_path, dtype=str, keep_default_na=False)
raw = pd.read_csv(raw_path, dtype=str, keep_default_na=False)

print(f"Labelled rows in external_eval.csv: {len(ev)}  (raw scraped questions: {len(raw)})\n")
print("Rows per class (aim for at least ~5 each; fewer means that class's score is noise):")
counts = ev.label_intended.value_counts()
print(counts.to_string(), "\n")
missing = [c for c in ["admission", "fees", "hostel", "exams", "placement", "scholarships"] if c not in counts.index]
if missing:
    print("NO rows at all for:", ", ".join(missing), "\n")
print("Why raw questions did / did not get a label:")
print(raw.flag.value_counts().to_string(), "\n")
print("Rows per source page:")
print(raw.url.value_counts().to_string(), "\n")
print("30 random labelled rows: delete any wrong ones from data/processed/external_eval.csv")
print(ev.sample(min(30, len(ev)), random_state=1)[["text", "label_intended"]].to_string())
