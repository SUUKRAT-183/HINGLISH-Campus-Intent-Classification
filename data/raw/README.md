# data/raw  — preserved original data

* Files here are the ORIGINAL collected data. Do not edit them after collection, except to REDACT personal
  data (replace with `[REDACTED]`) and record that in `source_log.csv` (`redactions_applied`).
* After the final redaction, create the integrity manifest (Linux/macOS):
      sha256sum seeds/*.csv form_responses.csv > MANIFEST.sha256
  Windows PowerShell:
      Get-FileHash seeds\*.csv, form_responses.csv -Algorithm SHA256 | Format-Table -AutoSize > MANIFEST.txt
* Seed sheets: copy `seeds/seeds_template.csv` to e.g. `seeds/seeds_own.csv` (SRC01), `seeds/seeds_team.csv` (SRC02).
* Google Form export: save as `form_responses.csv` (see docs/collection_plan.md, section 4).
