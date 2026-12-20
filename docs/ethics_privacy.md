# Privacy and ethics

- The dataset contains no real student data. All seeds were drafted by an LLM (Claude) from a written specification (source SRC07, generation_method `llm_drafted_seed`) and then reviewed by the project author. Variants were produced by src/translit.py from these seeds (SRC06, all `is_synthetic=True`).
- No personal data was collected. No names, phone numbers, emails, roll numbers or accounts are in the data; src/merge_sources.py screens for these patterns and the validator fails on them.
- No web scraping was done. check_robots.py is shipped as the data-collection tooling and was not needed for this dataset (SRC04 unused). The Google Form (SRC03) was dropped and no form data exists.
- If classmate queries are added later they go in as SRC01/SRC02 with consent, no identifiers, and are reported separately.
- Because the data is synthetic and single-source, results say how models handle this style of query, not how real students write. That is stated in the report limitations.
- The chatbot is a routing aid only. Wrong routing should fall back to a human helpdesk; out_of_scope is the default for unclear input.
