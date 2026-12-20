"""Single source of truth for the dataset schema and controlled vocabularies.

Every script imports from here, so a vocabulary change is made in one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

RANDOM_SEED = 42  # used for sampling, splitting and shuffling everywhere

# ---- controlled vocabularies -------------------------------------------------
LABELS = ["admission", "fees", "hostel", "exams", "placement", "scholarships", "out_of_scope"]
SCRIPT_TYPES = ["devanagari", "romanized", "mixed_script"]
MIX_TYPES = ["hindi", "english", "code_mixed"]
OOS_SUBTYPES = ["greeting", "smalltalk", "campus_other", "offtopic", "vague", "abusive"]
FLAGS = ["multi_intent", "ambiguous", "uncertain"]  # one value per row, or "" (see annotation guide)

# How a row came into existence. Drives is_synthetic validation.
GENERATION_METHODS = [
    "llm_drafted_seed",      # SRC07: seed drafted by an LLM (synthetic, NOT real student data)
    "manual_seed",           # written by project author/teammate
    "form_contribution",     # consented anonymous Google Form contribution
    "manual_paraphrase",     # human-written paraphrase of a seed
    "manual_script_variant", # human-written Devanagari<->Roman rewrite of a seed
    "translit_auto",         # program-generated script variant (translit.py)
    "spellvar_auto",         # program-generated Romanized spelling variant (translit.py)
]
AUTO_METHODS = {"translit_auto", "spellvar_auto"}  # these MUST have is_synthetic=True

# State of human verification for auto-generated rows
TRANSLIT_CHECKED = ["not_applicable", "unchecked", "spot_ok", "spot_corrected", "manual_completed"]

# Annotator codes. "A+B" = label settled by two-annotator adjudication.
ANNOTATOR_IDS = {"A", "B", "A+B"}

# ---- columns -------------------------------------------------------------------
# The nine columns you specified, in this order:
CORE_COLUMNS = ["text", "label", "script_type", "mix_type", "seed_id",
                "source", "annotator", "date", "is_synthetic"]
# Extra bookkeeping columns (documented in docs/collection_plan.md):
EXTRA_COLUMNS = ["row_id", "generation_method", "translit_status", "translit_checked",
                 "parent_row_id", "label_intended", "flag", "oos_subtype",
                 "mix_type_source", "tricky", "author", "seed_source"]
ALL_COLUMNS = CORE_COLUMNS + EXTRA_COLUMNS

MIN_ROWS_PER_CLASS_WARN = 30

# generation methods that count as an independent seed (not a derived variant)
SEED_METHODS = ["manual_seed", "form_contribution", "llm_drafted_seed"]
