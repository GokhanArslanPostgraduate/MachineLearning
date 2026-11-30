import os

SEED_VALUE = 42

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
DATA_ANNOT_DIR = os.path.join(BASE_DIR, "data", "raw")
DATA_PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

for d in [DATA_RAW_DIR, DATA_PROC_DIR, OUTPUT_DIR]:
    os.makedirs(d, exist_ok=True)