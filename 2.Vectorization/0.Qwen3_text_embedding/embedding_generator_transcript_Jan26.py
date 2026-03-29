'''
Purpose: Convert each sentence into a 1024-dimensional embedding with Qwen3 (0.6B)
Input: Raw transcripts (0.Data/1.Interim/Sample_IT_Feb24/sentence_split_train_23_24.csv, sentence_split_test_2025.csv)
Output: Sentence-split, cleaned transcripts for 23-24 (train) and 2025 (test). (0.Data/2.Processed/1.1_Vectorization_Feb24/*.jsonl)

!!Note: Change INPUT_CSV path separately(line46) for "sentence_split_train_23_24.csv" or "sentence_split_test_2025.csv" to process train and test separately.

'''
import os
import glob
import re
import json
import string
import pandas as pd
from nltk.tokenize import sent_tokenize
import nltk
from scipy.stats import false_discovery_control
from tqdm import tqdm
from datetime import datetime

# --- Disable TensorFlow to avoid Keras 3 compatibility issue ---
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['USE_TF'] = 'NO'

from sentence_transformers import SentenceTransformer

# --- CONFIG ---
nltk.download('punkt', quiet=True)

# ============================================
# TEST MODE: Set to True to process only first 10 rows
# ============================================
TEST_MODE = False             # Set to False for full processing
TEST_ROWS = 10              # Number of rows to process in test mode

USE_INSTRUCTION = True      # Whether to prepend the instruction text
TARGET_DIM = 1024            # Embedding dimension

# ============================================
# TRANSCRIPT DATA CONFIGURATION
# ============================================
# Get the directory of this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..", "..")

INPUT_CSV = os.path.join(PROJECT_ROOT, "0.Data", "1.Interim", "Sample_IT_Feb24", "sentence_split_test_25.csv") # Update this path to the actual CSV file, Test and Train seperately run 
OUTPUT_FOLDER = os.path.join(PROJECT_ROOT, "0.Data", "2.Processed", "1.1_Vectorization_Feb24")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

TEXT_COLUMN = "updated_split"  # Column to vectorize
ID_COLUMN = "unique_id"  # Preprocessing hash; must be preserved in JSONL for downstream joins

# --- Load Model ---
print("Loading Qwen3-Embedding-0.6B model...")
model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", truncate_dim=TARGET_DIM)
print("Model loaded successfully")

# --- Instruction Text (for Earnings Call Transcripts) ---
instruction_text = (
    "Represent the earning call transcript for clustering, focusing on distinguishing "
    "business topics, financial metrics, and strategic initiatives discussed by company executives."
)

def _json_safe_scalar(v):
    """Values safe for json.dumps (no NaN/NaT that break strict JSON consumers)."""
    if v is None:
        return None
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    try:
        if pd.isna(v):
            return None
    except TypeError:
        pass
    return v


def row_to_json_safe_dict(row: pd.Series) -> dict:
    return {k: _json_safe_scalar(v) for k, v in row.items()}


# --- Process Transcript CSV ---
def process_transcript_csv(file_path):
    """
    Process earnings call transcript CSV and generate embeddings.
    
    Each row is already a sentence, so we process each row independently.
    All CSV columns are preserved in the output JSONL (JSON-safe scalars).
    The unique_id column is required and written explicitly for downstream alignment.
    """
    file_name = os.path.basename(file_path)
    file_base_name = os.path.splitext(file_name)[0]
    
    # --- Dynamic output filename with date ---
    # today = datetime.now().strftime("%Y%m%d")  # Format: YYYYMMDD (e.g., 20260126)
    today = "20260224"  # Hard-coded the file creation date to 20260224.
    instr_tag = "InstrAware" if USE_INSTRUCTION else "Standard"
    test_tag = f"_TEST{TEST_ROWS}" if TEST_MODE else ""
    
    output_jsonl = os.path.join(
        OUTPUT_FOLDER,
        f"{file_base_name}_vectorization_{today}_Qwen3_{TARGET_DIM}_{instr_tag}{test_tag}.jsonl"
    )

    print(f"\n{'='*70}")
    print(f"Processing: {file_name}")
    print(f"Output: {os.path.basename(output_jsonl)}")
    print(f"{'='*70}")

    # Load CSV
    df = pd.read_csv(file_path)
    original_rows = len(df)
    
    # ============================================
    # TEST MODE: Limit to first N rows
    # ============================================
    if TEST_MODE:
        df = df.head(TEST_ROWS)
        print(f"TEST MODE: Processing only first {TEST_ROWS} rows")
    
    total_rows = len(df)
    
    # Check if text column exists
    if TEXT_COLUMN not in df.columns:
        print(f"ERROR: Column '{TEXT_COLUMN}' not found in CSV")
        print(f"Available columns: {list(df.columns)}")
        return

    if ID_COLUMN not in df.columns:
        print(f"ERROR: Column '{ID_COLUMN}' not found in CSV (required for downstream joins)")
        print(f"Available columns: {list(df.columns)}")
        return

    if TEST_MODE:
        print(f"Original rows: {original_rows:,}")
        print(f"Test rows: {total_rows} (limited)")
    else:
        print(f"Total rows: {total_rows:,}")
    print(f"Text column: {TEXT_COLUMN}")
    print(f"ID column: {ID_COLUMN} (preserved in JSONL)")
    print(f"Total columns: {len(df.columns)}")

    # --- Resume logic ---
    processed_count = 0
    if os.path.exists(output_jsonl):
        with open(output_jsonl, "r") as f:
            processed_count = sum(1 for _ in f)
        print(f"Resuming: {processed_count:,}/{total_rows:,} rows processed already.")
    else:
        print(f"Starting new file.")

    # --- Process rows ---
    with open(output_jsonl, "a", encoding='utf-8') as f:
        for idx, (_, row) in enumerate(tqdm(df.iterrows(), total=total_rows, desc="Generating embeddings")):
            if idx < processed_count:
                continue  # Skip already processed rows

            # Get text to embed
            text = str(row.get(TEXT_COLUMN, "")).strip()
            
            # Skip empty text
            if not text or text == 'nan':
                continue

            # --- Prepare text with instruction ---
            if USE_INSTRUCTION:
                text_to_embed = f"Instruct: {instruction_text}\nQuery: {text}"
            else:
                text_to_embed = text

            # --- Generate embedding ---
            try:
                embedding = model.encode(text_to_embed, show_progress_bar=False)
                embedding_list = embedding.tolist()
            except Exception as e:
                print(f"\nError embedding row {idx}: {e}")
                continue

            # --- Create output record (preserve ALL CSV columns, JSON-safe) ---
            output_record = row_to_json_safe_dict(row)

            # Explicit unique_id for downstream joins (string; None if missing)
            uid = row.get(ID_COLUMN)
            if uid is not None and not (isinstance(uid, float) and pd.isna(uid)):
                output_record[ID_COLUMN] = str(uid).strip()
            else:
                output_record[ID_COLUMN] = None

            # Add embedding
            output_record['embedding'] = embedding_list
            output_record['embedding_dim'] = TARGET_DIM
            output_record['embedding_model'] = 'Qwen3-Embedding-0.6B'
            output_record['use_instruction'] = USE_INSTRUCTION

            # Add row index for reference
            output_record['row_index'] = idx

            # Write to JSONL
            f.write(json.dumps(output_record, ensure_ascii=False) + "\n")

    print(f"\n{'='*70}")
    print(f"✓ Processing complete!")
    print(f"Output saved to: {output_jsonl}")
    print(f"Total embeddings generated: {total_rows - processed_count:,}")
    print(f"{'='*70}\n")


# --- Main ---
if __name__ == "__main__":
    print("\n" + "="*70)
    print("EARNINGS CALL TRANSCRIPT EMBEDDING GENERATOR")
    if TEST_MODE:
        print(f"TEST MODE: Processing only {TEST_ROWS} rows")
    print("="*70)
    print(f"Model: Qwen3-Embedding-0.6B")
    print(f"Dimension: {TARGET_DIM}")
    print(f"Instruction-aware: {USE_INSTRUCTION}")
    print(f"Text column: {TEXT_COLUMN}")
    if TEST_MODE:
        print(f"Test mode: ON (first {TEST_ROWS} rows only)")
    print("="*70 + "\n")
    
    # Check if input file exists
    if not os.path.exists(INPUT_CSV):
        print(f"ERROR: Input file not found: {INPUT_CSV}")
        exit(1)
    
    # Process the CSV
    process_transcript_csv(INPUT_CSV)
    
    print("\n" + "="*70)
    print("ALL DONE! ✓")
    print("="*70)
