#!/usr/bin/env python3
"""Extract results from database to CSV files"""
import sqlite3
import csv
from pathlib import Path

DB_PATH = Path("data/runs.db")
OUTPUT_DIR = Path("data/results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def extract_results():
    """Extract all results from database"""
    if not DB_PATH.exists():
        print(f"❌ Database not found: {DB_PATH}")
        print("   Run some benchmarks first!")
        return
    
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    
    # Check if table exists
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='runs';")
    if not cursor.fetchone():
        print("❌ No 'runs' table found in database!")
        return
    
    # Get all runs
    cursor.execute("""
        SELECT mode, model, task, limit_n, elapsed_s, total_energy_wh, accuracy
        FROM runs
        ORDER BY mode, model, task
    """)
    
    all_runs = cursor.fetchall()
    
    if len(all_runs) == 0:
        print("⚠️  No runs found in database!")
        return
    
    # Separate by mode
    llm_runs = [r for r in all_runs if r[0] == "llm"]
    imagegen_runs = [r for r in all_runs if r[0] == "imagegen"]
    
    # Write LLM results
    if llm_runs:
        llm_file = OUTPUT_DIR / "results_llm.csv"
        with open(llm_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "task", "samples", "time_s", "energy_wh", "accuracy_%"])
            for row in llm_runs:
                writer.writerow([row[1], row[2], row[3], row[4], row[5], row[6]])
        print(f"✅ LLM results: {llm_file} ({len(llm_runs)} runs)")
    
    # Write ImageGen results
    if imagegen_runs:
        imagegen_file = OUTPUT_DIR / "results_imagegen.csv"
        with open(imagegen_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "task", "samples", "time_s", "energy_wh", "clip_score"])
            for row in imagegen_runs:
                writer.writerow([row[1], row[2], row[3], row[4], row[5], row[6]])
        print(f"✅ ImageGen results: {imagegen_file} ({len(imagegen_runs)} runs)")
    
    # Write combined results
    combined_file = OUTPUT_DIR / "results_combined.csv"
    with open(combined_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "model", "task", "samples", "time_s", "energy_wh", "score"])
        for row in all_runs:
            writer.writerow(row)
    print(f"✅ Combined results: {combined_file} ({len(all_runs)} runs)")
    
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"Total runs: {len(all_runs)}")
    print(f"  LLM: {len(llm_runs)}")
    print(f"  ImageGen: {len(imagegen_runs)}")
    
    conn.close()

if __name__ == "__main__":
    print("Extracting results from database...\n")
    extract_results()
    print(f"\n✅ Extraction complete!")
