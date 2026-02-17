#!/usr/bin/env python3
"""
Quantized LLM Benchmark Runner

Executes LLM benchmarks at different precision levels (FP16, INT8, INT4)
with energy monitoring to analyze quantization tradeoffs.

Usage:
    python run_benchmark_quantized.py --model facebook/opt-350m --task hellaswag --limit 500 --quantization int8
"""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import lm_eval
from lm_eval.models.huggingface import HFLM
import time
import subprocess
import sqlite3
import signal
import json
from pathlib import Path
from datetime import datetime

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
RUNS_DIR = PROJECT_ROOT / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = PROJECT_ROOT / "data/results/benchmark_results.db"

# Monitor script paths
MONITOR_DIR = PROJECT_ROOT / "src/monitoring"
PDU_SCRIPT = MONITOR_DIR / "monitor_pdu.py"
GPU_SCRIPT = MONITOR_DIR / "monitor_gpu.py"


def start_monitor(script_path, run_name, outdir):
    """Start energy monitoring subprocess."""
    if not script_path.exists():
        print(f"[WARN] Monitor not found: {script_path}")
        return None
    
    cmd = [
        "python3", str(script_path),
        "--run-name", run_name,
        "--output-dir", str(outdir),
        "--interval", "0.5"
    ]
    
    log_name = "pdu.log" if "pdu" in script_path.name else "gpu.log"
    log_file = open(outdir / log_name, "w")
    
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    proc._log_file = log_file
    time.sleep(1)
    return proc


def stop_monitor(proc):
    """Stop monitoring subprocess."""
    if not proc:
        return
    try:
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=5)
    except:
        proc.kill()
    finally:
        if hasattr(proc, "_log_file"):
            proc._log_file.close()


def parse_pdu_energy(json_path):
    """Calculate total energy from PDU JSON log."""
    try:
        with open(json_path) as f:
            data = json.load(f)
        
        if len(data) < 2:
            return None
        
        from dateutil import parser as dparser
        rows = []
        for r in data:
            ts = r.get("timestamp")
            power = r.get("power_draw")
            if ts and power:
                rows.append((dparser.parse(ts), float(power)))
        
        if len(rows) < 2:
            return None
        
        rows.sort(key=lambda x: x[0])
        total_j = 0.0
        for i in range(1, len(rows)):
            dt = (rows[i][0] - rows[i-1][0]).total_seconds()
            avg_power = (rows[i][1] + rows[i-1][1]) / 2
            total_j += avg_power * dt
        
        return total_j / 3600.0
    except Exception as e:
        print(f"[ERROR] Failed to parse PDU energy: {e}")
        return None


def save_run(model, task, mode, samples, time_s, energy_wh, accuracy_pct=None):
    """Save run results to database."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            model TEXT NOT NULL,
            task TEXT NOT NULL,
            mode TEXT NOT NULL,
            samples INTEGER NOT NULL,
            time_s REAL NOT NULL,
            energy_wh REAL NOT NULL,
            accuracy_pct REAL,
            clip_score REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    cursor.execute("""
        INSERT INTO runs (model, task, mode, samples, time_s, energy_wh, accuracy_pct)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (model, task, mode, samples, time_s, energy_wh, accuracy_pct))
    
    conn.commit()
    run_id = cursor.lastrowid
    conn.close()
    return run_id


def extract_accuracy(results, task):
    """Extract accuracy from lm-eval results."""
    try:
        task_results = results['results'][task]
        
        accuracy_keys = [
            "acc,none", "acc_norm,none", "acc", "acc_norm",
            "exact_match,none", "exact_match", "accuracy", "em"
        ]
        
        for key in accuracy_keys:
            if key in task_results:
                value = task_results[key]
                
                if isinstance(value, dict):
                    for subkey in ["value", "score", "mean"]:
                        if subkey in value:
                            value = value[subkey]
                            break
                
                value = float(value)
                accuracy_pct = value * 100 if value <= 1.0 else value
                
                print(f"[INFO] Accuracy ({key}): {accuracy_pct:.2f}%")
                return accuracy_pct
        
        print(f"[WARN] Could not extract accuracy")
        return None
    except Exception as e:
        print(f"[ERROR] Failed to extract accuracy: {e}")
        return None


def load_quantized_model(model_name, quantization="fp16"):
    """Load model with specified quantization level."""
    print(f"Loading {model_name} with {quantization.upper()} quantization...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    if quantization == "fp16":
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )
    elif quantization == "int8":
        config = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=config,
            device_map="auto"
        )
    elif quantization == "int4":
        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=config,
            device_map="auto"
        )
    else:
        raise ValueError(f"Unknown quantization: {quantization}")
    
    if torch.cuda.is_available():
        mem_allocated = torch.cuda.memory_allocated() / 1e9
        print(f"GPU memory: {mem_allocated:.2f} GB")
    
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description="Quantized LLM benchmark with energy monitoring")
    parser.add_argument("--model", required=True, help="Model identifier")
    parser.add_argument("--task", required=True, help="Benchmark task")
    parser.add_argument("--limit", type=int, default=500, help="Number of samples")
    parser.add_argument(
        "--quantization",
        required=True,
        choices=["fp16", "int8", "int4"],
        help="Quantization level"
    )
    args = parser.parse_args()
    
    print(f"\n{'='*70}")
    print(f"QUANTIZED LLM BENCHMARK")
    print(f"Model: {args.model}")
    print(f"Task: {args.task}")
    print(f"Samples: {args.limit}")
    print(f"Quantization: {args.quantization.upper()}")
    print(f"{'='*70}\n")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model = args.model.replace("/", "_")
    run_name = f"quant_{args.quantization}__{safe_model}__{args.task}__{timestamp}"
    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    
    model, tokenizer = load_quantized_model(args.model, args.quantization)
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=1)
    
    print("[INFO] Starting energy monitoring...")
    pdu_proc = start_monitor(PDU_SCRIPT, run_name, run_dir)
    gpu_proc = start_monitor(GPU_SCRIPT, run_name, run_dir)
    
    start_time = time.time()
    
    try:
        results = lm_eval.simple_evaluate(
            model=lm,
            tasks=[args.task],
            num_fewshot=0,
            limit=args.limit,
            log_samples=False
        )
    finally:
        stop_monitor(pdu_proc)
        stop_monitor(gpu_proc)
    
    elapsed_time = time.time() - start_time
    
    pdu_json = run_dir / f"{run_name}_pdu.json"
    energy_wh = parse_pdu_energy(pdu_json) if pdu_json.exists() else None
    
    if energy_wh is None:
        print("[ERROR] Failed to get PDU energy measurement")
        return
    
    accuracy = extract_accuracy(results, args.task)
    
    print(f"\n{'='*70}")
    print(f"RESULTS")
    print(f"Time: {elapsed_time:.2f}s")
    print(f"Energy: {energy_wh:.4f} Wh")
    print(f"Accuracy: {accuracy:.2f}%" if accuracy else "Accuracy: N/A")
    print(f"{'='*70}\n")
    
    model_id = f"{args.model}@{args.quantization}"
    run_id = save_run(
        model=model_id,
        task=args.task,
        mode="llm",
        samples=args.limit,
        time_s=elapsed_time,
        energy_wh=energy_wh,
        accuracy_pct=accuracy
    )
    
    print(f"✅ Saved to database (Run ID: {run_id})")


if __name__ == "__main__":
    main()
