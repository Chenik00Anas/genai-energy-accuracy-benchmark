#!/usr/bin/env python3
"""
Quantization Study Orchestrator

Tests models at multiple precision levels (FP16, INT8, INT4) to analyze
energy-accuracy tradeoffs from quantization.

Usage:
    python batch_orchestrator_quantization.py --limit 500
    python batch_orchestrator_quantization.py --test
"""
import argparse
import subprocess
import sys
from pathlib import Path

# Get absolute paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
QUANT_SCRIPT = PROJECT_ROOT / "src/benchmarking/run_benchmark_quantized.py"

# Representative models spanning the parameter range
QUANT_MODELS = [
    "facebook/opt-350m",
    "EleutherAI/pythia-1.4b",
    "facebook/opt-2.7b",
    "facebook/opt-6.7b",
    "EleutherAI/pythia-12b",
]

QUANTIZATION_LEVELS = ["fp16", "int8", "int4"]
QUANT_TASKS_QUICK = ["hellaswag", "sst2"]
QUANT_TASKS_FULL = ["hellaswag", "boolq", "piqa", "gsm8k", "rte", "sst2"]


def run_quant_benchmark(model, task, limit, quant_level):
    """Execute a single quantization benchmark."""
    print(f"\n{'='*70}")
    print(f"[QUANT] {quant_level.upper()}: {model} | {task} | {limit} samples")
    print(f"{'='*70}")
    
    cmd = [
        "python", str(QUANT_SCRIPT),
        "--model", model,
        "--task", task,
        "--limit", str(limit),
        "--quantization", quant_level
    ]
    
    try:
        subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)
        print(f"✅ Completed: {model} | {task} | {quant_level}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed: {model} | {task} | {quant_level} (error: {e})")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Quantization study benchmark runner"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=500,
        help="Number of samples per task (default: 500)"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Test mode: minimal subset"
    )
    parser.add_argument(
        "--tasks",
        choices=["quick", "full"],
        default="quick",
        help="Task set: quick (2 tasks) or full (6 tasks)"
    )
    args = parser.parse_args()
    
    models = QUANT_MODELS
    tasks = QUANT_TASKS_QUICK if args.tasks == "quick" else QUANT_TASKS_FULL
    limit = args.limit
    quant_levels = QUANTIZATION_LEVELS
    
    if args.test:
        models = [QUANT_MODELS[0]]
        tasks = ["hellaswag"]
        limit = 50
        quant_levels = ["int8"]
    
    total = len(models) * len(tasks) * len(quant_levels)
    
    print(f"\n{'='*70}")
    print(f"QUANTIZATION STUDY")
    print(f"Models: {len(models)}")
    print(f"Tasks: {len(tasks)}")
    print(f"Quantization levels: {len(quant_levels)}")
    print(f"Total runs: {total}")
    print(f"{'='*70}\n")
    
    completed = 0
    failed = 0
    
    for model in models:
        for task in tasks:
            for quant_level in quant_levels:
                if run_quant_benchmark(model, task, limit, quant_level):
                    completed += 1
                else:
                    failed += 1
                
                print(f"\nProgress: {completed + failed}/{total} "
                      f"({completed} ✅, {failed} ❌)")
    
    print(f"\n{'='*70}")
    print(f"QUANTIZATION STUDY COMPLETE")
    print(f"Completed: {completed}/{total}")
    print(f"{'='*70}")
    
    sys.exit(1 if failed > 0 else 0)


if __name__ == "__main__":
    main()
