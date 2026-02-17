#!/usr/bin/env python3
"""
Batch Orchestrator for LLM and Image Generation Benchmarks

Runs energy benchmarking experiments across multiple models and tasks.
Supports both language models and image generation systems.

Usage:
    python batch_orchestrator.py --mode llm --limit 500
    python batch_orchestrator.py --mode imagegen --limit 100
    python batch_orchestrator.py --mode both --limit 200
"""
import argparse
import subprocess
import sys
from pathlib import Path

# Get absolute paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
BENCHMARK_SCRIPT = PROJECT_ROOT / "src/benchmarking/run_benchmark.py"

# Language models across three architectural families
LLM_MODELS = [
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-410m",
    "EleutherAI/pythia-1b",
    "EleutherAI/pythia-1.4b",
    "EleutherAI/pythia-2.8b",
    "EleutherAI/pythia-6.9b",
    "EleutherAI/pythia-12b",
    "facebook/opt-125m",
    "facebook/opt-350m",
    "facebook/opt-1.3b",
    "facebook/opt-2.7b",
    "facebook/opt-6.7b",
    "facebook/opt-13b",
    "cerebras/Cerebras-GPT-111M",
    "cerebras/Cerebras-GPT-256M",
    "cerebras/Cerebras-GPT-590M",
    "cerebras/Cerebras-GPT-1.3B",
    "cerebras/Cerebras-GPT-2.7B",
    "cerebras/Cerebras-GPT-6.7B",
    "cerebras/Cerebras-GPT-13B",
]

LLM_TASKS = ["hellaswag", "boolq", "piqa", "gsm8k", "rte", "sst2"]

# Image generation models across multiple optimization strategies
IMAGEGEN_MODELS = [
    "segmind/tiny-sd",
    "segmind/small-sd",
    "nota-ai/bk-sdm-small",
    "nota-ai/bk-sdm-base",
    "CompVis/stable-diffusion-v1-4",
    "runwayml/stable-diffusion-v1-5",
    "prompthero/openjourney",
    "wavymulder/Analog-Diffusion",
    "Lykon/DreamShaper",
    "hakurei/waifu-diffusion",
    "segmind/SSD-1B",
    "SimianLuo/LCM_Dreamshaper_v7",
    "stabilityai/sd-turbo",
]

IMAGEGEN_TASKS = ["coco_captions", "parti_prompts", "drawbench"]


def run_benchmark(model, task, limit, mode):
    """Execute a single benchmark run."""
    print(f"\n{'='*70}")
    print(f"[{mode.upper()}] Running: {model} | {task} | {limit} samples")
    print(f"{'='*70}")
    
    cmd = [
        "python", str(BENCHMARK_SCRIPT),
        "--model", model,
        "--task", task,
        "--limit", str(limit),
        "--mode", mode
    ]
    
    try:
        subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)
        print(f"✅ Completed: {model} | {task}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed: {model} | {task} (error: {e})")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Batch benchmark runner for energy-accuracy analysis"
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["llm", "imagegen", "both"],
        help="Benchmark mode: llm, imagegen, or both"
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
        help="Test mode: run minimal subset"
    )
    args = parser.parse_args()
    
    modes_to_run = ["llm", "imagegen"] if args.mode == "both" else [args.mode]
    
    total_completed = 0
    total_failed = 0
    
    for mode in modes_to_run:
        if mode == "llm":
            models = LLM_MODELS
            tasks = LLM_TASKS
            limit = args.limit if not args.test else 10
        else:
            models = IMAGEGEN_MODELS
            tasks = IMAGEGEN_TASKS
            limit = min(args.limit, 200) if not args.test else 10
        
        if args.test:
            models = models[:3]
            tasks = tasks[:1]
        
        print(f"\n{'='*70}")
        print(f"MODE: {mode.upper()}")
        print(f"BATCH RUN: {len(models)} models × {len(tasks)} tasks")
        print(f"Samples per run: {limit}")
        print(f"{'='*70}\n")
        
        completed = 0
        failed = 0
        
        for model in models:
            for task in tasks:
                if run_benchmark(model, task, limit, mode):
                    completed += 1
                else:
                    failed += 1
                
                print(f"\nProgress: {completed + failed}/{len(models)*len(tasks)} "
                      f"({completed} ✅, {failed} ❌)")
        
        total_completed += completed
        total_failed += failed
        
        print(f"\n{'='*70}")
        print(f"[{mode.upper()}] COMPLETE: {completed}/{len(models)*len(tasks)}")
        print(f"{'='*70}\n")
    
    print(f"\n{'='*70}")
    print(f"ALL MODES COMPLETE")
    print(f"Completed: {total_completed} ✅ | Failed: {total_failed} ❌")
    print(f"{'='*70}")
    
    sys.exit(1 if total_failed > 0 else 0)


if __name__ == "__main__":
    main()
