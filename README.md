# GenAI Energy-Accuracy Benchmark

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/)
[![CUDA 12.1](https://img.shields.io/badge/CUDA-12.1-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Framework for measuring energy consumption vs accuracy/quality tradeoffs in generative AI models (LLMs and Image Generation).

**TER Project** — I3S Lab, Université Côte d'Azur  
Supervisors: Fabrice Huet, Dino Lopez Pacheco

---

## 📊 Key Findings

- **LLMs**: Logarithmic energy-accuracy correlation (r=+0.45) — larger models cost more energy AND perform better
- **Image Generation**: No meaningful correlation (r=-0.13) — model architecture matters more than size
- **Quantization**: INT8 reduces energy ~20% with <2% accuracy loss on A6000 GPU; INT4 reduces ~35% but with higher accuracy degradation
- **Dataset**: 320+ experiments across 21 LLMs, 9 image generation models, 3 quantization levels

---

## 📁 Repository Structure
```
├── src/
│   ├── benchmarking/
│   │   ├── run_benchmark.py           # LLM + ImageGen benchmarks
│   │   └── run_benchmark_quantized.py # Quantization benchmarks
│   ├── orchestration/
│   │   ├── batch_orchestrator.py           # Batch LLM/ImageGen runner
│   │   └── batch_orchestrator_quantization.py  # Batch quantization runner
│   ├── monitoring/
│   │   ├── monitor_pdu.py   # PDU energy monitoring (SNMP)
│   │   └── monitor_gpu.py   # GPU power monitoring
│   └── analysis/
│       ├── analyze_cross_modal.py    # LLM vs ImageGen comparison
│       ├── analyze_quantization.py   # Quantization tradeoff analysis
│       ├── extract_results.py        # Export DB to CSV
│       └── show_schema.py            # Inspect database schema
├── data/
│   ├── runs.db              # Main experimental database (320+ runs)
│   └── results/             # Exported CSVs + quantization DB
├── lm-evaluation-harness/   # EleutherAI eval framework (pinned version)
├── docs/                    # Extended documentation
├── figures/                 # Generated plots
├── ENVIRONMENT.md           # Hardware specifications
└── requirements.txt         # Python dependencies
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10
- CUDA 12.1
- NVIDIA GPU with 48GB+ VRAM (tested on RTX A6000)
- Network-connected PDU with SNMP (optional, for wall-power monitoring)

### Installation
```bash
# 1. Clone repository
git clone https://github.com/YOUR_USERNAME/genai-energy-accuracy-benchmark.git
cd genai-energy-accuracy-benchmark

# 2. Create virtual environment
python3.10 -m venv venv_lmeval
source venv_lmeval/bin/activate

# 3. Install PyTorch with CUDA 12.1
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121

# 4. Install dependencies
pip install -r requirements.txt

# 5. Install lm-evaluation-harness (already included, just install)
cd lm-evaluation-harness
pip install -e .
cd ..
```

### Run a Single Benchmark
```bash
# LLM benchmark (hellaswag, 500 samples)
python src/benchmarking/run_benchmark.py \
    --model facebook/opt-125m \
    --task hellaswag \
    --limit 500 \
    --mode llm

# Image generation benchmark (CLIP score on COCO captions)
python src/benchmarking/run_benchmark.py \
    --model segmind/tiny-sd \
    --task coco_captions \
    --limit 100 \
    --mode imagegen

# Quantization benchmark (INT8)
python src/benchmarking/run_benchmark_quantized.py \
    --model facebook/opt-125m \
    --task hellaswag \
    --limit 500 \
    --quantization int8
```

### Run Batch Experiments
```bash
# All LLM models × all tasks
python src/orchestration/batch_orchestrator.py --mode llm --limit 500

# All image generation models × all tasks
python src/orchestration/batch_orchestrator.py --mode imagegen --limit 100

# Full quantization study (FP16 vs INT8 vs INT4)
python src/orchestration/batch_orchestrator_quantization.py --tasks full
```

### Analysis
```bash
# Cross-modal comparison (LLM vs ImageGen)
python src/analysis/analyze_cross_modal.py

# Quantization tradeoff analysis
python src/analysis/analyze_quantization.py

# Export results to CSV
python src/analysis/extract_results.py
```

---

## 🔬 Experimental Setup

See [ENVIRONMENT.md](ENVIRONMENT.md) for full hardware specifications.

- **Server**: Intel M50CYP2SBSTD, Ubuntu 22.04.5 LTS
- **GPU**: 2× NVIDIA RTX A6000 (48 GB VRAM each)
- **CPU**: 2× Intel Xeon Gold 6326 (32 cores, 64 threads)
- **RAM**: 251 GB DDR4-3200 ECC
- **Energy monitoring**: PDU via SNMP + GPU via nvidia-smi

---

## 📖 Citation
```bibtex
@mastersthesis{chenik2026energy,
  title     = {Measuring the Cost of Accuracy in Generative Models},
  author    = {Chenik, Anas},
  year      = {2026},
  school    = {Universit{\'e} C{\^o}te d'Azur},
  type      = {Travail d'{\'E}tude et de Recherche (TER)}
}
```

---

##  Acknowledgments

- [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) — LLM evaluation framework
- Previous PFE/internship work at I3S Lab for the energy monitoring framework

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
