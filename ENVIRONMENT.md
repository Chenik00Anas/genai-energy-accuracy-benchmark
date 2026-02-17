# Experimental Environment

## Hardware Configuration

### Server
- **Model**: Intel M50CYP2SBSTD
- **OS**: Ubuntu 22.04.5 LTS (Jammy Jellyfish)
- **Kernel**: Linux 5.15.0-144-generic

### CPU
- **Model**: 2× Intel Xeon Gold 6326 @ 2.90 GHz
- **Cores**: 32 physical (64 threads with HT)
- **Cache**: 24 MB L3 per CPU
- **TDP**: 185W per CPU (370W total)

### Memory
- **Capacity**: 251 GB DDR4-3200 ECC
- **Bandwidth**: 204.8 GB/s aggregate

### GPU
- **Model**: 2× NVIDIA RTX A6000
- **Architecture**: Ampere (GA102)
- **VRAM**: 48 GB GDDR6 per GPU
- **Memory Bandwidth**: 768 GB/s per GPU
- **TDP**: 300W per GPU
- **CUDA**: 12.4
- **Driver**: 550.163.01
- **⚠️ Critical**: NO INT8 Tensor Cores (unlike A100/H100)

### Power Monitoring
- **PDU**: Network-connected with SNMP (192.168.10.168)
- **Sampling**: 0.5s intervals (both GPU and PDU)

## Software Environment

### Python
- **Version**: 3.10.12
- **Environment**: venv (venv_lmeval/)

### Key Dependencies
```
lm-evaluation-harness==0.4.2
transformers==4.36.2
torch==2.1.2+cu121
diffusers==0.25.0
bitsandbytes==0.41.3
```

See `requirements.txt` for complete list.

## Reproducibility Notes

1. **Hardware Dependency**: Quantization results are specific to A6000 (no INT8 cores)
2. **CUDA Version**: 12.4 required for torch 2.1.2
3. **Batch Size**: All experiments use batch=1 (production scenario)
4. **Precision**: FP16 baseline, INT8/INT4 for quantization study
5. **Random Seed**: 42 (deterministic where possible)

## Citation

If using this data, please cite the hardware environment to ensure fair comparisons.
