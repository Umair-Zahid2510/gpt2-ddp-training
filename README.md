# GPT-2 Distributed Data Parallel (DDP) Training

Distributed multi-GPU pretraining and throughput benchmarking of a 12-layer GPT-2 language model on WikiText-103 (`wikitext-103-v1`) using PyTorch `DistributedDataParallel`, `torch.compile`, FP16 automatic mixed precision, and gradient accumulation.

## Architecture & Configuration (`gpu-train.py`)
- **Model:** `GPT2LMHeadModel` (`n_layer=12`, `n_head=12`, `n_embd=768`, `n_positions=256`) compiled with `torch.compile`
- **Distributed Backend:** NCCL + `DistributedSampler` (auto-detects `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, falling back to single-GPU when run directly)
- **Optimization:** FP16 AMP (`GradScaler` + `autocast`), `AdamW` (`lr=1e-4`), `CosineAnnealingLR`, `BATCH_SIZE=8`, `GRAD_ACCUM=4`

## Run

```bash
pip install -r requirements.txt

# Single GPU
python gpu-train.py

# Multi-GPU via torchrun (e.g. 2 GPUs)
torchrun --nproc_per_node=2 gpu-train.py
```

## Files
- `gpu-train.py` — DDP training & validation script (throughput + perplexity metrics)
- `implementation.ipynb` — Exploratory notebook
- `Report.pdf` — Benchmark analysis and scaling report

## License
MIT — see [LICENSE](LICENSE).
