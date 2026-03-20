# 11L MTP + FA3 + SWA + OrthoInit (val_bpb: 1.1435)

## Results
- **val_bpb: 1.1435** (sliding window, stride=64)
- Pre-quantization BPB: 1.1541
- Model parameters: 27,354,201 (26,829,913 exported, 524,288 MTP excluded)
- Artifact size: 15,796,472 bytes (under 16MB limit)
- Training: 7,012 steps in 600 seconds (~85ms/step)
- SWA: 8 checkpoint average during warmdown

## Architecture
- 11 transformer layers, 512-dim, 8 heads (4 KV heads via GQA)
- 3x MLP expansion (1536 hidden), relu-squared activation
- U-Net skip connections (encoder=5, decoder=6)
- SmearGate + BigramHash (2048 buckets, dim=128)
- Tied embeddings, logit softcap=30.0
- NTK-aware RoPE (auto-scales for seq_len > train_seq_len=1024)

## Training
- MTP auxiliary loss: 1 head, weight=0.2 (excluded from export — free regularizer)
- FlashAttention 3 (Hopper-optimized kernels)
- Muon optimizer: lr=0.025, momentum=0.99 (warmup from 0.92 over 1500 steps)
- AdamW for embeddings/scalars: lr=0.035/0.025
- Weight decay: 0.04 (both Muon and AdamW)
- Warmdown: 3000 iterations, grad clip 0.3
- SWA every 200 steps during warmdown (scale < 0.5)
- OrthoInit + muP-scaled output projections

## Quantization
- Int6 per-row quantization on MLP + attention weights
- Int8 for embeddings
- zstd level 22 compression

## Run Command
```bash
NUM_LAYERS=11 BIGRAM_VOCAB_SIZE=2048 \
MUON_WD=0.04 ADAM_WD=0.04 \
MATRIX_LR=0.025 SCALAR_LR=0.025 TIED_EMBED_LR=0.035 \
MUON_MOMENTUM=0.99 MUON_MOMENTUM_WARMUP_START=0.92 \
MUON_MOMENTUM_WARMUP_STEPS=1500 WARMDOWN_ITERS=3000 \
ITERATIONS=9000 MAX_WALLCLOCK_SECONDS=600 EVAL_STRIDE=64 \
SWA_EVERY=200 SWA_ENABLED=1 \
torchrun --nproc_per_node=8 train_gpt.py
```
