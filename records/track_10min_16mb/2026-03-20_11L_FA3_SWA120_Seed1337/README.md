# 11L FA3 + SWA/120 (val_bpb: 1.1328)

## Results
- **val_bpb: 1.1328** (sliding window, stride=64)
- Pre-quantization BPB: 1.1449
- Model parameters: 26,829,913
- Artifact size: 15,916,771 bytes (under 16MB limit)
- Training: 7,105 steps in 600 seconds (~84ms/step)
- SWA: 13 checkpoint average during warmdown (every 120 steps)

## Key Innovation: SWA Frequency Tuning
Standard SWA uses every 200 steps (~7 checkpoints). We found that **SWA every 120 steps** (~13 checkpoints)
gives better weight averaging during warmdown, improving BPB by ~0.001 without any size increase.

## Run Command
```bash
NUM_LAYERS=11 BIGRAM_VOCAB_SIZE=2048 \
MUON_WD=0.04 ADAM_WD=0.04 \
MATRIX_LR=0.025 SCALAR_LR=0.025 TIED_EMBED_LR=0.035 \
MUON_MOMENTUM=0.99 MUON_MOMENTUM_WARMUP_START=0.92 \
MUON_MOMENTUM_WARMUP_STEPS=1500 WARMDOWN_ITERS=3000 \
ITERATIONS=9000 MAX_WALLCLOCK_SECONDS=600 EVAL_STRIDE=64 \
SWA_EVERY=120 SWA_ENABLED=1 MTP_NUM_HEADS=0 SEED=1337 \
WARMUP_STEPS=30 VAL_LOSS_EVERY=2000 \
torchrun --nproc_per_node=8 train_gpt.py
```
