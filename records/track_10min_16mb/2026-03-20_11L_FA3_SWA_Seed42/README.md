# 11L FA3 + SWA + OrthoInit (val_bpb: 1.1352)

## Results
- **val_bpb: 1.1352** (sliding window, stride=64)
- Pre-quantization BPB: 1.1463
- Model parameters: 26,829,913
- Artifact size: 15,844,594 bytes (under 16MB limit)
- Training: 7,105 steps in 600 seconds (~84ms/step)
- SWA: 7 checkpoint average during warmdown

## Run Command
```bash
NUM_LAYERS=11 BIGRAM_VOCAB_SIZE=2048 \
MUON_WD=0.04 ADAM_WD=0.04 \
MATRIX_LR=0.025 SCALAR_LR=0.025 TIED_EMBED_LR=0.035 \
MUON_MOMENTUM=0.99 MUON_MOMENTUM_WARMUP_START=0.92 \
MUON_MOMENTUM_WARMUP_STEPS=1500 WARMDOWN_ITERS=3000 \
ITERATIONS=9000 MAX_WALLCLOCK_SECONDS=600 EVAL_STRIDE=64 \
SWA_EVERY=200 SWA_ENABLED=1 MTP_NUM_HEADS=0 SEED=42 \
torchrun --nproc_per_node=8 train_gpt.py
```
