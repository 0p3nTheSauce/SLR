# Architecture comparison at native input (planned, 2026-12-12)

A fairer rerun of the SATNAC 2025 architecture comparison
([`../Satnac_2025`](../Satnac_2025/README.md)), held in reserve in case a thesis reviewer questions
it. That experiment fed every model the same input and tuned none of them, although:

- R3D-18 and R(2+1)D-18 were pretrained on K400 at 112 x 112 px (16 frames), and ran with
  micro-batches of 2-4, which skews BatchNorm statistics;
- S3D was pretrained at 64 frames, the Swin3D models at 32;
- tuning matters a lot: S3D went from 34.9 (SATNAC 2025) to 77.1 test top-1 on asl100 after its
  sweeps (`thesis_final/S3D_cs9lwmiy.toml`, Que_v2 job 72).

Here each model gets its pretraining input, an effective batch of 8 (a physical batch of 8 for the
112 px ResNets), and one of the two tuned thesis recipes as its starting point: `cs9lwmiy` for the
CNNs, `woitlmw6` for the transformers. The 112 px clips are resized from 256 to 128, then
centre-cropped (torchvision's K400 recipe).

## `probe/`: timing probe

Two epochs of each model on asl100, to measure the real time per epoch and peak memory before
sizing the per-architecture sweeps. Submitted as group `archcmp-probe`, e.g.

    que2 submit base train model=S3D split=asl100 seed=42 \
      config=src/configfiles/ArchComparison/probe/S3D.toml --group archcmp-probe

The configs were generated from the two recipe files, so they differ from them only in
`[training]` and the input size. S3D at 64 frames uses a physical batch of 4: extrapolating
`src/results/all_benchmark.json` (7.6 GB at 32 frames, batch 8), batch 8 would need ~15 GB, so
the BatchNorm caveat above still applies to it.
