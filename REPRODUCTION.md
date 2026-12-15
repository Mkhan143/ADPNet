# ADPNet reproduction guide

This package supports evaluation of recovered ADPNet checkpoints, explicit candidate training, and computation of segmentation metrics from saved prediction masks. The published numbers are references, not newly measured results.

## Historical checkpoint evaluation

Use the actual study partitions and original trained weights. The default historical attention mode preserves the supplied network, including the original DCTM tensor layout. Evaluate one image per batch as in the original test script. See RELEASE_NOTES.md for the difference between historical and spatial modes.

```bash
python scripts/inspect_checkpoint.py checkpoints/adpnet_main.pth
python test.py --images data/Kvasir/test/images --masks data/Kvasir/test/masks --checkpoint checkpoints/adpnet_main.pth --legacy-mask --attention-mode historical --device cuda:0 --save-probabilities --output runs/kvasir_eval
````

## Main suite

The manifest covers Tables 2–6. Named checkpoint paths are placeholders, and the pooled Kvasir/ClinicDB training configuration is a candidate interpretation of the paper's 90/10 protocol. Confirm these against the historical records. Full ablation rows are kept separate from the main benchmark. Reconstructed ablation models require explicit opt-in. Exact split IDs are not inferred from counts.

```bash
python reproduce.py --manifest configs/paper_experiments.json --mode check
python reproduce.py --manifest configs/paper_experiments.json --mode evaluate --jobs main --device cuda:0 --output runs/paper_eval
````

For candidate ablations add `--allow-candidate-ablation`. The runner writes measured-versus-published CSV rows. Training mode requires `--allow-unverified-training` and local backbone weights, and is not an authenticated replay. Use a separate validation partition and train.py for validation-based selection. Keep the attention mode and objective associated with each new run.

## Saved predictions

[Download the author-provided ADPNet results archive (Google Drive)](https://drive.google.com/file/d/1T0PA5XfRO3lF3i0r2EBvmnSFaP1f6NSA/view?usp=sharing). After extracting, identify the actual folders, verify image stems and dataset membership, and substitute the corresponding paths below. The evaluator accepts grayscale and equal-channel RGB masks. It requires matching stems and reports mean per-image metrics.

```bash
python scripts/evaluate_predictions.py --masks Compared_Results/GT --predictions ADPNet=Compared_Results/ADPNet --output runs/mask_eval
````

Add a separate `--predictions NAME=FOLDER` for each comparative method. The example paths are illustrative, not verified archive paths. Continuous scores are required for confidence curves; binary predictions cannot reconstruct the original ROC/PR or Dice threshold curves. Use scripts/plot_predictions.py for probability maps and scripts/qualitative.py for explicitly selected comparison images.
