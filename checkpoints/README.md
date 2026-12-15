# Checkpoints

Trained historical ADPNet checkpoints are not included. `python scripts/download_weights.py` downloads torchvision ResNet-101 ImageNet V1 weights (not an ADPNet segmentation model). Supply the original backbone file if available and authenticate the trained checkpoint using the original training records. Use `python scripts/inspect_checkpoint.py PATH` to check key/shape compatibility. Compatibility alone does not authenticate the published results or determine the Transformer attention mode.
