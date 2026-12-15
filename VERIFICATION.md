# Local verification

Environment: Python 3.13, PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu. The supplied source was evaluated with its external pretrained loading bypassed and a randomly initialized torchvision ResNet-101 backbone solely for the equivalence check.

| Check | Result |
| --- | --- |
| Strict source state-dictionary loading | Passed |
| Full source-derived model parameter count | 61,787,915 |
| 256×256 output | 1×1×256×256 |
| Maximum absolute output difference against supplied network, identical weights and input | 0.0 |
| Historical HybridLoss difference on tested synthetic tensors | 0.0 |
| Finite loss gradients | Passed |
| Spatial mode sample-independence check in DCTM evaluation | Passed |
| Automated tests | 6/6 passed |
| Python syntax and CLI help | Passed |

Tests used synthetic inputs. Actual checkpoints, GPU training, upstream weight downloads, prediction archive access and real-data results have not been independently verified. Full historical training was not run. See RELEASE_NOTES.md for limitations.
