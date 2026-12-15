# ADPNet: Attention-Driven Dual-Path Network for Automated Polyp Segmentation in Colonoscopy

<p align="center"><strong>Image and Vision Computing · Volume 162 · Article 105648 · 2025</strong></p>

<p align="center">
  <a href="https://github.com/Mkhan143">Mukhtiar Khan</a><sup>1</sup>,
  Inam Ullah<sup>2,*</sup>, Nadeem Khan<sup>3</sup>,
  Sumaira Hussain<sup>2</sup>, Muhammad Ilyas Khattak<sup>4</sup>
</p>

<p align="center">
  <sup>1</sup> Taiwan International Graduate Program in Artificial Intelligence of Things, Academia Sinica and National Taiwan University, Taiwan<br>
  <sup>2</sup> School of Computer Science and Technology, Shandong Jianzhu University, China<br>
  <sup>3</sup> School of Mathematics and Statistics, Central South University, China<br>
  <sup>4</sup> School of Control Science and Engineering, Shandong University, China<br>
  <sup>*</sup> Corresponding author
</p>

<p align="center">
  <a href="https://doi.org/10.1016/j.imavis.2025.105648">Paper</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#datasets">Datasets</a> ·
  <a href="#experimental-protocols">Splits</a> ·
  <a href="#performance">Results</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#citation">BibTeX</a>
</p>

> **Publication:** Available online 14 July 2025; published in Image and Vision Computing, volume 162 (October 2025), article 105648.
>
> **Release status:** The paper is published. The authors' implementation, checkpoints, and exact split manifests are pending upload. The instructions below describe the published experimental settings and the planned release workflow.

## Overview

ADPNet is a hybrid convolutional–transformer encoder–decoder designed for binary polyp segmentation in individual colonoscopy images. Its two parallel bridge modules capture multiscale context and long-range dependencies. A progressive decoder integrates encoder features through gated attention and residual refinement. The study evaluates performance on five public polyp segmentation benchmarks, including three unseen test datasets.

### Contributions

- A dual-path bridge combines atrous self-attention with convolutional–transformer feature processing.
- A progressive decoder uses PixelShuffle, gated attention, and residual blocks to refine spatial details.
- A boundary-sensitive objective combines weighted focal and weighted IoU losses.
- Evaluation covers in-domain segmentation, unseen-dataset generalization, cross-dataset transfer and component ablation.

## Architecture

```mermaid
flowchart TD
    A[RGB colonoscopy image] --> B[ResNet-101 encoder]
    B --> C[ASAPM]
    B --> D[DCTM]
    C --> E[Concatenate bridge features]
    D --> E
    E --> F[Progressive decoder]
    B -->|Multilevel skip features| F
    F --> G[1 × 1 convolution and sigmoid]
    G --> H[Polyp probability map]
```

Conceptual summary based on Figure 1 and Section 3 of the paper. See the published article for the full architecture and module diagrams (Figures 1–4).

| Component | Function |
| --- | --- |
| ResNet-101 | Extracts hierarchical image representations. |
| Atrous Self-Attention Pyramid Module (ASAPM) | Fuses atrous convolutions at dilation rates 1, 3 and 6 with global pooling and self-attention. |
| Dilated Convolution-Transformer Module (DCTM) | Combines channel projection, a 3 × 3 dilated convolution (rate 2), and two transformer encoder layers with eight attention heads. |
| Progressive decoder | PixelShuffle (factor 2), skip-feature concatenation, gated attention and two residual blocks refine features at each stage. |
| Segmentation head | A 1 × 1 convolution and sigmoid produce pixelwise polyp probabilities. |

The two bridge outputs are concatenated before decoding. The published loss (Equation 10) averages weighted focal and weighted IoU losses. Pixel importance is derived from local ground-truth differences over a 31 × 31 neighborhood.

## Datasets

### Data access

The paper provides the following two dataset archive links in Section 5.1, footnotes 1 and 2:

- [Dataset archive 1 (Google Drive)](https://drive.google.com/file/d/1YiGHLw4iTvKdvbT6MgwO9zcCv8zJ_Bnb)
- [Dataset archive 2 (Google Drive)](https://drive.google.com/file/d/1Y2z7FD5p5y31vkZwQQomXFRB0HutHyao)

These are links transcribed from the published paper; current download permissions and archive contents have not been independently tested.

Additional provider/reference links:

| Dataset | Access / reference |
| --- | --- |
| Kvasir-SEG | [Official Simula dataset](https://datasets.simula.no/kvasir-seg/) |
| CVC-ClinicDB (CVC-612) | [Grand Challenge dataset](https://polyp.grand-challenge.org/CVCClinicDB/) |
| CVC-ColonDB | [PraNet benchmark distribution](https://github.com/DengPingFan/PraNet) |
| ETIS-Larib | [PraNet benchmark distribution](https://github.com/DengPingFan/PraNet) |
| CVC-T (60-image test subset) | [EndoScene reference](https://doi.org/10.1155/2017/4037190) · [PraNet benchmark distribution](https://github.com/DengPingFan/PraNet) |

PraNet provides a reference benchmark distribution; exact ADPNet file assignments have not yet been checked against those archives. Please comply with the respective providers' access, citation, and usage terms. Raw clinical images are not redistributed here.

## Experimental protocols

### Main benchmark splits

The following counts are transcribed from Table 1 of the publication. A dash means that the dataset was not used for training in the main evaluation protocol.

| Dataset | Training images | Test images | Total |
| --- | ---: | ---: | ---: |
| Kvasir-SEG | 900 | 100 | 1,000 |
| CVC-ClinicDB | 550 | 62 | 612 |
| CVC-ColonDB | — | 380 | 380 |
| ETIS-Larib | — | 196 | 196 |
| CVC-T | — | 60 | 60 |
| **Total** | **1,450** | **798** | **2,248** |

Sections 5.3–5.6 follow the PraNet-style approximately 90/10 image-level partition for Kvasir-SEG and CVC-ClinicDB, using CVC-ColonDB, ETIS-Larib and CVC-T for unseen-dataset evaluation. The test sets must not be used for training or model selection. Exact image identifiers, seed values, separate validation assignments and patient-level separation are not specified sufficiently in the paper to reconstruct the precise splits. The split counts alone do not establish patient-disjointness.

### Additional cross-dataset experiments

| Training source | Held-out target |
| --- | --- |
| CVC-ColonDB | CVC-ClinicDB |
| CVC-ColonDB + ETIS-Larib | CVC-ClinicDB |

These are distinct transfer configurations reported in Table 5. Training and evaluation use different named datasets; exact file manifests for these experiments are pending release. PolypGen and SUN are discussed as future evaluation directions, not as completed ADPNet benchmarks.

## Training configuration

Published settings from Section 5.2:

| Setting | Value |
| --- | --- |
| Framework | PyTorch (version not specified) |
| GPU | NVIDIA TITAN RTX |
| NVIDIA driver | 560.35.03 |
| System-reported CUDA | 12.6 |
| Image and mask resolution | 256 × 256 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Batch size | 16 |
| Maximum epochs | 128 |
| Loss | Weighted focal + weighted IoU (equal averaging) |
| Focal alpha | 0.5 |
| Pixel-weight lambda | 0.4 |
| Focal gamma | 2 |

Reported augmentation operations: cropping, flipping, dropout, random rotation and contrast modification. Exact augmentation probabilities, preprocessing normalization, checkpoint initialization and learning-rate schedule will be verified from the implementation. The system CUDA version does not necessarily equal the CUDA runtime used by PyTorch.

## Performance

The following are published ADPNet values, retaining the precision reported in Tables 2–6. They have not been recomputed from predictions here. All metrics are fractions and higher is better.

### In-domain and unseen-dataset evaluation

| Dataset | Evaluation | mDice ↑ | mIoU ↑ | Recall ↑ | Precision ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| Kvasir-SEG | In-domain (Table 3) | 0.92 | 0.87 | 0.95 | 0.92 |
| CVC-ClinicDB | In-domain (Table 2) | 0.94 | 0.89 | 0.95 | 0.96 |
| CVC-ColonDB | Unseen (Table 4) | 0.79 | 0.72 | 0.83 | 0.82 |
| ETIS-Larib | Unseen (Table 4) | 0.76† | 0.67 | 0.85 | 0.72 |
| CVC-T | Unseen (Table 4) | 0.90 | 0.83 | 0.96 | 0.86 |

† Table 4 reports ETIS-Larib mDice of 0.76, whereas Section 5.6 and Table 6 report 0.77. Both values are retained in their published contexts pending verification against the experimental records. ADPNet does not lead every metric; consult the paper for full baseline comparisons.

### Cross-dataset transfer (Table 5)

| Training | Testing | mDice ↑ | mIoU ↑ | Recall ↑ | Precision ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| CVC-ColonDB | CVC-ClinicDB | 0.82 | 0.74 | 0.84 | 0.87 |
| CVC-ColonDB + ETIS-Larib | CVC-ClinicDB | 0.77 | 0.69 | 0.77 | 0.85 |

### Component ablation (Table 6)

Each cell reports mDice / mIoU.

| Dataset | Baseline | w/o ASAPM | w/o DCTM | Full ADPNet |
| --- | --- | --- | --- | --- |
| Kvasir-SEG | 0.90 / 0.85 | 0.90 / 0.85 | 0.91 / 0.86 | **0.92 / 0.87** |
| CVC-ClinicDB | 0.90 / 0.84 | 0.92 / 0.87 | 0.92 / 0.86 | **0.94 / 0.89** |
| CVC-ColonDB | 0.71 / 0.64 | 0.75 / 0.67 | 0.73 / 0.66 | **0.79 / 0.72** |
| ETIS-Larib | 0.65 / 0.59 | 0.68 / 0.59 | 0.68 / 0.59 | **0.77 / 0.67** |

The baseline substitutes both bridge modules with simpler convolutions. The ablations examine each module individually. The published discussion identifies domain shift, very small polyps, bubbles and lack of temporal information as remaining limitations. Parameter counts, FLOPs and measured inference latency are not specified here because the article does not provide a corresponding quantitative benchmark.

## Requirements

Preliminary environment guide (not a tested dependency lockfile):

| Component | Purpose |
| --- | --- |
| Python 3 | Runtime |
| PyTorch | Model implementation and training |
| torchvision | ResNet and image transforms, subject to code verification |
| NumPy | Numerical arrays |
| Pillow or OpenCV | Image and mask loading |
| Matplotlib | Visualization |
| CUDA-compatible PyTorch | Recommended for GPU training |

Exact versions and hardware requirements will be established from the provided code. The TITAN RTX is the reported training device, not a minimum requirement.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Mkhan143/ADPNet.git
cd ADPNet
```

### 2. Prepare an isolated Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

On Windows, use the corresponding activation script. See the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) for compatible accelerator builds.

### 3. Install dependencies once code is released

```bash
python -m pip install -r requirements.txt
```

This last command is a planned release instruction. The requirements file, executable scripts and weights are not yet available as part of this documentation release.

## Getting started

1. Download the benchmark images and corresponding segmentation masks from the source links above.
2. Prepare the train/test partitions for the desired experiment and keep the held-out test sets separate.
3. Resize images and masks to 256 × 256; use label-preserving interpolation for masks and synchronized geometric augmentation during training.
4. Initialize the ResNet-101 encoder, parallel ASAPM and DCTM bridge, and gated decoder.
5. Train using the reported Adam and weighted focal–IoU configuration.
6. Load a trained checkpoint and obtain a sigmoid probability map for each input image.
7. Generate masks using the verified evaluation threshold and calculate mDice, mIoU, recall and precision against the reference masks.

This is a conceptual workflow, not a runnable inference API. Exact paths, commands, checkpoint formats and thresholds will be added after the implementation is supplied. ADPNet is intended for research, not clinical diagnosis.

## Code and model availability

- [x] Published paper and citation
- [x] Architecture overview and methodological documentation
- [x] Dataset source links and published split counts
- [x] Reported benchmark and ablation results
- [ ] Source implementation and tested dependency manifest
- [ ] Exact dataset split manifests
- [ ] Training and evaluation scripts
- [ ] Model checkpoints, subject to availability
- [ ] Runnable inference examples

## Acknowledgements

We thank the developers and researchers behind ResNet, DeepLab, the Transformer architecture, [PraNet](https://github.com/DengPingFan/PraNet), [TransUNet](https://github.com/Beckschen/TransUNet), and [PyTorch](https://pytorch.org/) for their contributions to medical image analysis and deep learning. We acknowledge the dataset creators, clinicians and annotators responsible for Kvasir-SEG, CVC-ClinicDB, CVC-ColonDB, ETIS-Larib and CVC-T. The paper cites DeepLab-related work as inspiration for ASAPM and the PraNet protocol for benchmark evaluation; acknowledgements do not imply reuse of every listed project's source code.

## License

The software license will be specified with the implementation. Dataset usage terms and publisher copyright apply independently. The publisher's PDF and figures are not redistributed here.

## Citation

```bibtex
@article{khan2025adpnet,
  author  = {Khan, Mukhtiar and Ullah, Inam and Khan, Nadeem and Hussain, Sumaira and Khattak, Muhammad Ilyas},
  title   = {{ADPNet}: Attention-Driven Dual-Path Network for automated polyp segmentation in colonoscopy},
  journal = {Image and Vision Computing},
  volume  = {162},
  pages   = {105648},
  year    = {2025},
  doi     = {10.1016/j.imavis.2025.105648}
}
```

## Contact

For research questions and release-related inquiries, please use the repository's [Issues](https://github.com/Mkhan143/ADPNet/issues) section.
