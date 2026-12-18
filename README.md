# DECR

Dynamic evidential classification with reliable joint representation learning for unsupervised domain adaptation.

## Overview

DECR addresses multi-source unsupervised domain adaptation for image classification using labeled source domains and an unlabeled target domain. It combines reliable joint representation learning (RJRL) and dynamic evidential classification (DEC) to address domain discrepancies and prediction uncertainty. The study considers ResNet-50 and ResNet-18 backbones.

## Environment

Recommended reproduction environment:

- Ubuntu 24.04 LTS
- Python 3.10
- NVIDIA GeForce RTX 5090
- NVIDIA Linux driver 570.86.16 or newer compatible version, with Blackwell-compatible open kernel modules
- CUDA 12.8-enabled PyTorch

Python package versions are listed in `requirements.txt`. The previously reported environment used PyTorch 2.1.0+cu121 and CUDA 12.1; these builds are not recommended for native RTX 5090 execution. The supplied dependency file instead proposes a Blackwell-compatible build. Full training validation and source-level dependency auditing of this proposed environment remain pending.

Official references: [NVIDIA driver support](https://download.nvidia.com/XFree86/Linux-x86_64/570.86.16/README/supportedchips.html), [PyTorch versions](https://pytorch.org/get-started/previous-versions/).

## Installation

With Conda installed, run:

```bash
git clone https://github.com/xianchaole/DECR.git
cd DECR
conda create -n decr python=3.10 -y
conda activate decr
python -m pip install -r requirements.txt
python -m pip check
```

Install the NVIDIA driver separately. The PyTorch wheels provide CUDA runtime libraries; a separate toolkit is generally unnecessary unless compiling CUDA extensions.

## Dataset preparation

| Dataset | Domains | Classes |
| --- | --- | ---: |
| Office-31 | amazon, dslr, webcam | 31 |
| Office-Home | Art, Clipart, Product, Real_World | 65 |
| PACS | art_painting, cartoon, photo, sketch | 7 |

Obtain the datasets from their original providers:

- [Office-31](https://www.cc.gatech.edu/~judy/domainadapt/)
- [Office-Home](https://www.hemanthdv.org/officeHomeDataset.html)
- [PACS](https://www.cs.toronto.edu/~davidj/projects/pacs/)

Extract the images into the corresponding domain directories. Follow the original dataset usage terms. Preserve the existing image-list path and label conventions and ensure that referenced images can be located on the local machine.

## Project structure

Relevant portion of the supplied directory layout:

```text
DECR/
├── README.md
├── requirements.txt
├── demo.py
├── loader/
└── data/
    ├── office31/
    │   ├── amazon/
    │   ├── dslr/
    │   ├── webcam/
    │   └── list/
    │       ├── amazon.txt
    │       ├── dslr.txt
    │       └── webcam.txt
    ├── office_home/
    │   ├── Art/
    │   ├── Clipart/
    │   ├── Product/
    │   ├── Real_World/
    │   └── list/
    │       ├── Art.txt
    │       ├── Clipart.txt
    │       ├── Product.txt
    │       └── Real_World.txt
    └── PACS/
        ├── art_painting/
        ├── cartoon/
        ├── photo/
        ├── sketch/
        └── image_list/
            ├── art_painting.txt
            ├── cartoon.txt
            ├── photo.txt
            └── sketch.txt
```

`demo.py` is the training entry point. `loader/` contains data-loading components. Domain-specific text files identify samples. Linux paths are case-sensitive.

## Usage

Run from the repository root. Office-Home example: Art, Clipart and Product to Real_World.

```bash
python demo.py --net resnet --dataset /home/apple/data/OfficeHome --num_class 65 --source Art Clipart Product --target Real_World --gpu 0 --seed 0
```

Replace the dataset path with your actual local path, such as `./data/office_home`.

| Argument | Description |
| --- | --- |
| `--net` | Network selection |
| `--dataset` | Dataset root |
| `--num_class` | Number of categories |
| `--source` | Space-separated source domains |
| `--target` | Target domain |
| `--gpu` | GPU index |
| `--seed` | Random seed |

Additional examples following the supplied argument convention (confirm domain identifiers against the loader):

```bash
# Office-31
python demo.py --net resnet --dataset ./data/office31 --num_class 31 --source amazon dslr --target webcam --gpu 0 --seed 0

# PACS
python demo.py --net resnet --dataset ./data/PACS --num_class 7 --source art_painting cartoon photo --target sketch --gpu 0 --seed 0
```

Inspect available options with `python demo.py --help`. For ResNet-18 and ResNet-50, use the backbone configuration implemented in the source code; the exact switching option has not been confirmed.

## Methodology and reproduction

1. Prepare source and target images and their image lists.
2. Select a target domain and use the remaining domains as labeled sources.
3. Extract representations using the selected ResNet backbone.
4. Apply RJRL and DEC according to the accompanying manuscript.
5. Train using source labels and unlabeled target samples.
6. Evaluate target-domain classification accuracy using target labels for evaluation only.
7. Repeat for the remaining target domains and backbone configurations.

Use the preprocessing, hyperparameters, training schedule and evaluation protocol specified in the manuscript and implementation. Seed 0 is an example; record the actual seeds and software environment for each run.

## Citation

If you use this implementation, please cite the accompanying manuscript, *Dynamic evidential classification with reliable joint representation learning for unsupervised domain adaptation*. Use the final bibliographic details and DOI when available.

Code repository: https://github.com/xianchaole/DECR

## License and contributions

Consult the repository license, if provided, for applicable permissions. Datasets remain subject to their original terms. Questions and reproducibility reports may be submitted through the repository Issues page.
