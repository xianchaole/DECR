# DECR

Official implementation of **Dynamic Evidential Classification with Reliable Joint Representation Learning for Unsupervised Domain Adaptation**.

DECR is designed for multi-source unsupervised domain adaptation (MS-UDA). It combines reliable joint representation learning with dynamic evidential classification to support target-domain image classification under domain shifts.

## Requirements

- Ubuntu 24.04 (tested configuration should be reported by the user; see note below)
- Python 3.10
- NVIDIA GPU and a compatible NVIDIA driver
- PyTorch and Torchvision versions specified in `requirements.txt`

For an NVIDIA RTX 5090, use a Blackwell-compatible PyTorch build. The accompanying `requirements.txt` specifies PyTorch 2.7.1 with CUDA 12.8. Install a compatible NVIDIA Linux driver separately. The software versions are a recommended configuration; a complete end-to-end run on every hardware/software combination has not been verified.

## Installation

```bash
git clone https://github.com/xianchaole/DECR.git
cd DECR

conda create -n decr python=3.10 -y
conda activate decr

python -m pip install -r requirements.txt
python -m pip check
```

## Datasets

DECR uses the following domain adaptation benchmarks:

| Dataset | Classes | Domains | Original source |
| --- | ---: | --- | --- |
| Office-31 | 31 | amazon, dslr, webcam | [Dataset website](https://www.cc.gatech.edu/~judy/domainadapt/) |
| Office-Home | 65 | Art, Clipart, Product, Real_World | [Dataset website](https://www.hemanthdv.org/officeHomeDataset.html) |
| PACS | 7 | art_painting, cartoon, photo, sketch | [Dataset website](https://www.cs.toronto.edu/~davidj/projects/pacs/) |

Download the datasets from their original sources. This repository does not redistribute the image files. Organize each dataset with its image folders and a `list/` directory containing one text file per domain:

```text
data/
├── office31/
│   ├── amazon/
│   ├── dslr/
│   ├── webcam/
│   └── list/
├── office_home/
│   ├── Art/
│   ├── Clipart/
│   ├── Product/
│   ├── Real_World/
│   └── list/
└── PACS/
    ├── art_painting/
    ├── cartoon/
    ├── photo/
    ├── sketch/
    └── list/
```

Each domain list should contain one image path (relative to the dataset directory) and its integer class label per line, separated by a space. For example:

```text
Art/class_name/image001.jpg 0
```

Use consistent class indices across domains. The current data loader looks for the directory named `list/` for all three datasets. In particular, rename PACS `image_list/` to `list/` if that is how your downloaded copy is organized.

## Running the code

Run commands from the repository root. The `--root_dir` argument is the parent directory of the dataset folder, while `--dataset` is the dataset folder name.

**Office-Home (ResNet-50):**

```bash
python demo.py --net resnet --root_dir ./data --dataset office_home --num_class 65 --source Art Clipart Product --target Real_World --gpu 0 --seed 0
```

**Office-Home (ResNet-18):**

```bash
python demo.py --net resnet18 --root_dir ./data --dataset office_home --num_class 65 --source Art Clipart Product --target Real_World --gpu 0 --seed 0
```

**Office-31 example:**

```bash
python demo.py --net resnet --root_dir ./data --dataset office31 --num_class 31 --source amazon dslr --target webcam --gpu 0 --seed 0
```

**PACS example:**

```bash
python demo.py --net resnet --root_dir ./data --dataset PACS --num_class 7 --source art_painting cartoon photo --target sketch --gpu 0 --seed 0
```

To use a different transfer task, set `--source` to the source domains and `--target` to the held-out target domain. The supported backbone values are `resnet` (ResNet-50) and `resnet18` (ResNet-18).

Run `python demo.py --help` to see all command-line options. Important options include `--batch_size`, `--lr`, `--epochs`, `--steps`, `--seed`, `--use_edl`, and `--use_mi`.

## Main code files

The following files are part of the execution path used by `demo.py`:

| File | Purpose |
|---|---|
| `demo.py` | Parses arguments, initializes the model and starts training |
| `loader/data_loader.py` | Builds source and target data loaders and image transforms |
| `loader/data_list.py` | Reads image lists and loads images |
| `loader/sampler.py` | Implements sampling utilities |
| `model/basenet.py` | Defines the ResNet-18 and ResNet-50 feature extractors |
| `model/model.py` | Defines the DECR model and its learning components |
| `utils/train_UDA.py` | Implements the domain adaptation training procedure |
| `utils/eval.py` | Provides evaluation and prediction functions |
| `utils/optimizer.py` | Configures the optimizer |
| `utils/logger.py` | Writes experiment logs and TensorBoard events |
| `utils/globalvar.py` | Stores shared runtime variables |

Other utility files in the repository are not required to be described individually to run the main training command.

## Outputs

The script creates the following directories in the repository root:

- `logs/`: text logs for each experiment.
- `runs/`: TensorBoard event files.
- `save/`: model checkpoints.

To view TensorBoard logs:

```bash
tensorboard --logdir runs
```

## Citation

If you use this code, please cite the DECR manuscript:

> Dynamic evidential classification with reliable joint representation learning for unsupervised domain adaptation.  
> Add the final author list, publication details, and DOI when they become available.

Please also acknowledge the benchmark datasets and cite their original publications:

- Office-31: Saenko et al., *Adapting Visual Category Models to New Domains*, ECCV 2010.
- Office-Home: Venkateswara et al., *Deep Hashing Network for Unsupervised Domain Adaptation*, CVPR 2017.
- PACS: Li et al., *Deeper, Broader and Artier Domain Generalization*, ICCV 2017.

## Contact

For questions or reproducibility issues, please open an issue in this repository:

https://github.com/xianchaole/DECR/issues
