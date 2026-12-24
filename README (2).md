# DECR: Dynamic Evidential Classification with Reliable Joint Representation Learning for Unsupervised Multi-Source Domain Adaptation

Official implementation of **Dynamic Evidential Classification with Reliable Joint Representation Learning for Unsupervised Multi-Source Domain Adaptation**.

DECR is designed for multi-source unsupervised domain adaptation (MS-UDA). It combines reliable joint representation learning with dynamic evidential classification to support target-domain image classification under domain shifts.

## Requirements

- Ubuntu 24.04 (recommended environment; not independently verified)
- Python 3.10
- NVIDIA GPU and a compatible NVIDIA driver
- PyTorch and Torchvision versions specified in `requirements.txt`

For an NVIDIA RTX 5090, use a Blackwell-compatible PyTorch build. The accompanying `requirements.txt` specifies PyTorch 2.7.1 with CUDA 12.8. Install a compatible NVIDIA Linux driver separately. 

## Installation

```bash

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
python demo.py --net resnet  --dataset office_home --num_class 65 --source Art Clipart Product --target Real_World --gpu 0 --seed 0
```

**Office-Home (ResNet-18):**

```bash
python demo.py --net resnet18 --dataset office_home --num_class 65 --source Art Clipart Product --target Real_World --gpu 0 --seed 0
```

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

Additional utilities include `utils/extract_features.py` (feature extraction) and `utils/lr_schedule.py` (learning-rate scheduling).

## Dataset preparation details

The archive contains a placeholder file `data/office_home`, not the Office-Home images. Remove that placeholder before creating a directory with the same name. Download and extract the datasets separately. Create one list file per domain, using exactly the domain names supplied on the command line (including capitalization). For Office-Home, these are `Art.txt`, `Clipart.txt`, `Product.txt`, and `Real_World.txt`. Each list must use the same zero-based class mapping across domains. Target labels in the lists are needed for evaluation; target adaptation uses predicted pseudo-labels.

## Usage and experimental configuration

Use `python demo.py --help` to inspect available arguments. The following commands illustrate additional benchmark tasks (adjust domain folder and list names to match the downloaded data):

```bash
python demo.py --root_dir ./data --dataset office31 --num_class 31 --source amazon dslr --target webcam --net resnet --gpu 0 --seed 0
python demo.py --root_dir ./data --dataset PACS --num_class 7 --source art_painting cartoon photo --target sketch --net resnet --gpu 0 --seed 0
```

For other transfer tasks, select one target domain and use the remaining domains as sources. Set `--num_class` explicitly for each dataset. The `resnet` option selects ResNet-50 and `resnet18` selects ResNet-18. Pretrained torchvision weights may require internet access on the first run.

The script defaults to a batch size of 16, learning rate of 0.005, 50,000 maximum training steps, 200 maximum epochs, a 2,000-step pretraining period, and pseudo-label updates and evaluation every 1,000 steps. These are code defaults, not a guarantee that they match every experiment in the manuscript. Use the actual experimental settings and seeds for reproduction. The `--use_edl` and `--use_mi` options enable or disable the respective loss components. The main training routine performs evaluation and saves improved checkpoints; no separate evaluation command is required for this workflow.

## Methodology

1. Load labeled source images and target images and apply resizing, cropping and normalization.
2. Extract features with a pretrained ResNet backbone and a bottleneck layer.
3. Generate dynamic classifier parameters using a hypernetwork and compute evidential predictions and uncertainty when evidential learning is enabled.
4. Refresh target pseudo-labels periodically and select reliable target samples using uncertainty (the training code passes a threshold of 0.5).
5. Combine classification and mutual-information-based representation learning during adaptation when enabled.
6. Evaluate target classification accuracy and record logs and model checkpoints.

## License and contributions

No explicit LICENSE file is included in this archive. Contact the authors for reuse permissions. Dataset access and reuse are governed by their respective providers. Questions, bug reports and proposed improvements may be submitted through the GitHub issue tracker.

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

> Dynamic evidential classification with reliable joint representation learning for unsupervised multi-source domain adaptation.  
> Ping Li, Chaole Xian, and Fei Wan. Manuscript submitted to PeerJ Computer Science. Publication details are not yet available.

Please also acknowledge the benchmark datasets and cite their original publications:

- Office-31: Saenko et al., *Adapting Visual Category Models to New Domains*, ECCV 2010.
- Office-Home: Venkateswara et al., *Deep Hashing Network for Unsupervised Domain Adaptation*, CVPR 2017.
- PACS: Li et al., *Deeper, Broader and Artier Domain Generalization*, ICCV 2017.

## Contact

For questions or reproducibility issues, please open an issue in this repository:

https://github.com/xianchaole/DECR/issues
