# DECR: Dynamic Evidential Classification with Reliable Joint Representation Learning

Research implementation accompanying the manuscript **Dynamic evidential classification with reliable joint representation learning for unsupervised domain adaptation**.

## 1. Overview

DECR is a multi-source unsupervised domain adaptation (MS-UDA) method for image classification. Given multiple labeled source domains and an unlabeled target domain, the method aims to improve classification in the target domain despite differences in data distributions.

The framework combines reliable joint representation learning (RJRL) and dynamic evidential classification (DEC). Its implementation incorporates class-aware sampling, mutual-information-based learning, evidential prediction, and uncertainty-based pseudo-label filtering. The repository supports ImageNet-pretrained ResNet-50 and ResNet-18 feature extractors.

The implementation is intended for researchers studying domain adaptation, transfer learning, and uncertainty-aware image classification.

## 2. Requirements

### Hardware and software

| Component | Recommended configuration |
| --- | --- |
| Operating system | Ubuntu 24.04 LTS (Linux x86_64) |
| Python | 3.10 |
| GPU | NVIDIA GeForce RTX 5090 |
| NVIDIA driver | 570.86.16 or a newer compatible Linux driver with open kernel modules |
| PyTorch CUDA runtime | CUDA 12.8 |
| Backbones | ResNet-50 / ResNet-18 |

The Python dependencies and their pinned versions are provided in [requirements.txt](requirements.txt). They were selected from the imports in the supplied source tree. Transitive dependencies are resolved by pip.

The CUDA 12.8 configuration is a recommended compatibility configuration for RTX 5090, rather than a verified record of the original experiments. The earlier reported environment used PyTorch 2.1.0+cu121; that build does not provide native Blackwell support. End-to-end validation of the recommended environment remains pending.

See [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/), [Blackwell support in PyTorch 2.7](https://pytorch.org/blog/pytorch-2-7/) and [NVIDIA supported GPU products](https://download.nvidia.com/XFree86/Linux-x86_64/570.86.16/README/supportedchips.html).

### Installation

Install a compatible NVIDIA driver separately. With Conda available, execute:

```bash
git clone https://github.com/xianchaole/DECR.git
cd DECR
conda create -n decr python=3.10 -y
conda activate decr
python -m pip install -r requirements.txt
python -m pip check
```

The CUDA-enabled PyTorch wheels provide the runtime libraries needed by PyTorch. A separate CUDA toolkit is generally unnecessary for this implementation. Internet access may be required on the first run to download pretrained ResNet weights.

## 3. Dataset information

The study uses three publicly available domain adaptation benchmarks.

| Dataset | Classes | Domains | Original source |
| --- | ---: | --- | --- |
| Office-31 | 31 | amazon, dslr, webcam | [Dataset website](https://www.cc.gatech.edu/~judy/domainadapt/) |
| Office-Home | 65 | Art, Clipart, Product, Real_World | [Dataset website](https://www.hemanthdv.org/officeHomeDataset.html) |
| PACS | 7 | art_painting, cartoon, photo, sketch | [Dataset website](https://www.cs.toronto.edu/~davidj/projects/pacs/) |

Download the datasets from their original providers and comply with their respective access and usage terms. The supplied repository archive does not contain the actual benchmark images or domain image lists.

### Directory layout

Prepare the datasets as follows. The current loader expects a directory named `list` for **every** dataset, including PACS. If the PACS lists are stored in `image_list`, copy or rename that directory to `list`.

```text
data/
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
    └── list/
        ├── art_painting.txt
        ├── cartoon.txt
        ├── photo.txt
        └── sketch.txt
```

If `data/office_home` exists as an empty placeholder file, remove that file before creating the directory of the same name.

### Image-list format

Each domain requires a plain-text list containing one image path and one integer class label per line, separated by a single space. Paths are relative to the dataset root. For example, the following illustrates the format (not actual benchmark filenames or label mappings):

```text
Art/class_a/example_001.jpg 0
Art/class_b/example_002.jpg 1
```

Use consistent zero-based class indices across all domains, from 0 to C-1, where C is the number of classes. Preserve the class mapping used in the experiments. Avoid spaces in image paths because the current parser splits each line on spaces. The loader expects each domain's labels to be contiguous. Domain names and filenames are case-sensitive on Linux.

## 4. Code information

```text
DECR/
├── demo.py
├── requirements.txt
├── README.md
├── data/
├── loader/
│   ├── data_list.py
│   ├── data_loader.py
│   └── sampler.py
├── model/
│   ├── basenet.py
│   └── model.py
└── utils/
    ├── eval.py
    ├── extract_features.py
    ├── globalvar.py
    ├── logger.py
    ├── lr_schedule.py
    ├── optimizer.py
    └── train_UDA.py
```

| File | Purpose |
| --- | --- |
| [demo.py](demo.py) | Command-line entry point, configuration, model initialization and training |
| [loader/data_list.py](loader/data_list.py) | Image-list parsing, image loading and pseudo-label management |
| [loader/data_loader.py](loader/data_loader.py) | Data transforms and source/target data loaders |
| [loader/sampler.py](loader/sampler.py) | Class-aware sampling |
| [model/basenet.py](model/basenet.py) | Pretrained ResNet-18 and ResNet-50 feature extractors |
| [model/model.py](model/model.py) | Model architecture and learning components |
| [utils/train_UDA.py](utils/train_UDA.py) | Adaptation training, pseudo-label updates and evaluation |
| [utils/eval.py](utils/eval.py) | Evaluation and prediction utilities |
| [utils/extract_features.py](utils/extract_features.py) | Feature extraction utilities |
| [utils/optimizer.py](utils/optimizer.py) | Optimizer construction |
| [utils/lr_schedule.py](utils/lr_schedule.py) | Learning-rate scheduling utilities |
| [utils/logger.py](utils/logger.py) | Experiment logging and TensorBoard setup |
| [utils/globalvar.py](utils/globalvar.py) | Shared runtime state |

## 5. Usage instructions

Run all commands from the repository root.

### Office-Home

ResNet-50, with Art, Clipart and Product as sources and Real_World as target:

```bash
python demo.py --net resnet --root_dir ./data --dataset office_home --num_class 65 --source Art Clipart Product --target Real_World --gpu 0 --seed 0
```

ResNet-18:

```bash
python demo.py --net resnet18 --root_dir ./data --dataset office_home --num_class 65 --source Art Clipart Product --target Real_World --gpu 0 --seed 0
```

For a dataset located at `/home/apple/data/OfficeHome`, use `--root_dir /home/apple/data --dataset OfficeHome` instead. The loader joins these arguments to locate the dataset and its `list` directory.

### Office-31

```bash
python demo.py --net resnet --root_dir ./data --dataset office31 --num_class 31 --source amazon dslr --target webcam --gpu 0 --seed 0
```

### PACS

```bash
python demo.py --net resnet --root_dir ./data --dataset PACS --num_class 7 --source art_painting cartoon photo --target sketch --gpu 0 --seed 0
```

These examples follow the actual argument parser and loader conventions. To evaluate other transfer tasks, select a different target and specify all remaining domains as sources. To change the backbone, use `--net resnet18` or `--net resnet`.

### Command-line parameters

Run `python demo.py --help` for the available options.

| Parameter | Default in source | Description |
| --- | --- | --- |
| `--root_dir` | `./data` | Parent directory of datasets |
| `--dataset` | `office_home` | Dataset directory name |
| `--source` | Art Clipart Product | Source domain names |
| `--target` | Real_World | Target domain name |
| `--num_class` | 7 | Number of classes; set explicitly for each dataset |
| `--net` | resnet | resnet (ResNet-50) or resnet18 |
| `--gpu` | 0 | CUDA device index |
| `--seed` | 0 | Random seed |
| `--batch_size` | 16 | Batch size |
| `--lr` | 0.005 | Base learning rate |
| `--lr_mult` | 0.1 0.1 1 1 | Learning-rate multipliers |
| `--momentum` | 0.9 | SGD momentum |
| `--decay` | 0.0005 | Weight decay |
| `--epochs` | 200 | Epoch limit |
| `--steps` | 50000 | Configured step count |
| `--start_train` | 2000 | Initial training stage length |
| `--update_steps` | 1000 | Pseudo-label update interval |
| `--save_steps` | 1000 | Evaluation interval |
| `--lambd_step` | 25000 | Adaptation weight schedule parameter |
| `--patience` | 10 | Early-stopping patience |
| `--z_dim` | 512 | Hypernetwork latent dimension |
| `--use_edl` | true | Enable evidential learning |
| `--use_mi` | true | Enable mutual-information learning |

The values above describe the supplied code defaults, not independently verified settings for every reported experiment. Use the manuscript-specific configurations when reproducing individual results.

## 6. Methodology

1. Load domain-specific image lists and convert images to RGB.
2. Resize images to 256 × 256 pixels, crop to 224 × 224 pixels, and apply ImageNet normalization. The source training transform includes random horizontal flipping and random cropping.
3. Initialize the selected ImageNet-pretrained ResNet backbone and the adaptation model.
4. Train with labeled source samples and incorporate the representation-learning and evidential-classification components.
5. Generate target pseudo-labels, filter them using prediction uncertainty, and periodically update class-aware sampling.
6. Evaluate target classification accuracy at configured intervals and record the best observed accuracy.

Implementation details are provided in the accompanying manuscript and source files. The current evaluation loader uses the training transform (random crop and horizontal flip), and the training routine monitors target-label accuracy for checkpoint selection and early stopping. These details should be considered when interpreting the reported protocol; a strictly label-free model-selection protocol would require separate validation criteria. Target labels are also present in the image lists for diagnostic evaluation.

## 7. Outputs and reproducibility

The entry point creates the following directories automatically:

| Directory | Contents |
| --- | --- |
| `logs/` | Experiment logs |
| `runs/` | TensorBoard event files |
| `save/` | Model state dictionaries saved when target accuracy improves |

To inspect TensorBoard logs:

```bash
tensorboard --logdir ./runs
```

Record the dataset version, image-list files, backbone, arguments, seed, software versions and hardware for each run. The entry point seeds Python random and PyTorch and configures deterministic cuDNN behavior; this does not guarantee bitwise reproducibility across environments.

The commands have been checked against the supplied source code but have not been executed in a complete training run on RTX 5090.

## 8. Citations

If you use DECR, please cite the accompanying manuscript:

*Dynamic evidential classification with reliable joint representation learning for unsupervised domain adaptation.*

Use the final author list, publication details and DOI once available.

Please also cite the original dataset publications:

1. Saenko K, Kulis B, Fritz M, Darrell T. 2010. Adapting visual category models to new domains. European Conference on Computer Vision, 213–226.
2. Venkateswara H, Eusebio J, Chakraborty S, Panchanathan S. 2017. Deep hashing network for unsupervised domain adaptation. IEEE Conference on Computer Vision and Pattern Recognition.
3. Li D, Yang Y, Song Y-Z, Hospedales TM. 2017. Deeper, broader and artier domain generalization. IEEE International Conference on Computer Vision.

## 9. License, maintenance and contributions

The supplied source archive does not include a license file. No additional license permissions are implied by this README. Dataset usage remains subject to the original providers' terms.

For implementation questions, bug reports or reproducibility issues, use the [repository Issues page](https://github.com/xianchaole/DECR/issues), if enabled. Include the dataset, command, software versions and relevant error messages. The repository is hosted at [xianchaole/DECR](https://github.com/xianchaole/DECR).
