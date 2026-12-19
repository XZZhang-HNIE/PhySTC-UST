# Environment Setup

## Create an environment

Run the following commands from the repository root.

```shell
conda create -n phystc-ust python=3.10 -y
conda activate phystc-ust
```

## Install dependencies

Install [PyTorch](https://pytorch.org/get-started/locally/) 2.5 or later for your CUDA or CPU environment. Then install the remaining dependencies.

```shell
python -m pip install -r requirements.txt
```

## Check the installation

```shell
python train.py --help
python generate.py --help
```

Both commands should print the available options without loading any datasets.

Next · [Data Preparation](data_preparation.md)
