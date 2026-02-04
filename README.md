# NumMolFormer

## Installation
```python

conda create -n nummolformer python=3.11
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install fair-esm
git clone -b develop https://github.com/alan-tsang/wall_e.git
cd wall_e
pip install .

```

## Dataset
For pre-training, we use the molecular pre-training datasets by Uni-Mol: https://github.com/deepmodeling/Uni-Mol/tree/main/unimol.
And the dataset annotated with functional groups is available at: https://huggingface.co/datasets/zengzhicun/nummolformer.

For sft and rl_finetune data:
Pocket-ligand pair data by CrossDocked2020: https://github.com/gnina/models/tree/master/data/CrossDocked2020
And the processed data files are located at: https://drive.google.com/drive/folders/1r8ESjFp4X3s_jGzSnTyS_LbcLIRhFq-d?usp=drive_link.

## Checkpoint
The checkpoint is available at: https://drive.google.com/drive/folders/120jEajqv38ru2E_w8HHSKrUJfnhx-wWT?usp=sharing.

## Pre-training
python ./pretrain.py

## Supervised Fine-tuning
python ./pocket_sft.py

## RL Fine-tuning
python ./rl_finetune.py


