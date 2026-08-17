# UVIF: Learning Unified Video and Image Representation for Video Face Forgery Detection

This repository is the official implementation of the paper: ["Learning Unified Video and Image Representation for Video Face Forgery Detection"](https://arxiv.org/abs/2608.13064).

The implementation of the original ECAI [conference paper](https://doi.org/10.3233/FAIA240548) is available at this [branch](https://github.com/haotianll/UVIF/tree/ecai).

## Environment

- python: 3.9
- pytorch: 2.0
- mmpretrain: 1.0.0rc8

```sh
conda create -n uvif python=3.9
conda activate uvif

conda install pytorch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0 pytorch-cuda=11.7 -c pytorch -c nvidia -y

pip install -U openmim

cd UVIF
mim install -e .
```

## Dataset Preparation

We perform experiments on [ForgeryNet](https://yinanhe.github.io/projects/forgerynet.html#) and [DFDC (preview)](https://arxiv.org/abs/1910.08854).

We use [RetinaFace](https://github.com/biubug6/Pytorch_Retinaface) to detect face bounding boxes from each video clip or static image. The processed json annotations with face regions are available at this [link](https://drive.google.com/drive/folders/1ukB8oTH8enmgtcgNtzaqBj7Hdx3xHGq7).

The dataset directory structure is like this:

```
data/
├── ForgeryNet/
│   ├── annotations/
│   │   ├── video_train.json
│   │   └── ...
│   ├── Training/
│   │   ├── video
│   │   ├── image
│   │   └── ...
│   └── Validation/
│       ├── video
│       └── ...
└── DFDCP/
    ├── annotations/
    │   ├── train.json
    │   └── ...
    ├── method_A
    ├── method_B
    └── original_videos
```

## Training and Evaluation

Here are some examples:

### Training

```shell
# baselines
bash tools/dist_train.sh configs_uvif/forgerynet/video_swin-t_forgerynet.py 4
bash tools/dist_train.sh configs_uvif/forgerynet/video_r50_forgerynet.py 4
bash tools/dist_train.sh configs_uvif/dfdcp/video_swin-t_dfdcp.py 4

# uvif
bash tools/dist_train.sh configs_uvif/forgerynet/uvif_swin-t_forgerynet.py 4
bash tools/dist_train.sh configs_uvif/forgerynet/uvif_r50_forgerynet.py 4
bash tools/dist_train.sh configs_uvif/dfdcp/uvif_swin-t_dfdcp.py 4
```

More configurations can be found [here](configs_uvif).

### Evaluation

```shell
# single gpu
python tools/test.py configs_uvif/forgerynet/uvif_swin-t_forgerynet.py pretrained/uvif_swin-t_forgerynet.pth

# multiple gpu
bash tools/dist_test.sh configs_uvif/forgerynet/uvif_swin-t_forgerynet.py pretrained/uvif_swin-t_forgerynet.pth 4
```

The pretrained weights are available at this [link](https://drive.google.com/drive/folders/1e617VDS5bi_y3BnUVNpb5ODdxYLZBJ6R).

## Acknowledgment

The code is based on [MMPretrain](https://github.com/open-mmlab/mmpretrain) and [MMAction2](https://github.com/open-mmlab/mmaction2). Thanks for their contributions.

## Citation

If you find this repository useful in your research, please consider citing:

```latex
@inproceedings{liu2024uvif,
  title={Unified Video and Image Representation for Boosted Video Face Forgery Detection},
  author={Liu, Haotian and Pan, Chenhui and Liu, Yang and Zhao, Guoying and Li, Xiaobai},
  booktitle={ECAI},
  pages={673-680},
  year={2024},
}

@misc{liu2026uvif,
  title={Learning Unified Video and Image Representation for Video Face Forgery Detection}, 
  author={Haotian Liu and Yang Liu and Guoying Zhao and Xiaobai Li},
  year={2026},
  eprint={2608.13064},
  archivePrefix={arXiv},
}
```
