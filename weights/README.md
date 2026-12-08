# Trained MBFGNK checkpoints

We distribute `fold1_best.pth` through `fold5_best.pth` as [models-v1 Release assets](https://github.com/yujuan-zhang/MBFGNK-PeptideTox/releases/tag/models-v1), so cloning the code does not download approximately 910 MB of model data.

Place the downloaded files in this directory and verify them with `shasum -a 256 -c SHA256SUMS`. These are MBFGNK state dictionaries, not pretrained language-model backbones. Matching sequence features, structural graphs and physicochemical hypergraphs are also needed; they and their preprocessing scripts are currently not provided. See the root README for input formats and the limits of this release.
