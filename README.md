# MBFGNK-PeptideTox

> **Publication:** Xin Li, Jinzhou Wu, Rui Wang, Donglin He, Yu-Juan Zhang. A Multimodal Geometric Learning Framework for Interpretable Peptide Toxicity Prediction. *Journal of Chemical Information and Modeling*, 2026, 66(21): 14068–14088. [https://doi.org/10.1021/acs.jcim.6c02423](https://doi.org/10.1021/acs.jcim.6c02423)

## What it does

We developed MBFGNK, a multimodal geometric learning framework for predicting peptide toxicity in early drug discovery. Testing every candidate in a large peptide library for toxicity takes time and resources. This study asks whether complementary descriptions of the same peptide can help identify potential safety concerns before experimental evaluation.

Protein language models capture the sequence context of each amino acid residue. A three-dimensional structural graph records which residues lie close together in space, even when they are far apart along the sequence. A physicochemical hypergraph represents relationships among groups of residues with shared properties. Our model learns how to weight these three sources of information when distinguishing toxic from nontoxic peptides on benchmark datasets. The study also examines how each source contributes to the model's predictions.

We provide the peptide sequence datasets, model training and evaluation code, and five trained cross-validation checkpoints. Our original study code is also available at [Li518Y/MBFGNK](https://github.com/Li518Y/MBFGNK).

**We currently do not provide the precomputed ESM2/ProtT5 features, structural graphs, physicochemical hypergraphs, or the preprocessing scripts needed to generate them.** The paper describes their construction in Sections 2.2.2.1–2.2.2.3. The code reads these prepared inputs; it does not generate them from FASTA files. Downloading the checkpoints alone is therefore not enough to predict toxicity from new sequences.

## Input

### Included sequence datasets

Our training and independent test splits are in `data/MBFGNK/Training/` and `data/MBFGNK/Independent/`. The GeoCTP and SSFGM benchmarks are stored alongside them under `data/`. Each CSV has `Entry` and `Sequence` columns, and the matching `.fa` file contains the same IDs and sequences. Filenames identify the split and positive or negative benchmark class.

### Required prepared model inputs

Training expects four directories. Each must contain `train_pos/`, `train_neg/`, `test_pos/` and `test_neg/` subdirectories, with matching filenames such as `Positive_0.csv` or `Negative_0.pt`.

| Directory argument | File contents expected by the loader |
| --- | --- |
| `--esm2-dir` | CSV without a header: one row per residue, 2560 ESM2 feature columns |
| `--prott5-dir` | CSV with a header: one row per residue, 1024 ProtT5 feature columns |
| `--graph-dir` | PyTorch Geometric graph `.pt`: `x` with 1152 columns, `edge_index`, Cα `pos`, and 48-column `edge_attr` |
| `--hyper-dir` | PyTorch Geometric hypergraph `.pt`: `x` with 553 AAindex columns and `hyperedge_index` |

Residue order and sequence lengths must agree across all four representations. The structure branch uses ESMFold-predicted structures and ESMC node features; the paper also describes the AAindex-based hypergraph construction. Load only prepared `.pt` graph objects you trust, because the loader uses Python object deserialization.

These are the code's input requirements, not files bundled with this release. We need to provide the original preprocessing implementation or matching prepared inputs before we can offer an end-to-end sequence-to-prediction example.

## Output

Training and evaluation are defined in `main.py`. The `scripts/` directory contains the model, data loader, training utilities and metrics. The workflow saves one checkpoint per cross-validation fold (`fold1_best.pth` through `fold5_best.pth`) and an aggregate report, `cv_metrics_summary_test_full.csv`, under the selected output directory. The report records validation and independent test metrics for each fold, fold summaries, and hard/soft ensemble voting results.

The paper reports an ensemble ROC AUC of 0.9687 and MCC of 0.8449 on the independent test set. These are published results; we have not rerun the full training or reproduced these metrics for this release.

## Try it

### 1. Check the included sequence files

This example uses only Python's standard library. No GPU, model weights or dependency installation is needed:

```bash
git clone https://github.com/yujuan-zhang/MBFGNK-PeptideTox.git
cd MBFGNK-PeptideTox
python3 examples/run_example.py
# Equivalent shell entry:
bash examples/run_tool.sh
```

The small example checks two real sequence records from our included positive training split. Its CSV and FASTA are in `examples/input/`, and its expected JSON is in `examples/expected_output.json`. It verifies 2 matching records, with lengths 4 and 8, and prints `PASS`. This checks the sequence file format, not toxicity prediction.

Check all included benchmarks:

```bash
python3 check_data.py
```

The checker validates CSV/FASTA agreement, nonempty sequences, allowed amino-acid symbols and duplicate IDs within each file. It reports record counts and sequence lengths as JSON. It does not validate biological labels, train/test homology, prepared embeddings, or model performance.

### 2. Download the trained MBFGNK checkpoints

The five checkpoint files are distributed under [Releases: models-v1](https://github.com/yujuan-zhang/MBFGNK-PeptideTox/releases/tag/models-v1). Each file is about 182 MB; all five total about 910 MB. They are trained MBFGNK prediction weights, not ESM2, ProtT5 or ESMFold backbone weights.

With the GitHub CLI installed, run from the repository root:

```bash
gh release download models-v1 --repo yujuan-zhang/MBFGNK-PeptideTox --pattern 'fold*_best.pth' --dir weights
cd weights
shasum -a 256 -c SHA256SUMS
cd ..
```

You can also download the five `.pth` files from the Release page and place them in `weights/`. The checkpoint files are unchanged from those supplied with our project. We have checked their SHA-256 hashes and archive metadata, but have not run inference with them for this release because the prepared multimodal inputs are not included. The current entry point trains and evaluates models; it is not a standalone FASTA prediction command.

### 3. Train when the prepared inputs are available

The Python dependencies are listed in `requirements.txt`. Install PyTorch for your operating system and CUDA version, and a compatible `torch-geometric` / `torch-scatter` build following the [official PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/notes/installation.html). Then install the remaining requirements:

```bash
python -m pip install -r requirements.txt
```

We have not supplied a locked, validated training environment. No training dependencies were installed during this release check.

First verify the expected file paths, without importing PyTorch or starting training:

```bash
python3 main.py \
  --esm2-dir /path/to/ESM2_Features \
  --prott5-dir /path/to/ProtT5 \
  --graph-dir /path/to/2D_1 \
  --hyper-dir /path/to/Hypergraph_AAindex_Bio \
  --check-inputs
```

Replace the four paths with your actual prepared directories. This check only verifies filenames and file existence; it does not deserialize graphs or validate tensor shapes. It exits with an explanatory error when inputs are missing.

Run training with the same paths:

```bash
python main.py \
  --esm2-dir /path/to/ESM2_Features \
  --prott5-dir /path/to/ProtT5 \
  --graph-dir /path/to/2D_1 \
  --hyper-dir /path/to/Hypergraph_AAindex_Bio \
  --output-dir outputs/MBFGNK \
  --num-workers 0
```

The original experiment uses five folds, a batch size of 128, up to 800 epochs per fold and early-stopping patience of 20. We retain these settings. `--num-workers 0` uses a single-process data loader; the default is 4 workers. Full training time and hardware memory requirements have not been measured for this release.

### Project layout

```text
main.py                 Training and evaluation entry point
check_data.py           Dependency-free CSV/FASTA checker
requirements.txt        Model dependency list
scripts/                Model, loader, training and evaluation functions
data/                   Original benchmark CSV/FASTA pairs
examples/               Small checked input and expected format-check output
weights/                Download instructions and SHA-256 checksums
Framework_diagram/      Published framework diagram
outputs/                Generated training outputs (ignored by Git)
```

### Citation

Xin Li, Jinzhou Wu, Rui Wang, Donglin He, Yu-Juan Zhang. A Multimodal Geometric Learning Framework for Interpretable Peptide Toxicity Prediction. *Journal of Chemical Information and Modeling*, 2026, 66(21): 14068–14088. [https://doi.org/10.1021/acs.jcim.6c02423](https://doi.org/10.1021/acs.jcim.6c02423)
