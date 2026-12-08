# Changes

## Initial documented release

- Package the original benchmark sequences, framework diagram and training code under MBFGNK-PeptideTox.
- Correct imports to use the existing scripts package, replace placeholder paths with command-line arguments, and guard execution for multiprocessing.
- Add a filename preflight that reports missing prepared inputs before importing model dependencies.
- Make trusted PyTorch Geometric graph deserialization explicit for PyTorch versions whose loading default changed.
- Add a dependency-free CSV/FASTA check with small input files and independently specified expected output.
- Distribute the five unchanged model checkpoints as Release assets with SHA-256 checksums.
- Document in our own voice that precomputed sequence features, structural graphs, hypergraphs and preprocessing scripts are currently not provided.

Model architecture, optimization settings, metrics, benchmark splits and checkpoint bytes are preserved. Full training, checkpoint inference and paper-metric reproduction were not performed for this release.
