"""Validate the original loader's expected multimodal filenames without tensor loading."""
from pathlib import Path


def check_feature_paths(esm2_dir, prott5_dir, graph_dir, hyper_dir):
    roots = {'esm2': Path(esm2_dir), 'prott5': Path(prott5_dir), 'graph': Path(graph_dir), 'hypergraph': Path(hyper_dir)}
    counts = {}
    missing = []
    for split in ['train_pos', 'train_neg', 'test_pos', 'test_neg']:
        prefix = 'Positive_' if split.endswith('_pos') else 'Negative_'
        directory = roots['graph'] / split
        graphs = sorted(directory.glob('*.pt')) if directory.is_dir() else []
        if not graphs:
            raise ValueError(f'No structural graphs found in {directory}. We currently do not provide precomputed feature or graph files; see README.md.')
        counts[split] = len(graphs)
        for graph in graphs:
            if not graph.stem.startswith(prefix) or not graph.stem[len(prefix):]:
                raise ValueError(f'Expected {prefix}<ID>.pt in {directory}: {graph.name}')
            for key, suffix in [('esm2', '.csv'), ('prott5', '.csv'), ('hypergraph', '.pt')]:
                candidate = roots[key] / split / (graph.stem + suffix)
                if not candidate.is_file():
                    missing.append(str(candidate))
    if missing:
        raise ValueError(f'Missing {len(missing)} matching feature/graph files. First missing file: {missing[0]}')
    return {'files_present': True, 'samples': counts, 'scope': 'Filename and existence check only; tensor contents, shapes and sample alignment are not validated.'}
