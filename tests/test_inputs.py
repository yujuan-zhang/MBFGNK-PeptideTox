import csv
from pathlib import Path
import tempfile
import unittest
from check_data import check_data
from scripts.input_paths import check_feature_paths


class InputValidationTests(unittest.TestCase):
    def test_duplicate_csv_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'input.csv').write_text('Entry,Sequence\na,ACD\na,EFG\n')
            (root / 'input.fa').write_text('>a\nACD\n')
            with self.assertRaisesRegex(ValueError, 'duplicate ID'):
                check_data(root)

    def test_csv_fasta_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'input.csv').write_text('Entry,Sequence\na,ACD\n')
            (root / 'input.fa').write_text('>a\nEFG\n')
            with self.assertRaisesRegex(ValueError, 'differ'):
                check_data(root)

    def test_missing_graphs_fail_before_training(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, 'No structural graphs'):
                check_feature_paths(folder, folder, folder, folder)

    def test_missing_matching_modality_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ['train_pos', 'train_neg', 'test_pos', 'test_neg']:
                name = ('Positive_' if split.endswith('_pos') else 'Negative_') + '0'
                for key in ['esm', 'prott5', 'graph', 'hyper']:
                    directory = root / key / split
                    directory.mkdir(parents=True)
                    suffix = '.csv' if key in ['esm', 'prott5'] else '.pt'
                    (directory / (name + suffix)).touch()
            (root / 'esm/train_pos/Positive_0.csv').unlink()
            with self.assertRaisesRegex(ValueError, 'Missing 1 matching'):
                check_feature_paths(root / 'esm', root / 'prott5', root / 'graph', root / 'hyper')


if __name__ == '__main__':
    unittest.main()
