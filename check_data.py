"""Check paired benchmark CSV/FASTA files using only Python's standard library."""
import argparse
import csv
import json
from pathlib import Path


def read_csv(path):
    records = {}
    with path.open(newline='') as handle:
        reader = csv.DictReader(handle)
        if not {'Entry', 'Sequence'} <= set(reader.fieldnames or []):
            raise ValueError(f'{path}: expected Entry and Sequence columns')
        for row in reader:
            name, sequence = row['Entry'].strip(), row['Sequence'].strip()
            if not name or not sequence or name in records:
                raise ValueError(f'{path}: empty entry/sequence or duplicate ID {name!r}')
            if not set(sequence) <= set('ACDEFGHIKLMNPQRSTVWYBXZJUO'):
                raise ValueError(f'{path}: unsupported amino-acid symbols in {name}')
            records[name] = sequence
    if not records:
        raise ValueError(f'{path}: no records')
    return records


def read_fasta(path):
    records = {}
    name, parts = None, []
    def finish():
        if name is not None:
            sequence = ''.join(parts)
            if not sequence or name in records:
                raise ValueError(f'{path}: empty sequence or duplicate ID {name!r}')
            records[name] = sequence
    with path.open() as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith('>'):
                finish()
                name = line[1:].split()[0] if line[1:].strip() else ''
                if not name:
                    raise ValueError(f'{path}: empty FASTA ID')
                parts = []
            elif name is None:
                raise ValueError(f'{path}: sequence before the first FASTA header')
            else:
                parts.append(line)
    finish()
    return records


def check_data(root):
    root = Path(root)
    csv_files = sorted(root.rglob('*.csv'))
    if not csv_files:
        raise ValueError(f'{root}: no benchmark CSV files found')
    pairs = []
    used_fasta = set()
    for path in csv_files:
        fasta = path.with_suffix('.fa')
        if not fasta.is_file():
            raise ValueError(f'{path}: matching .fa file is missing')
        records = read_csv(path)
        if read_fasta(fasta) != records:
            raise ValueError(f'{path}: CSV and FASTA IDs/sequences differ')
        lengths = [len(s) for s in records.values()]
        pairs.append({'csv': str(path.relative_to(root)), 'fasta': str(fasta.relative_to(root)), 'records': len(records), 'min_length': min(lengths), 'max_length': max(lengths)})
        used_fasta.add(fasta)
    if set(root.rglob('*.fa')) != used_fasta:
        raise ValueError(f'{root}: an unpaired FASTA file was found')
    return {'files': pairs, 'total_records': sum(p['records'] for p in pairs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent / 'data')
    args = parser.parse_args()
    try:
        print(json.dumps(check_data(args.data_dir), indent=2))
    except (OSError, ValueError) as error:
        parser.exit(2, f'ERROR: {error}\n')


if __name__ == '__main__':
    main()
