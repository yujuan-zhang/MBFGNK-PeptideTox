"""Run and verify the small CSV/FASTA format example; no model dependencies needed."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as directory:
    result = subprocess.run([sys.executable, str(root / 'check_data.py'), '--data-dir', str(root / 'examples' / 'input')], cwd=directory, capture_output=True, text=True, check=True)
actual = json.loads(result.stdout)
expected = json.loads((root / 'examples' / 'expected_output.json').read_text())
if actual != expected:
    raise SystemExit(f'Example mismatch: {actual!r}')
print(json.dumps(actual, indent=2))
print('PASS: CSV and FASTA records match the expected output. No toxicity prediction was performed.')
