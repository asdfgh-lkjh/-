"""Restore the split training dataset and validate its SHA-256 digest."""
from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent.parent
parts_dir = root / 'dataset_parts'
meta = json.loads((parts_dir / 'manifest.json').read_text(encoding='utf-8'))
target = root / 'data' / meta['file']
if target.exists():
    digest = hashlib.sha256()
    with target.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() == meta['sha256']:
        print('Training data already present and verified:', target)
        raise SystemExit(0)
    raise SystemExit('Target already exists with a different hash; move it aside before restoring.')
temporary = target.with_suffix('.npz.tmp')
if temporary.exists():
    raise SystemExit('Temporary file exists; inspect or remove it before retrying: ' + str(temporary))
digest = hashlib.sha256()
try:
    with temporary.open('xb') as out:
        for part in meta['parts']:
            with (parts_dir / part).open('rb') as f:
                for block in iter(lambda: f.read(1024 * 1024), b''):
                    out.write(block)
                    digest.update(block)
    if digest.hexdigest() != meta['sha256']:
        raise ValueError('SHA-256 mismatch in reconstructed training dataset.')
    temporary.rename(target)
except Exception:
    temporary.unlink(missing_ok=True)
    raise
print('Restored and verified:', target)
