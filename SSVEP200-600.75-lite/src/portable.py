"""Only execute modules in this run's code copy, pinned by a local SHA-256 manifest."""
import hashlib, json
from pathlib import Path
from functools import lru_cache
BASE=Path(__file__).resolve().parent
@lru_cache(maxsize=1)
def validation():
    pinned=json.loads((BASE/'SOURCE.json').read_text())
    if not __debug__ or not pinned:raise RuntimeError('Use Python without -O and validate the bundle.')
    for name,hash0 in pinned.items():
        p=BASE/name
        if hashlib.sha256(p.read_bytes()).hexdigest()!=hash0:raise RuntimeError('Changed source: '+name)
    return pinned
def approved(f):
    if Path(f).resolve().relative_to(BASE).as_posix() not in validation():raise RuntimeError(f)
    return True
