"""Bind decode checkpoints to a completed sampling attempt and its exact inputs."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
RECEIPTS = ('clean-export-rank*.json', 'clean.json', 'clean.safetensors',
            'learned-source-rank*.json', 'continuation-guide-rank*.json',
            'continuation-tail.json', 'continuation-tail.safetensors', 'rgb-source-rank*.json')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        while data := source.read(4 * 1024**2):
            digest.update(data)
    return digest.hexdigest()


def atomic_json(path, data):
    fd, name = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as output:
            json.dump(data, output, sort_keys=True)
            output.flush()
            os.fsync(output.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def receipt_files(folder):
    return sorted({p for pattern in RECEIPTS for p in folder.glob(pattern)})


def context(folder, config, request):
    code = list((ROOT / 'production').glob('*.py'))
    code.append(ROOT / 'source/lightx2v/models/video_encoders/hf/minimax_h3/video_vae.py')
    bound = [p / name for p in (folder, folder.parent, folder.parent.parent)
             for name in ('input-binding.json', 'node-package-binding.json') if (p / name).is_file()]
    external = {}
    for name in ('H3_LEARNED_SOURCE', 'H3_CONTINUATION_MAP'):
        if os.environ.get(name):
            p = Path(os.environ[name]).resolve(strict=True)
            external[name] = [str(p), sha(p)]
    return dict(config=config, request=request, code={str(p): sha(p) for p in sorted(code)},
                bound={str(p): sha(p) for p in bound}, external=external)


def write_metadata(folder, rank, checkpoint):
    config = json.loads((folder / 'phase-config.json').read_text())
    request = json.loads((folder / 'effective-request.json').read_text())
    data = dict(version=1, attempt=os.environ['H3_PHASE_ATTEMPT_ID'],
                checkpoint_sha256=sha(checkpoint), context=context(folder, config, request))
    atomic_json(folder / f'sampled-latents-rank{rank}.json', data)


def record_decode_start(folder, rank):
    metadata = folder / f'sampled-latents-rank{rank}.json'
    if not metadata.is_file():
        return
    data = json.loads(metadata.read_text())
    if data['attempt'] != os.environ.get('H3_PHASE_ATTEMPT_ID'):
        return  # A continuation guide may decode before this phase has sampled.
    atomic_json(folder / f'decode-started-rank{rank}.json', dict(
        metadata_sha256=sha(metadata),
        receipts={p.name: sha(p) for p in receipt_files(folder)
                  if f'rank{rank}' in p.name or (rank == 0 and '-rank' not in p.name)}))


def can_resume(folder, config, request):
    folder = Path(folder)
    paths = [(folder / f'sampled-latents-rank{rank}.pt',
              folder / f'sampled-latents-rank{rank}.json',
              folder / f'decode-started-rank{rank}.json') for rank in (0, 1)]
    if not all(p.is_file() for group in paths for p in group):
        return False
    expected = context(folder, config, request)
    attempts = set()
    for checkpoint, metadata, started in paths:
        data = json.loads(metadata.read_text())
        receipt = json.loads(started.read_text())
        if data.get('version') != 1 or data['context'] != expected:
            return False
        if receipt['metadata_sha256'] != sha(metadata) or data['checkpoint_sha256'] != sha(checkpoint):
            raise ValueError('Decode checkpoint was changed; refusing to resume')
        for name, digest in receipt['receipts'].items():
            path = folder / name
            if Path(name).name != name or not path.is_file() or sha(path) != digest:
                raise ValueError('Decode checkpoint receipt was changed: ' + name)
        attempts.add(data['attempt'])
    if len(attempts) != 1:
        raise ValueError('Decode checkpoints belong to different sampling attempts')
    return True


def archive_attempt(folder):
    patterns = RECEIPTS + ('sampled-latents-rank*.*', 'decode-started-rank*.json')
    files = sorted({p for pattern in patterns for p in folder.glob(pattern)})
    if files:
        archive = folder / 'failed-attempts' / uuid.uuid4().hex
        archive.mkdir(parents=True)
        for path in files:
            path.rename(archive / path.name)
