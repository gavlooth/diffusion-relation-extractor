#!/usr/bin/env python3
"""Download the immutable relation source inventory; large files stay outside the repo."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request


def download(entry, root):
    path = root / 'raw' / entry['source'] / entry['path']
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.part')
    if path.exists() and path.stat().st_size < 256:
        if path.read_bytes().startswith(b'version https://git-lfs.github.com/spec/'):
            path.unlink()
    if not path.exists() and temporary.exists() and entry.get('expected_bytes') is not None \
            and temporary.stat().st_size >= entry['expected_bytes']:
        temporary.rename(path)
    if not path.exists():
        offset = temporary.stat().st_size if temporary.exists() else 0
        request = urllib.request.Request(entry['url'], headers={'Range': f'bytes={offset}-'} if offset else {})
        with urllib.request.urlopen(request, timeout=300) as response:
            resumed = response.status == 206
            if resumed and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                raise ValueError('server returned a different resume offset: ' + entry['url'])
            mode = 'ab' if resumed else 'wb'
            length = response.headers.get('Content-Length')
            expected = int(length) + (offset if resumed else 0) if length is not None else None
            if resumed:
                expected = int(response.headers['Content-Range'].split('/')[-1])
            with temporary.open(mode) as out:
                while block := response.read(1024 * 1024):
                    out.write(block)
            if expected is not None and temporary.stat().st_size != expected:
                temporary.unlink(missing_ok=True)
                raise ValueError('download length mismatch: ' + entry['url'])
        temporary.rename(path)
    if entry.get('expected_bytes') is not None and path.stat().st_size != entry['expected_bytes']:
        path.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)
        raise ValueError('pinned file size mismatch: ' + str(path))
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    sha256 = digest.hexdigest()
    if entry.get('expected_sha256') is not None and sha256 != entry['expected_sha256']:
        path.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)
        raise ValueError('pinned LFS SHA-256 mismatch: ' + str(path))
    result = {**entry, 'local_path': str(path), 'bytes': path.stat().st_size, 'sha256': sha256}
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--inventory', type=Path, default=Path('data/relations_sources.json'))
    parser.add_argument('--source', choices=['sredfm', 'redfm', 'redocred', 'klue', 'webred'])
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    args.root.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(download, entry, args.root) for entry in inventory['files'] if not args.source or entry['source'] == args.source]
        files = [future.result() for future in futures]
    manifest = {**inventory, 'files': files}
    manifest_name = f'download_manifest_{args.source}.json' if args.source else 'download_manifest.json'
    (args.root / manifest_name).write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
