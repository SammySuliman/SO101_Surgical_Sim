"""Create a separate simulation tree from a matching integration checkout; never modify source."""
import argparse,hashlib,json,shutil
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
    a=p.parse_args();src=a.source.resolve();dst=a.destination.resolve()
    bundle=Path(__file__).resolve().parent
    if dst.exists() or src==dst or src in dst.parents or dst in src.parents:
        raise ValueError('Destination must not exist and must be separate from source.')
    manifest=json.loads((bundle/'source_manifest.json').read_text())
    for name,digest in manifest['sha256'].items():
        if hashlib.sha256((src/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Source mismatch: {name}. Use integration commit {manifest["commit"]}.')
    shutil.copytree(src,dst,ignore=shutil.ignore_patterns('.git','__pycache__','results','report_figures','hardware','build','install','log','.venv'))
    for path in (bundle/'overlay').rglob('*.py'):
        target=dst/path.relative_to(bundle/'overlay');target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
    print(f'Created simulation candidate: {dst}')
    print('Original source unchanged. No motors accessed. Run with --hardware-candidate.')

if __name__=='__main__':main()
