"""Mirror NVIDIA's SO-101 robot USD (and the layers it references) to a local folder.

usd-core cannot resolve the scene's https payload, so offline tools and the USD test in
util/tests need a local copy. Isaac Sim itself does not need this.

    python util/fetch_robot_asset.py [--out ~/.cache/so101_robot]
    export SO101_ROBOT_USD=~/.cache/so101_robot/so101_new_calib.usd   # PowerShell: $env:SO101_ROBOT_USD = '...'
    python -m pytest util/tests -q
"""

import argparse
import posixpath
import urllib.request
from pathlib import Path

BASE = ("https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
        "Assets/Isaac/6.2/Isaac/Robots/RobotStudio/so101_new_calib/")
ROOT_FILE = "so101_new_calib.usd"


def fetch(out: Path) -> Path:
    from pxr import Sdf

    todo, seen = [ROOT_FILE], set()
    while todo:
        rel = todo.pop()
        if rel in seen:
            continue
        seen.add(rel)
        local = out / rel
        local.parent.mkdir(parents=True, exist_ok=True)
        if not local.exists():
            print("fetch", rel)
            urllib.request.urlretrieve(BASE + rel, local)
        if not rel.endswith((".usd", ".usda", ".usdc")):
            continue
        layer = Sdf.Layer.FindOrOpen(str(local))
        for dep in layer.GetCompositionAssetDependencies():
            if not dep.startswith(("http:", "https:", "omniverse:")):
                todo.append(posixpath.normpath(posixpath.join(posixpath.dirname(rel), dep)))
    return out / ROOT_FILE


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path.home() / ".cache/so101_robot")
    path = fetch(parser.parse_args().out.expanduser())
    print(f"done: set SO101_ROBOT_USD={path}")


if __name__ == "__main__":
    main()
