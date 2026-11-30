#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build an immutable derived 43L source image, optionally export to four hosts.

No GPU validation or math/bitwise acceptance is inferred from a Docker build.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

BOOK = Path(__file__).resolve().parent
ROOT = BOOK.parents[3]


def run(args, *, capture=False):
    if capture:
        return subprocess.check_output(list(map(str, args)), text=True).strip()
    subprocess.run(list(map(str, args)), check=True)
    return None


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--arch", choices=("gfx942", "gfx950"), required=True)
    parser.add_argument("--export", action="store_true", help="docker save for identical image transfer")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    pins = json.loads((BOOK / "sources.lock.json").read_text())
    kernel = pins["framework"]["rl_kernel"]["commit"]
    verl = pins["framework"]["verl"]["commit"]
    base = pins["base_image"]["reference"]
    for name, value in (("kernel", kernel), ("verl", verl)):
        if len(value) != 40 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(name + " must be pinned to a full commit SHA")
    head = run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture=True)
    dirty = run(["git", "-C", ROOT, "status", "--porcelain"], capture=True)
    if dirty:
        raise RuntimeError("commit recipes before building; move site config outside checkout")
    tag = "rl-align/dsv4-43l-no-dp:{}-{}".format(args.arch, head[:12])
    cmd = [
        "docker",
        "build",
        "--pull",
        "--file",
        str(BOOK / "Dockerfile"),
        "--tag",
        tag,
        "--build-arg",
        "BASE_IMAGE=" + base,
        "--build-arg",
        "RLK_SHA=" + kernel,
        "--build-arg",
        "VERL_SHA=" + verl,
        "--build-arg",
        "GPU_ARCH=" + args.arch,
        "--build-arg",
        "RECIPE_COMMIT=" + head,
        str(ROOT),
    ]
    if args.dry_run:
        print(json.dumps({"status": "DRY_RUN", "docker_build": cmd}, indent=2))
        return
    target = args.work.resolve() / "runtime"
    target.mkdir(parents=True, exist_ok=True)
    out = target / ("full43-nodp-" + head[:12] + "-" + args.arch + ".lock.json")
    if out.exists():
        raise FileExistsError("refusing to overwrite existing runtime lock: " + str(out))
    run(["docker", "pull", base])
    run(cmd)
    image_id = run(["docker", "image", "inspect", "--format={{.Id}}", tag], capture=True)
    # Check versions in actual image; this is not an execution of the target 43L model.
    check = (
        'test "$(git -C /opt/dsv4/RL-Kernel rev-parse HEAD)" = "' + kernel + '" && '
        'test "$(git -C /opt/dsv4/verl rev-parse HEAD)" = "' + verl + '" && '
        "test -r /opt/dsv4/lib/rlk-isolated-kfd.so"
    )
    run(["docker", "run", "--rm", "--entrypoint", "/bin/bash", image_id, "-lc", check])
    record = {
        "scope": "BUILT_NOT_GPU_VALIDATED",
        "image_tag": tag,
        "image_id": image_id,
        "base_image": base,
        "architecture": args.arch,
        "recipe_commit": head,
        "kernel_commit": kernel,
        "verl_commit": verl,
        "pins": pins,
    }
    if args.export:
        archive = target / ("dsv4-43l-" + head[:12] + "-" + args.arch + ".tar")
        if archive.exists():
            raise FileExistsError("refusing to overwrite image archive: " + str(archive))
        run(["docker", "save", "--output", archive, image_id])
        record["archive_path"] = str(archive)
        record["archive_sha256"] = sha256(archive)
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
