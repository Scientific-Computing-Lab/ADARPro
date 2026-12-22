"""Stage and verify one manifest task for the background Combined array."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def stage(source, launch_path, index, staging):
    launch = json.loads(launch_path.read_text())
    for name, expected in launch["launcher_sha256"].items():
        if digest(launch_path.parent / name) != expected:
            raise ValueError(f"Released launcher changed: {name}")
    manifest_path = source / "manifest.json"
    if digest(manifest_path) != launch["manifest_sha256"]:
        raise ValueError("Released input manifest changed")
    manifest = json.loads(manifest_path.read_text())
    jobs = sorted(manifest["jobs"], key=lambda task: (task["seed_slot"], task["outer_fold"], task["arm"]))
    if len(jobs) != 50 or index not in range(len(jobs)) or jobs[index] != launch["array_tasks"][index]:
        raise ValueError("Array task does not match the released fit list")
    task = jobs[index]
    fold = manifest["folds"][task["outer_fold"]]
    bank = manifest["banks"][task["picture_bank"]]
    expected = {
        name: manifest["files_sha256"][name]
        for name in ["s1_sites.parquet", "canonical_cropped.parquet", "raw_cropped.parquet"]
    }
    for role in ["canonical_fit", "raw_fit", "binary_fit", "selection", "assessment"]:
        expected[fold[role]["path"]] = fold[role]["sha256"]
    expected[bank["path"]] = bank["sha256"]
    expected["manifest.json"] = launch["manifest_sha256"]
    for name, sha in expected.items():
        target = staging / name
        shutil.copyfile(source / name, target)
        if digest(target) != sha:
            raise ValueError(f"Staged file differs from the manifest: {name}")
    (staging / "task.json").write_text(json.dumps(task, indent=2) + "\n")
    print(f"Staged and verified {len(expected)} inputs for array index {index} {task}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("launch", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("staging", type=Path)
    args = parser.parse_args()
    stage(args.inputs, args.launch, args.index, args.staging)
