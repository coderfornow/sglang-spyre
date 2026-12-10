"""Apply patches/sglang/*.patch to the installed SGLang. Re-run after every `uv sync`.

Each patch is a change drafted for upstream SGLang; drop it once the pinned tag has it.
"""

import importlib.util
import pathlib
import subprocess
import sys

site_dir = pathlib.Path(importlib.util.find_spec("sglang").origin).parent.parent
for patch in sorted((pathlib.Path(__file__).parent / "sglang").glob("*.patch")):
    apply = ["patch", "-p1", "--forward", "-d", str(site_dir), "-i", str(patch)]
    if subprocess.run([*apply, "-R", "--dry-run"], capture_output=True).returncode == 0:
        print(f"{patch.name}: already applied")
        continue
    subprocess.run(apply, check=True)
    print(f"{patch.name}: applied to {site_dir}")
