"""Install PnLCalib for the automatic pitch pin (optional).

    python tools/get_pnlcalib.py

* clones https://github.com/mguti97/PnLCalib (GPL-2.0-or-later) at a pinned
  commit into third_party/PnLCalib (git-ignored; not part of this repo);
* downloads the single-view weights SV_kp and SV_lines (CC BY 4.0, about
  265 MB each, ~530 MB total) from its v1.0.0 release into models/pnlcalib/.
Asks before downloading. Without it, the app falls back to clicking 4 points.

Credit: M. Gutiérrez-Pérez and A. Agudo, "PnLCalib: Sports Field Registration
via Points and Lines Optimization" (extended version of "No Bells, Just
Whistles", CVPR 2024 workshops).
"""

from __future__ import annotations

import os
import subprocess
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_URL = "https://github.com/mguti97/PnLCalib.git"
COMMIT = "42088864170f75ea02e76d20e9a9a1db59edb3e3"
RELEASE = "https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/"
WEIGHTS = ["SV_kp", "SV_lines"]
MAX_BYTES = 1 << 30          # project rule: ask before any single file over 1 GB


def main() -> int:
    repo_dir = os.path.join(ROOT, "third_party", "PnLCalib")
    w_dir = os.path.join(ROOT, "models", "pnlcalib")
    todo = [w for w in WEIGHTS if not os.path.exists(os.path.join(w_dir, w))]
    need_repo = not os.path.exists(os.path.join(repo_dir, "model", "cls_hrnet.py"))
    if not todo and not need_repo:
        print("PnLCalib is already installed.")
        return 0
    print("This downloads PnLCalib code (GPL-2.0-or-later) and %d weight file(s) "
          "(CC BY 4.0, ~265 MB each)." % len(todo))
    if input("Continue? [y/N] ").strip().lower() != "y":
        print("Cancelled. The app will ask for 4 clicked points instead.")
        return 1
    if need_repo:
        os.makedirs(os.path.dirname(repo_dir), exist_ok=True)
        subprocess.run(["git", "clone", REPO_URL, repo_dir], check=True)
        subprocess.run(["git", "-C", repo_dir, "checkout", COMMIT], check=True)
    os.makedirs(w_dir, exist_ok=True)
    for w in todo:
        url = RELEASE + w
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            size = int(r.headers.get("Content-Length", 0))
        if size > MAX_BYTES:
            print(f"{w} is {size / 2**30:.1f} GB (over 1 GB) - not downloading.")
            return 1
        print(f"downloading {w} ({size / 2**20:.0f} MB) ...")
        tmp = os.path.join(w_dir, w + ".part")
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, os.path.join(w_dir, w))
    print("PnLCalib installed. Extra Python packages: shapely, lsq-ellipse, matplotlib "
          "(installed by setup.ps1).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
