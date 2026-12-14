# Adapted from open-complex-hw b711ca7 for standalone OC2 inference.
"""Build and install the package's Ascend native kernels from source."""

import argparse
import os
import subprocess
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=root / ".build/ascend")
    parser.add_argument("--install-dir", type=Path, default=root / "src/opencomplex2/ascend/lib")
    parser.add_argument("--soc", default="Ascend910_9382")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if not os.environ.get("ASCEND_HOME_PATH"):
        parser.error("Source the CANN set_env.sh before building")
    build = args.build_dir.resolve()
    subprocess.run(
        [
            "cmake",
            "-S",
            str(root / "src/opencomplex2/ascend/csrc"),
            "-B",
            str(build),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DSOC_VERSION=" + args.soc,
            "-DCMAKE_INSTALL_PREFIX=" + str(args.install_dir.resolve()),
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", str(build), "--parallel", str(args.jobs)], check=True)
    subprocess.run(["cmake", "--install", str(build)], check=True)


if __name__ == "__main__":
    main()
