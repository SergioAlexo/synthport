"""Build dist/synthport(.exe), a single self-contained program.  python build.py"""
import subprocess
import sys

args = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile", "--console",
        "--name", "synthport", "--specpath", "build", "--collect-data", "synthport",
        "--collect-submodules", "synthport", "--collect-all", "serum2vital", "--collect-all", "pedalboard",
        "--hidden-import", "vita", "--hidden-import", "zstandard", "--hidden-import", "cbor2",
        "packaging/entry.py"]
sys.exit(subprocess.call(args))
