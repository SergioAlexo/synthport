"""Build dist/presetforge(.exe), a single self-contained program.  python build.py"""
import subprocess
import sys

args = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile", "--console",
        "--name", "presetforge", "--specpath", "build", "--collect-data", "presetforge",
        "--collect-submodules", "presetforge", "--collect-all", "serum2vital", "--collect-all", "pedalboard",
        "--hidden-import", "vita", "--hidden-import", "zstandard", "--hidden-import", "cbor2",
        "packaging/entry.py"]
sys.exit(subprocess.call(args))
