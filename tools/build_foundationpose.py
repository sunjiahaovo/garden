"""Build bundled native sources into an explicit external directory."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from garden.config import external_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", required=True)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Native builds are supported in the Linux CUDA environment")
    build = external_path(args.build_dir, "build-dir")
    import pybind11
    build.mkdir(parents=True, exist_ok=True)
    library = build / "python"
    library.mkdir(exist_ok=True)
    source = ROOT / "third_party/FoundationPose"
    configure = [
        "cmake", "-S", str(source / "mycpp"), "-B", str(build / "cpp"),
        f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={library}",
        f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
        f"-DPython_EXECUTABLE={sys.executable}",
        f"-DPYTHON_EXECUTABLE={sys.executable}",
    ]
    subprocess.run(configure, check=True)
    subprocess.run(["cmake", "--build", str(build / "cpp"), "--parallel"], check=True)
    subprocess.run([sys.executable, "setup.py", "build_ext", "--build-lib", str(library), "--build-temp", str(build / "cuda")], cwd=source / "bundlesdf/mycuda", check=True)
    print(f"Native extensions: {library}\nAdd this directory to PYTHONPATH for GARDEN inference.")


if __name__ == "__main__":
    main()
