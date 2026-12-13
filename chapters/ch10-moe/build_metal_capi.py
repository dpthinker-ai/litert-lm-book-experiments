"""Link the LiteRT GPU option wrapper on arm64 macOS after the documented Bazel build."""
import argparse
import ctypes
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--bin", type=Path, required=True, help="LiteRT-LM bazel-bin directory")
parser.add_argument("--out", type=Path, required=True, help="New output directory")
args = parser.parse_args()
if sys.platform != "darwin" or platform.machine() != "arm64":
    parser.error("Requires arm64 macOS")
root = args.bin / "external/litert/litert"
runtime = root / "c/libLiteRt.dylib"
metal = root / "runtime/accelerators/gpu/libLiteRtMetalAccelerator.dylib"
options = root / "c/options/liblitert_gpu_options.a"
for path in (runtime, metal, options):
    if not path.is_file():
        parser.error(f"Missing Bazel output: {path}")
# Apple rules build the runtime in a separate macOS configuration.
external = next((p for p in runtime.resolve().parents if p.name == "external"), None)
if not external:
    parser.error("Cannot locate the external dependency directory of the built runtime")
core = external / "litert/litert/core"
absl = external / "com_google_absl/absl"
deps = [core / "liblitert_options_encoder.a", core / "liblitert_toml_parser.a"]
absl_libs = sorted(absl.rglob("*.a"))
if not all(x.is_file() for x in deps) or not absl_libs:
    parser.error(f"Missing LiteRT or Abseil static libraries in {external}")
out = args.out.resolve()
out.mkdir(parents=True, exist_ok=False)
for file in (runtime, metal):
    shutil.copyfile(file, out / file.name)
wrapper = out / "libLiteRtWithGpuOptions.dylib"
subprocess.run([
    "xcrun", "clang++", "-dynamiclib", "-arch", "arm64",
    "-mmacosx-version-min=" + platform.mac_ver()[0],
    "-Wl,-install_name,@rpath/" + wrapper.name, "-Wl,-rpath,@loader_path",
    "-Xlinker", "-reexport_library", "-Xlinker", str(out / runtime.name),
    "-Xlinker", "-force_load", "-Xlinker", str(options.resolve()),
    *map(str, deps + absl_libs), "-o", str(wrapper)
], check=True)
lib = ctypes.CDLL(str(wrapper))
for name in ("LiteRtCreateEnvironment", "LrtCreateGpuOptions", "LrtSetGpuOptionsGpuBackend",
             "LrtSetGpuAcceleratorCompilationOptionsPrecision", "LrtGetOpaqueGpuOptionsData"):
    getattr(lib, name)
for file in sorted(out.glob("*.dylib")):
    print(hashlib.sha256(file.read_bytes()).hexdigest(), file.name)
