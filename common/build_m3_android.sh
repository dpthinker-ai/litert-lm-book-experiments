#!/usr/bin/env bash
# Build the LiteRT-LM v0.17.0 C API library (//c:litert-lm) and the M3 client for Android arm64.
# Bundle: tmp/v017-android/capi-bundle = liblitert-lm.so, libLiteRt.so, prebuilt/android_arm64/*.so, m3_observe.
# The prebuilt GPU samplers import no LiteRt* symbols, so the clients run with LD_LIBRARY_PATH only.
set -euo pipefail
book_dir=$(cd "$(dirname "$0")/.." && pwd)
source_dir=${LITERT_LM_SOURCE:?Please set LITERT_LM_SOURCE to your LiteRT-LM checkout}
export ANDROID_HOME=${ANDROID_HOME:-$HOME/Library/Android/sdk}
export ANDROID_NDK_HOME=${ANDROID_NDK_HOME:-$ANDROID_HOME/ndk/28.2.13676358}
build_dir=${V017_ANDROID_DIR:-$book_dir/tmp/v017-android}
bundle_dir=$build_dir/capi-bundle
expected=e9fd8c53ff968071774206163027dd84bedfe925
[[ $(git -C "$source_dir" rev-parse HEAD) == "$expected" ]]
[[ -z $(git -C "$source_dir" status --porcelain) ]]
mkdir -p "$bundle_dir"
cd "$source_dir"
git lfs pull --include="prebuilt/android_arm64/*"
# macOS host tools (including protoc) need the installed SDK version.
sdk_version=$(xcrun --show-sdk-version)
bazel build --config=android_arm64 --macos_sdk_version="$sdk_version" \
  --define=litert_runtime_link_mode=dynamic \
  //c:litert-lm >"$build_dir/capi-build.log" 2>&1
cp -f bazel-bin/c/liblitert-lm.so "$bundle_dir/"
cp -f bazel-bin/external/litert/litert/c/libLiteRt.so "$bundle_dir/"
cp -f prebuilt/android_arm64/*.so "$bundle_dir/"
compiler="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android31-clang++"
"$compiler" -std=c++17 -O2 -static-libstdc++ -I"$source_dir" \
  "$book_dir/experiments/m3_observe.cc" -L"$bundle_dir" -llitert-lm \
  '-Wl,-rpath,$ORIGIN' -o "$bundle_dir/m3_observe"
"$compiler" --version | sed -n 1p > "$build_dir/capi-compiler.txt"
cp "$ANDROID_NDK_HOME/source.properties" "$build_dir/ndk.txt"
printf '%s\n' "$expected" > "$build_dir/source-commit.txt"
git status --porcelain > "$build_dir/source-status.txt"
(cd "$book_dir" && shasum -a 256 experiments/m3_observe.cc) > "$build_dir/client-source-sha256.txt"
(cd "$bundle_dir" && shasum -a 256 *) > "$build_dir/capi-bundle-sha256.txt"
