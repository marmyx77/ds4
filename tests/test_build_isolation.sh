#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
ARCH=$(uname -m)
METAL_REL="build/metal-${ARCH}/bin"
CPU_REL="build/cpu-${ARCH}/bin"
PROGRAMS="ds4 ds4-server ds4-bench ds4-eval ds4-agent"
MAKE_BIN=${MAKE:-make}
CPU_LOG=$(mktemp "${TMPDIR:-/tmp}/ds4-glm-cpu-probe.XXXXXX")
trap 'rm -f "$CPU_LOG"' EXIT HUP INT TERM

fail() {
    echo "build-isolation: FAIL: $*" >&2
    exit 1
}

assert_metal_binary() {
    binary=$1
    otool -L "$binary" | grep -q '/Metal.framework/' || \
        fail "$binary is not linked with Metal.framework"
}

cd "$ROOT"
"$MAKE_BIN" clean
"$MAKE_BIN" metal

root_state=""
for name in $PROGRAMS; do
    [ -L "$name" ] || fail "$name is not a published Metal symlink"
    [ "$(readlink "$name")" = "$METAL_REL/$name" ] || \
        fail "$name does not point at $METAL_REL/$name"
    [ -x "$METAL_REL/$name" ] || fail "missing $METAL_REL/$name"
    assert_metal_binary "$name"
    root_state="$root_state $name:$(stat -f '%i:%m' "$name")"
done

[ -f "build/metal-${ARCH}/obj/ds4.o" ] || fail "missing Metal core object"
[ -f "build/metal-${ARCH}/obj/ds4_profile.o" ] || fail "missing Metal profile object"
[ -f "build/metal-${ARCH}/obj/ds4_build.o" ] || fail "missing Metal provenance object"
[ -f "build/metal-${ARCH}/obj/ds4_metal.o" ] || fail "missing Metal backend object"

if "$MAKE_BIN" cpu >"$CPU_LOG" 2>&1; then
    fail "unsupported GLM CPU target unexpectedly returned success"
fi
grep -q 'GLM CPU is unsupported' "$CPU_LOG" || \
    fail "CPU target did not report the explicit unsupported status"

after_cpu_state=""
for name in $PROGRAMS; do
    assert_metal_binary "$name"
    after_cpu_state="$after_cpu_state $name:$(stat -f '%i:%m' "$name")"
    if [ -x "$CPU_REL/$name" ] && \
       otool -L "$CPU_REL/$name" | grep -q '/Metal.framework/'; then
        fail "$CPU_REL/$name unexpectedly links Metal.framework"
    fi
done

[ "$root_state" = "$after_cpu_state" ] || \
    fail "unsupported CPU probe modified a published Metal root link"

"$MAKE_BIN" metal
for name in $PROGRAMS; do
    [ "$(readlink "$name")" = "$METAL_REL/$name" ] || \
        fail "final $name does not point at the Metal profile"
    assert_metal_binary "$name"
done

echo "build-isolation: PASS (metal-${ARCH} -> unsupported cpu-${ARCH} probe -> metal-${ARCH})"
