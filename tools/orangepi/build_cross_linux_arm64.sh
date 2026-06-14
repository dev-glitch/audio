#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGE_PATH="${IMAGE_PATH:-/tmp/armbian-opi5pro/orangepi5pro_armbian_vendor_minimal.img}"
SYSROOT_DIR="${SYSROOT_DIR:-/tmp/orangepi-sysroot}"
LINKER_WRAPPER="${LINKER_WRAPPER:-/tmp/aarch64-opi-gpp}"
TARGET="${TARGET:-aarch64-unknown-linux-gnu}"
RUSTUP_TOOLCHAIN="${RUSTUP_TOOLCHAIN:-stable}"
ATTACHED_IMAGE_DISK=""

usage() {
  cat <<EOF
Usage: $(basename "$0")

Cross-builds the Orange Pi runtime on this Mac without requiring internet on the board.

Requirements already expected on this machine:
  - rustup target add ${TARGET}
  - Homebrew formulae:
      e2fsprogs
      pkgconf
      messense/macos-cross-toolchains/aarch64-unknown-linux-gnu

Outputs:
  ${REPO_ROOT}/yamnet-rust/target/${TARGET}/release/yamnet-rust
  ${REPO_ROOT}/yamnet-rust/target/${TARGET}/release/speed_pass
  ${REPO_ROOT}/yamnet-rust/target/${TARGET}/release/orangepi_live_view
  ${REPO_ROOT}/yamnet-rust/target/${TARGET}/release/max7219_boot_blink
EOF
}

need() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "missing required command: $1" >&2
    exit 1
  }
}

attach_image() {
  local attach_out
  attach_out="$(hdiutil attach -imagekey diskimage-class=CRawDiskImage -nomount "$IMAGE_PATH")"
  printf '%s\n' "$attach_out" | awk 'NR == 1 { print $1 }'
}

extract_file() {
  local source="$1"
  local dest="$2"

  image_entry_exists "${source}" || {
    echo "missing image file: ${source}" >&2
    exit 1
  }
  mkdir -p "$(dirname "$dest")"
  "$DEBUGFS_BIN" -R "dump ${source} ${dest}" "$IMAGE_PARTITION" >/dev/null
}

image_entry_exists() {
  "$DEBUGFS_BIN" -R "stat $1" "$IMAGE_PARTITION" 2>&1 | grep -q '^Inode:'
}

extract_optional_file() {
  local source="$1"
  local dest="$2"

  if image_entry_exists "${source}"; then
    extract_file "${source}" "${dest}"
    return 0
  fi
  return 1
}

write_libc_linker_script() {
  local dest="$1"

  rm -f "${dest}"
  cat > "${dest}" <<'EOF'
/* GNU ld script for runtime-only board images. */
OUTPUT_FORMAT(elf64-littleaarch64)
GROUP ( /lib/aarch64-linux-gnu/libc.so.6 /usr/lib/aarch64-linux-gnu/libc_nonshared.a AS_NEEDED ( /lib/aarch64-linux-gnu/ld-linux-aarch64.so.1 ) )
EOF
}

find_image_entry() {
  local dir="$1"
  local regex="$2"
  local path

  path="$("$DEBUGFS_BIN" -R "ls -p ${dir}" "$IMAGE_PARTITION" | awk -F/ -v dir="$dir" -v regex="$regex" '
    $6 ~ regex {
      print dir "/" $6
      exit
    }
  ')"

  [[ -n "${path}" ]] || {
    echo "missing image entry matching ${dir}/${regex}" >&2
    exit 1
  }

  printf '%s\n' "${path}"
}

write_sysroot() {
  local libasound_real libudev_real

  mkdir -p \
    "${SYSROOT_DIR}/lib" \
    "${SYSROOT_DIR}/lib/aarch64-linux-gnu" \
    "${SYSROOT_DIR}/lib64" \
    "${SYSROOT_DIR}/usr/lib" \
    "${SYSROOT_DIR}/usr/lib/aarch64-linux-gnu" \
    "${SYSROOT_DIR}/usr/lib/aarch64-linux-gnu/pkgconfig"

  extract_file /lib/aarch64-linux-gnu/libc.so.6 "${SYSROOT_DIR}/lib/aarch64-linux-gnu/libc.so.6"
  extract_file /lib/aarch64-linux-gnu/libm.so.6 "${SYSROOT_DIR}/lib/aarch64-linux-gnu/libm.so.6"
  extract_optional_file /lib/aarch64-linux-gnu/libc.so "${SYSROOT_DIR}/lib/aarch64-linux-gnu/libc.so" || \
    write_libc_linker_script "${SYSROOT_DIR}/lib/aarch64-linux-gnu/libc.so"
  extract_optional_file /lib/aarch64-linux-gnu/libm.so "${SYSROOT_DIR}/lib/aarch64-linux-gnu/libm.so" || true
  extract_file /lib/aarch64-linux-gnu/libmvec.so.1 "${SYSROOT_DIR}/lib/aarch64-linux-gnu/libmvec.so.1"
  extract_file /lib/aarch64-linux-gnu/libdl.so.2 "${SYSROOT_DIR}/lib/aarch64-linux-gnu/libdl.so.2"
  extract_file /lib/aarch64-linux-gnu/libpthread.so.0 "${SYSROOT_DIR}/lib/aarch64-linux-gnu/libpthread.so.0"
  extract_file /lib/aarch64-linux-gnu/librt.so.1 "${SYSROOT_DIR}/lib/aarch64-linux-gnu/librt.so.1"
  extract_file /lib/aarch64-linux-gnu/libutil.so.1 "${SYSROOT_DIR}/lib/aarch64-linux-gnu/libutil.so.1"
  extract_file /lib/aarch64-linux-gnu/ld-linux-aarch64.so.1 "${SYSROOT_DIR}/lib/aarch64-linux-gnu/ld-linux-aarch64.so.1"
  extract_file /usr/lib/aarch64-linux-gnu/libgcc_s.so.1 "${SYSROOT_DIR}/usr/lib/aarch64-linux-gnu/libgcc_s.so.1"

  libudev_real="$(find_image_entry /usr/lib/aarch64-linux-gnu '^libudev\\.so\\.1\\.[0-9.]+$')"
  libasound_real="$(find_image_entry /usr/lib/aarch64-linux-gnu '^libasound\\.so\\.2\\.[0-9.]+$')"

  extract_file "${libudev_real}" "${SYSROOT_DIR}/usr/lib/aarch64-linux-gnu/$(basename "${libudev_real}")"
  extract_file "${libasound_real}" "${SYSROOT_DIR}/usr/lib/aarch64-linux-gnu/$(basename "${libasound_real}")"

  [[ -e "${SYSROOT_DIR}/lib/aarch64-linux-gnu/libm.so" ]] || \
    ln -sfn libm.so.6 "${SYSROOT_DIR}/lib/aarch64-linux-gnu/libm.so"
  ln -sfn libmvec.so.1 "${SYSROOT_DIR}/lib/aarch64-linux-gnu/libmvec.so"
  ln -sfn libdl.so.2 "${SYSROOT_DIR}/lib/aarch64-linux-gnu/libdl.so"
  ln -sfn libpthread.so.0 "${SYSROOT_DIR}/lib/aarch64-linux-gnu/libpthread.so"
  ln -sfn librt.so.1 "${SYSROOT_DIR}/lib/aarch64-linux-gnu/librt.so"
  ln -sfn libutil.so.1 "${SYSROOT_DIR}/lib/aarch64-linux-gnu/libutil.so"
  ln -sfn "$(basename "${libasound_real}")" "${SYSROOT_DIR}/usr/lib/aarch64-linux-gnu/libasound.so.2"
  ln -sfn "$(basename "${libasound_real}")" "${SYSROOT_DIR}/usr/lib/aarch64-linux-gnu/libasound.so"
  ln -sfn "$(basename "${libudev_real}")" "${SYSROOT_DIR}/usr/lib/aarch64-linux-gnu/libudev.so.1"

  # The Orange Pi image does not include libc development files, so reuse the
  # cross toolchain's nonshared and crt objects while linking against the board
  # runtime libraries.
  cp "${CROSS_SYSROOT}/usr/lib/libc_nonshared.a" "${SYSROOT_DIR}/usr/lib/aarch64-linux-gnu/libc_nonshared.a"
  for obj in Scrt1.o crt1.o crti.o crtn.o; do
    cp "${CROSS_SYSROOT}/usr/lib/${obj}" "${SYSROOT_DIR}/usr/lib/${obj}"
    cp "${CROSS_SYSROOT}/usr/lib/${obj}" "${SYSROOT_DIR}/usr/lib/aarch64-linux-gnu/${obj}"
    cp "${CROSS_SYSROOT}/usr/lib/${obj}" "${SYSROOT_DIR}/lib/${obj}"
    cp "${CROSS_SYSROOT}/usr/lib/${obj}" "${SYSROOT_DIR}/lib/aarch64-linux-gnu/${obj}"
  done

  ln -sfn ../../lib/aarch64-linux-gnu/libc.so "${SYSROOT_DIR}/usr/lib/libc.so"
  ln -sfn ../../lib/aarch64-linux-gnu/libm.so "${SYSROOT_DIR}/usr/lib/libm.so"
  ln -sfn ../../lib/aarch64-linux-gnu/libpthread.so "${SYSROOT_DIR}/usr/lib/libpthread.so"
  ln -sfn ../../lib/aarch64-linux-gnu/librt.so "${SYSROOT_DIR}/usr/lib/librt.so"
  ln -sfn ../../lib/aarch64-linux-gnu/libdl.so "${SYSROOT_DIR}/usr/lib/libdl.so"
  ln -sfn ../../lib/aarch64-linux-gnu/libutil.so "${SYSROOT_DIR}/usr/lib/libutil.so"
  ln -sfn ../lib/aarch64-linux-gnu/ld-linux-aarch64.so.1 "${SYSROOT_DIR}/lib/ld-linux-aarch64.so.1"
  ln -sfn lib "${SYSROOT_DIR}/lib64/aarch64-linux-gnu"

  cat > "${SYSROOT_DIR}/usr/lib/aarch64-linux-gnu/pkgconfig/alsa.pc" <<'EOF'
prefix=/usr
exec_prefix=${prefix}
libdir=${exec_prefix}/lib/aarch64-linux-gnu
includedir=${prefix}/include

Name: alsa
Description: ALSA library
Version: 1.2.11
Libs: -L${libdir} -lasound
Cflags: -I${includedir}
EOF
}

write_linker_wrapper() {
  cat > "${LINKER_WRAPPER}" <<EOF
#!/bin/sh
exec aarch64-unknown-linux-gnu-g++ --sysroot=${SYSROOT_DIR} "\$@"
EOF
  chmod +x "${LINKER_WRAPPER}"
}

build_binaries() {
  export CC_aarch64_unknown_linux_gnu=aarch64-unknown-linux-gnu-gcc
  export CXX_aarch64_unknown_linux_gnu="${LINKER_WRAPPER}"
  export AR_aarch64_unknown_linux_gnu=aarch64-unknown-linux-gnu-ar
  export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="${LINKER_WRAPPER}"
  export PKG_CONFIG_ALLOW_CROSS=1
  export PKG_CONFIG_SYSROOT_DIR="${SYSROOT_DIR}"
  export PKG_CONFIG_LIBDIR="${SYSROOT_DIR}/usr/lib/aarch64-linux-gnu/pkgconfig"
  export LIBRARY_PATH="${SYSROOT_DIR}/lib:${SYSROOT_DIR}/usr/lib:${SYSROOT_DIR}/lib/aarch64-linux-gnu:${SYSROOT_DIR}/usr/lib/aarch64-linux-gnu:${LIBRARY_PATH:-}"
  export RUSTFLAGS="-C link-arg=-Wl,-rpath-link,${SYSROOT_DIR}/lib/aarch64-linux-gnu -C link-arg=-Wl,-rpath-link,${SYSROOT_DIR}/usr/lib/aarch64-linux-gnu -C link-arg=-Wl,--dynamic-linker=/lib/aarch64-linux-gnu/ld-linux-aarch64.so.1"

  rustup target add "${TARGET}" --toolchain "${RUSTUP_TOOLCHAIN}" >/dev/null

  (
    cd "${REPO_ROOT}/yamnet-rust"
    cargo build --release --target "${TARGET}" --bin speed_pass
    cargo build --release --target "${TARGET}" --bin orangepi_live_view
    cargo build --release --target "${TARGET}" --bin max7219_boot_blink
    cargo build --release --target "${TARGET}" --bin yamnet-rust
  )
}

main() {
  if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
  fi

  need cargo
  need rustup
  need hdiutil
  need aarch64-unknown-linux-gnu-g++
  need pkg-config

  DEBUGFS_BIN="$(brew --prefix e2fsprogs)/sbin/debugfs"
  CROSS_SYSROOT="$(aarch64-unknown-linux-gnu-gcc -print-sysroot)"

  if [[ ! -f "${IMAGE_PATH}" ]]; then
    echo "missing board image at ${IMAGE_PATH}" >&2
    exit 1
  fi

  ATTACHED_IMAGE_DISK="$(attach_image)"
  IMAGE_PARTITION="${ATTACHED_IMAGE_DISK}s1"
  trap 'if [[ -n "${ATTACHED_IMAGE_DISK}" ]]; then hdiutil detach "${ATTACHED_IMAGE_DISK}" >/dev/null 2>&1 || true; fi' EXIT

  write_sysroot
  write_linker_wrapper
  build_binaries

  ls -lh \
    "${REPO_ROOT}/yamnet-rust/target/${TARGET}/release/yamnet-rust" \
    "${REPO_ROOT}/yamnet-rust/target/${TARGET}/release/speed_pass" \
    "${REPO_ROOT}/yamnet-rust/target/${TARGET}/release/orangepi_live_view" \
    "${REPO_ROOT}/yamnet-rust/target/${TARGET}/release/max7219_boot_blink"
}

main "$@"
