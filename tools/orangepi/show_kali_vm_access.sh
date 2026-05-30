#!/usr/bin/env bash
set -euo pipefail

VM_NAME="${VM_NAME:-kali-linux-2025.2-arm64.iso}"
VM_VBOX_PATH="${VM_VBOX_PATH:-}"
VBOX_REGISTRY="${VBOX_REGISTRY:-$HOME/Library/VirtualBox/VirtualBox.xml}"
VBOXMANAGE_BIN="${VBOXMANAGE_BIN:-VBoxManage}"
VM_START_TYPE="${VM_START_TYPE:-headless}"

usage() {
  cat <<EOF
Usage: $(basename "$0")

Prints the Kali VM registration path and a start command for the Orange Pi SD preseed flow.
This helper is non-interactive and avoids 'VBoxManage list vms'.

Environment overrides:
  VM_NAME         (default: ${VM_NAME})
  VM_VBOX_PATH    (optional explicit .vbox path)
  VBOX_REGISTRY   (default: ${VBOX_REGISTRY})
  VBOXMANAGE_BIN  (default: ${VBOXMANAGE_BIN})
  VM_START_TYPE   (default: ${VM_START_TYPE})
EOF
}

print_kv() {
  printf '%-18s %s\n' "$1" "$2"
}

vbox_stem_from_path() {
  local base
  base="$(basename "$1")"
  printf '%s' "${base%.vbox}"
}

list_registry_machine_paths() {
  local registry="$1"
  [[ -f "$registry" ]] || return 0
  sed -n 's/.*<MachineEntry[^>]*src="\([^"]*\)".*/\1/p' "$registry"
}

choose_registry_vm_path() {
  local registry="$1"
  local entry stem

  while IFS= read -r entry; do
    [[ -n "$entry" ]] || continue
    stem="$(vbox_stem_from_path "$entry")"
    if [[ "$stem" == "$VM_NAME" || "$entry" == *"$VM_NAME"* ]]; then
      printf '%s\n' "$entry"
      return 0
    fi
  done < <(list_registry_machine_paths "$registry")

  while IFS= read -r entry; do
    [[ -n "$entry" ]] || continue
    case "$entry" in
      *kali*|*Kali*)
        printf '%s\n' "$entry"
        return 0
        ;;
    esac
  done < <(list_registry_machine_paths "$registry")

  return 1
}

validate_vm_target() {
  local target="$1"
  if ! command -v "$VBOXMANAGE_BIN" >/dev/null 2>&1; then
    printf 'missing VBoxManage (%s)\n' "$VBOXMANAGE_BIN"
    return 1
  fi

  if "$VBOXMANAGE_BIN" showvminfo "$target" --machinereadable >/dev/null 2>&1; then
    printf 'ok\n'
    return 0
  fi

  printf 'not found in VBoxManage registry\n'
  return 1
}

main() {
  local vm_path=""
  local vm_target="$VM_NAME"
  local validation="skipped"
  local start_cmd

  if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
  fi

  if [[ -n "$VM_VBOX_PATH" ]]; then
    vm_path="$VM_VBOX_PATH"
    vm_target="$(vbox_stem_from_path "$vm_path")"
  elif [[ -f "$VBOX_REGISTRY" ]]; then
    vm_path="$(choose_registry_vm_path "$VBOX_REGISTRY" || true)"
    if [[ -n "$vm_path" ]]; then
      vm_target="$(vbox_stem_from_path "$vm_path")"
    fi
  fi

  validation="$(validate_vm_target "$vm_target" || true)"
  start_cmd="$VBOXMANAGE_BIN startvm \"$vm_target\" --type $VM_START_TYPE"

  print_kv "vm_name:" "$VM_NAME"
  print_kv "vm_target:" "$vm_target"
  print_kv "vm_path:" "${vm_path:-unresolved}"
  print_kv "registry:" "$VBOX_REGISTRY"
  print_kv "vboxmanage:" "$VBOXMANAGE_BIN"
  print_kv "validation:" "$validation"
  print_kv "start_command:" "$start_cmd"
}

main "$@"
