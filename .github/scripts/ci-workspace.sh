#!/bin/bash
# Per-run scratch directory for HybridMetal's self-hosted CI job.
#
# prepare creates ${GITHUB_WORKSPACE}/.hybrid-metal-ci/${HYBRID_METAL_RUN_SCOPE}
# and publishes its subpaths through GITHUB_ENV. cleanup deletes that directory,
# the checkout-local .build and .swiftpm directories this job may have written,
# and any simulator device whose UDID this run recorded in simulator-udids.
# cleanup always exits 0.
#
# Scope is one path segment (run id, run attempt, platform). Paths are resolved
# and must stay inside the workspace. Simulator cleanup deletes recorded UUIDs
# one at a time, and only those UUIDs. The script runs as the runner user.

prepare() {
  workspace_real=$(cd "${GITHUB_WORKSPACE}" && pwd -P) || {
    printf '%s\n' "ci-workspace: cannot resolve GITHUB_WORKSPACE" >&2
    exit 1
  }
  scope=$(require_scope) || exit 1
  if [[ -z "${GITHUB_ENV:-}" ]]; then
    printf '%s\n' "ci-workspace: GITHUB_ENV is required for prepare" >&2
    exit 1
  fi

  parent="${workspace_real}/.hybrid-metal-ci"
  if [[ -L "${parent}" ]]; then
    printf '%s\n' "ci-workspace: refusing symlink at ${parent}" >&2
    exit 1
  fi

  scratch="${parent}/${scope}"
  if [[ -L "${scratch}" ]]; then
    printf '%s\n' "ci-workspace: refusing symlink at ${scratch}" >&2
    exit 1
  fi

  mkdir -p \
    "${scratch}/spm" \
    "${scratch}/spm-cache" \
    "${scratch}/spm-config" \
    "${scratch}/spm-security" \
    "${scratch}/derived" \
    "${scratch}/source-packages" \
    "${scratch}/package-cache" \
    "${scratch}/tmp" \
    "${scratch}/module-cache" || {
    printf '%s\n' "ci-workspace: cannot create ${scratch}" >&2
    exit 1
  }

  scratch_real=$(cd "${scratch}" && pwd -P) || {
    printf '%s\n' "ci-workspace: cannot resolve ${scratch}" >&2
    exit 1
  }
  if [[ "${scratch_real}" != "${workspace_real}/.hybrid-metal-ci/${scope}" ]]; then
    printf '%s\n' "ci-workspace: scratch resolved outside the workspace (${scratch_real})" >&2
    exit 1
  fi

  printf 'scope=%s\n' "${scope}" > "${scratch}/.hybrid-metal-ci-owned"
  cat > "${scratch}/simulator-udids" <<'EOF'
# Simulator UUIDs this run created, one per line.
# cleanup deletes these devices and no others.
EOF

  append_env HYBRID_METAL_SCRATCH "${scratch_real}"
  append_env HYBRID_METAL_SPM_SCRATCH "${scratch_real}/spm"
  append_env HYBRID_METAL_SPM_CACHE "${scratch_real}/spm-cache"
  append_env HYBRID_METAL_SPM_CONFIG "${scratch_real}/spm-config"
  append_env HYBRID_METAL_SPM_SECURITY "${scratch_real}/spm-security"
  append_env HYBRID_METAL_DERIVED "${scratch_real}/derived"
  append_env HYBRID_METAL_SOURCE_PACKAGES "${scratch_real}/source-packages"
  append_env HYBRID_METAL_PACKAGE_CACHE "${scratch_real}/package-cache"
  append_env HYBRID_METAL_TMP "${scratch_real}/tmp"
  append_env HYBRID_METAL_MODULE_CACHE "${scratch_real}/module-cache"
  printf '%s\n' "ci-workspace: prepared ${scratch_real}"
}

# cleanup always exits 0, including when the scratch directory is absent or a
# removal command fails.
cleanup() {
  cleanup_body || printf '%s\n' "ci-workspace: cleanup error ignored"
  exit 0
}

cleanup_body() {
  if [[ -z "${GITHUB_WORKSPACE:-}" || ! -d "${GITHUB_WORKSPACE}" ]]; then
    printf '%s\n' "ci-workspace: no workspace; nothing to clean"
    return 0
  fi
  workspace_real=$(cd "${GITHUB_WORKSPACE}" && pwd -P) || {
    printf '%s\n' "ci-workspace: cannot resolve workspace; nothing to clean"
    return 0
  }
  scope=$(require_scope) || {
    printf '%s\n' "ci-workspace: refusing cleanup for an unsafe scope"
    return 0
  }

  scratch="${workspace_real}/.hybrid-metal-ci/${scope}"
  if [[ -L "${scratch}" || -L "${workspace_real}/.hybrid-metal-ci" ]]; then
    printf '%s\n' "ci-workspace: refusing to follow a symlink at ${scratch}"
    return 0
  fi
  if [[ ! -d "${scratch}" ]]; then
    printf '%s\n' "ci-workspace: no scratch directory at ${scratch}"
    return 0
  fi

  scratch_real=$(cd "${scratch}" && pwd -P) || {
    printf '%s\n' "ci-workspace: cannot resolve scratch; not deleting"
    return 0
  }
  if [[ "${scratch_real}" != "${workspace_real}/.hybrid-metal-ci/${scope}" ]]; then
    printf '%s\n' "ci-workspace: scratch resolved outside the workspace; not deleting"
    return 0
  fi

  marker="${scratch_real}/.hybrid-metal-ci-owned"
  if [[ ! -f "${marker}" ]]; then
    printf '%s\n' "ci-workspace: missing ownership marker; not deleting"
    return 0
  fi
  owned=$(head -n 1 "${marker}") || owned=""
  if [[ "${owned}" != "scope=${scope}" ]]; then
    printf '%s\n' "ci-workspace: ownership marker does not match this run; not deleting"
    return 0
  fi

  delete_recorded_simulators "${scratch_real}/simulator-udids"
  remove_tree "${scratch_real}"
  remove_workspace_child "${workspace_real}" ".build"
  remove_workspace_child "${workspace_real}" ".swiftpm"
  return 0
}

require_scope() {
  scope="${HYBRID_METAL_RUN_SCOPE:-}"
  if [[ -z "${scope}" || "${scope}" == "." || "${scope}" == ".." ]]; then
    printf '%s\n' "ci-workspace: HYBRID_METAL_RUN_SCOPE must be a single path segment" >&2
    return 1
  fi
  case "${scope}" in
    *[!A-Za-z0-9._-]*)
      printf '%s\n' "ci-workspace: HYBRID_METAL_RUN_SCOPE contains unexpected characters" >&2
      return 1
      ;;
  esac
  printf '%s\n' "${scope}"
}

append_env() {
  printf '%s=%s\n' "$1" "$2" >> "${GITHUB_ENV}"
}

delete_recorded_simulators() {
  list="$1"
  if [[ ! -f "${list}" ]]; then
    return 0
  fi
  while IFS= read -r udid || [[ -n "${udid}" ]]; do
    case "${udid}" in
      ""|\#*) continue ;;
    esac
    if [[ ! "${udid}" =~ ^[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$ ]]; then
      printf '%s\n' "ci-workspace: skipping non-UUID simulator id"
      continue
    fi
    if [[ "${HYBRID_METAL_CI_DRY_RUN:-}" == "1" ]]; then
      printf '%s\n' "ci-workspace: dry-run simctl delete ${udid}"
      continue
    fi
    if ! command -v xcrun >/dev/null 2>&1; then
      printf '%s\n' "ci-workspace: xcrun unavailable; leaving simulator ${udid}"
      continue
    fi
    xcrun simctl delete "${udid}" || printf '%s\n' "ci-workspace: simctl delete failed for ${udid} (ignored)"
  done < "${list}"
}

remove_tree() {
  target="$1"
  if [[ -z "${target}" || "${target}" == "/" || "${target}" == "${workspace_real}" ]]; then
    printf '%s\n' "ci-workspace: refusing to remove ${target}"
    return 0
  fi
  # Quoted prefix so characters in the workspace path stay literal.
  if [[ "${target}" != "${workspace_real}/.hybrid-metal-ci/"* ]]; then
    printf '%s\n' "ci-workspace: refusing to remove ${target}"
    return 0
  fi
  if [[ "${HYBRID_METAL_CI_DRY_RUN:-}" == "1" ]]; then
    printf '%s\n' "ci-workspace: dry-run rm -rf ${target}"
    return 0
  fi
  rm -rf "${target}" || printf '%s\n' "ci-workspace: failed to remove ${target} (ignored)"
}

remove_workspace_child() {
  root="$1"
  name="$2"
  case "${name}" in
    .build|.swiftpm) ;;
    *)
      printf '%s\n' "ci-workspace: refusing to remove child ${name}"
      return 0
      ;;
  esac
  target="${root}/${name}"
  if [[ ! -e "${target}" && ! -L "${target}" ]]; then
    return 0
  fi
  if [[ -L "${target}" ]]; then
    # Drop the symlink itself. Do not walk a link that points outside the
    # workspace.
    if [[ "${HYBRID_METAL_CI_DRY_RUN:-}" == "1" ]]; then
      printf '%s\n' "ci-workspace: dry-run rm symlink ${target}"
      return 0
    fi
    rm -f "${target}" || printf '%s\n' "ci-workspace: failed to remove symlink ${target} (ignored)"
    return 0
  fi
  if [[ "${HYBRID_METAL_CI_DRY_RUN:-}" == "1" ]]; then
    printf '%s\n' "ci-workspace: dry-run rm -rf ${target}"
    return 0
  fi
  rm -rf "${target}" || printf '%s\n' "ci-workspace: failed to remove ${target} (ignored)"
}

command_name="${1:-}"
case "${command_name}" in
  prepare) prepare ;;
  cleanup) cleanup ;;
  *)
    printf '%s\n' "usage: ci-workspace.sh prepare|cleanup" >&2
    exit 2
    ;;
esac
