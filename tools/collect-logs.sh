#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright 2026 bbport contributors
# SPDX-License-Identifier: GPL-2.0-or-later
#
# Build one archive for a support issue: the newest logs, version/commit, hardware, distribution
# and the port's settings. It never starts the game and never copies saves, game files, shader
# caches or the launcher's settings.json. Home paths are replaced with ~ and common secret keys
# are redacted before the files are packed.
set -euo pipefail

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
root=$(CDPATH= cd -- "$script_dir/.." && pwd)

data=${BB_DATA_DIR:-$root}
out_dir=$PWD
max_logs=8
max_bytes=$((20 * 1024 * 1024))
with_hardware=1
extra_log_dirs=()

usage() {
    cat <<'EOF'
Usage: tools/collect-logs.sh [options]

Collect the newest logs, version/commit, hardware and settings into one .tar.gz for an issue.

Options:
  --data-dir DIR   the port's data directory (default: BB_DATA_DIR, else the checkout/package)
  --log-dir DIR    add a directory with logs (may be given more than once)
  --out DIR        where to write the archive (default: the current directory)
  --max-logs N     how many of the newest log files to keep (default: 8)
  --no-hardware    skip lspci, vulkaninfo and nvidia-smi
  -h, --help       show this help

The archive prints its path on the last line. Saves, user/, game files, shader caches and the
launcher's settings.json are not collected.
EOF
}

while (( $# )); do
    case $1 in
        --data-dir)
            [[ $# -ge 2 ]] || { echo "collect-logs: --data-dir needs a value" >&2; exit 2; }
            data=$2
            shift 2
            ;;
        --log-dir)
            [[ $# -ge 2 ]] || { echo "collect-logs: --log-dir needs a value" >&2; exit 2; }
            extra_log_dirs+=("$2")
            shift 2
            ;;
        --out)
            [[ $# -ge 2 ]] || { echo "collect-logs: --out needs a value" >&2; exit 2; }
            out_dir=$2
            shift 2
            ;;
        --max-logs)
            [[ $# -ge 2 ]] || { echo "collect-logs: --max-logs needs a value" >&2; exit 2; }
            max_logs=$2
            shift 2
            ;;
        --no-hardware)
            with_hardware=0
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "collect-logs: unknown option '$1' (see --help)" >&2
            exit 2
            ;;
    esac
done

[[ $max_logs =~ ^[1-9][0-9]*$ ]] || { echo "collect-logs: --max-logs must be a positive number" >&2; exit 2; }

if [[ -d $data ]]; then
    data=$(CDPATH= cd -- "$data" && pwd)
else
    echo "collect-logs: data directory '$data' does not exist; using it as a label only" >&2
fi
mkdir -p -- "$out_dir"
out_dir=$(CDPATH= cd -- "$out_dir" && pwd)

tmp=$(mktemp -d "${TMPDIR:-/tmp}/bine-support.XXXXXX")
archive=
archive_final=0
cleanup() {
    rm -rf -- "$tmp"
    if [[ -n ${archive:-} && ${archive_final:-0} != 1 ]]; then
        rm -f -- "$archive"
    fi
}
trap cleanup EXIT
umask 077
mkdir -p -- "$tmp/logs" "$tmp/system" "$tmp/config"

# Replace the user's home directory and redact values of keys that usually hold credentials.
# The archive is public; a custom variable with a secret still has to be removed by hand.
sanitize() {
    local -a args=(-E)
    if [[ -n ${HOME:-} ]]; then
        local home_re
        home_re=$(printf '%s' "$HOME" | sed 's/[][\\.^$*+?(){}|]/\\&/g')
        args+=(-e "s|$home_re|~|g")
    fi
    args+=(
        -e 's/([A-Za-z0-9_.]*(password|passwd|token|secret|npid|online_id)[A-Za-z0-9_.]*)=[^[:space:]]*/\1=<redacted>/Ig'
        -e 's/([A-Za-z0-9_.]*trophy_key)=[^[:space:]]*/\1=<redacted>/Ig'
        -e 's/([A-Za-z0-9_.]*extra_env)=.*/\1=<redacted>/Ig'
    )
    sed "${args[@]}"
}

declare -A seen_dirs=()
log_dirs=()
add_log_dir() {
    local dir=$1 resolved=
    [[ -d $dir ]] || return 0
    resolved=$(CDPATH= cd -- "$dir" && pwd -P) || return 0
    [[ -n ${seen_dirs[$resolved]:-} ]] && return 0
    seen_dirs[$resolved]=1
    log_dirs+=("$resolved")
}

for dir in "${extra_log_dirs[@]}"; do
    add_log_dir "$dir"
done
add_log_dir "$data/logs"
add_log_dir "$root/logs"
add_log_dir "$data/out"
add_log_dir "$root/out"

# Newest .log/.txt/.csv files from all known log directories, without duplicates and without
# following symlinks. The mtime is the first field; the rest is the path.
mapfile -d '' candidates < <(
    for dir in "${log_dirs[@]}"; do
        find "$dir" -maxdepth 1 -type f \
            \( -name '*.log' -o -name '*.txt' -o -name '*.csv' \) \
            ! -name '*-test.log' ! -name 'gpu-cmake.log' ! -name 'gpu-build.log' \
            ! -name 'gpu-tests-build.log' ! -name 'build.log' \
            -printf '%T@ %p\0' 2>/dev/null || true
    done |
        sort -z -rn |
        sed -z -n "1,${max_logs}p" |
        cut -z -d' ' -f2-
)

declare -A used_names=()
log_count=0
log_build_line=
for src in "${candidates[@]}"; do
    [[ -f $src ]] || continue
    # The candidates are newest first: the first log that starts with the identity line names
    # the build that ran. Read it here, before the sanitized copy loses the original mtime.
    if [[ -z $log_build_line ]]; then
        IFS= read -r first_line < "$src" || true
        [[ ${first_line:-} == bine\ * ]] && log_build_line=$first_line
    fi
    base=$(basename -- "$src")
    rel="logs/$base"
    if [[ -n ${used_names[$rel]:-} ]]; then
        if [[ $base == *.* ]]; then
            stem=${base%.*}
            ext=${base##*.}
        else
            stem=$base
            ext=
        fi
        n=2
        while :; do
            if [[ -n $ext ]]; then
                rel="logs/${stem}-${n}.${ext}"
            else
                rel="logs/${stem}-${n}"
            fi
            [[ -z ${used_names[$rel]:-} ]] && break
            n=$((n + 1))
        done
    fi
    used_names[$rel]=1

    size=$(stat -c %s -- "$src" 2>/dev/null || printf '0')
    if (( size > max_bytes )); then
        {
            printf '[collect-logs] only the last %s bytes of %s are included (file is %s bytes)\n' \
                "$max_bytes" "$base" "$size"
            tail -c "$max_bytes" -- "$src"
        } | sanitize > "$tmp/$rel"
    else
        sanitize < "$src" > "$tmp/$rel"
    fi
    log_count=$((log_count + 1))
done

if (( log_count == 0 )); then
    if (( ${#log_dirs[@]} == 0 )); then
        echo "collect-logs: no log directories found; the archive will have no logs." >&2
    else
        echo "collect-logs: no logs found in ${log_dirs[*]}; the archive will have no logs." >&2
    fi
    echo "collect-logs: run the game once with BB_SAVE_LOG=1 (or enable the launcher's log switch), reproduce, then run this again." >&2
fi

# The build's identity: the first line every log starts with (scripts/build_identity.py). A
# packaged build has build-id next to run.sh; a checkout has it in out/.
# A manifest's first line is trusted only when its signature verifies: an edited or damaged
# official mark must be shown as unofficial, as run.sh and run.py do (SUPPORT.md).
python=$(command -v python3 || true)
if [[ -z $python ]]; then
    for candidate in /nix/store/*-python3-*/bin/python3; do
        if [[ -x $candidate ]]; then python=$candidate; break; fi
    done
fi
identity_helper=$root/scripts/build_identity.py
build_identity_line() {
    local file=$1 line=
    if [[ -n $python && -f $identity_helper ]]; then
        # The helper parses the manifest and downgrades an invalid official mark; its own first
        # line rules out CRLF, trailing spaces and an empty file.
        line=$("$python" "$identity_helper" line --root "$root" --file "$file" --checkout 2>/dev/null) || line=
    fi
    [[ -n $line ]] || line="bine $(head -n 1 "$root/VERSION" 2>/dev/null || printf 'unknown') (unknown) unofficial build (fork/self-built)"
    printf '%s\n' "$line"
}
build_line=
for candidate in "$data/build-id" "$root/build-id" "$root/out/build-id"; do
    if [[ -f $candidate ]]; then
        build_line=$(build_identity_line "$candidate")
        break
    fi
done
# A collected log's first line is the build that actually ran (the package's manifest may not be
# reachable from a checkout while the game ran from an AppImage); the newest such log wins over
# the file above. The manifest itself is archived for a signature check.
if [[ -n $log_build_line ]]; then build_line=$log_build_line; fi
if [[ -z $build_line ]]; then
    build_line="bine $(head -n 1 "$root/VERSION" 2>/dev/null || printf 'unknown') (unknown) unofficial build (fork/self-built)"
fi

summary_raw=$tmp/summary.raw
{
    printf 'bine support archive\n'
    printf 'created: %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    printf 'collector: tools/collect-logs.sh\n'
    printf 'root: %s\n' "$root"
    printf 'data directory: %s\n' "$data"
    printf 'version: %s\n' "$(head -n 1 "$root/VERSION" 2>/dev/null || printf 'unknown')"
    printf 'build: %s\n' "$build_line"
    if git -C "$root" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        printf 'git commit: %s\n' "$(git -C "$root" rev-parse HEAD 2>/dev/null || printf 'unknown')"
        printf 'git describe: %s\n' "$(git -C "$root" describe --always --dirty 2>/dev/null || printf 'unknown')"
        printf 'git branch: %s\n' "$(git -C "$root" branch --show-current 2>/dev/null || printf 'unknown')"
        printf 'git changed files: %s\n' "$(git -C "$root" status --porcelain 2>/dev/null | wc -l)"
    else
        printf 'git: not a checkout\n'
    fi
    printf 'logs included: %s\n' "$log_count"
    printf 'log directories: %s\n' "${log_dirs[*]:-none}"
    printf 'home paths in collected text are replaced with ~; common secret keys are redacted; saves, game files, the user directory and shader caches are not collected.\n'
} > "$summary_raw"
sanitize < "$summary_raw" > "$tmp/summary.txt"
rm -f -- "$summary_raw"

system_raw=$tmp/system/system.raw
{
    printf '== uname ==\n'
    uname -a 2>&1 || true
    printf '\n== os-release ==\n'
    cat /etc/os-release 2>/dev/null || printf 'not found\n'
    if command -v nixos-version >/dev/null 2>&1; then
        printf '\n== nixos ==\n'
        nixos-version 2>&1 || true
    fi
    printf '\n== session ==\n'
    printf 'XDG_SESSION_TYPE=%s\n' "${XDG_SESSION_TYPE:-unknown}"
    printf 'XDG_CURRENT_DESKTOP=%s\n' "${XDG_CURRENT_DESKTOP:-unknown}"
    printf 'WAYLAND_DISPLAY=%s\n' "${WAYLAND_DISPLAY:-unset}"
    printf 'DISPLAY=%s\n' "${DISPLAY:-unset}"
    printf '\n== cpu ==\n'
    if command -v lscpu >/dev/null 2>&1; then
        lscpu 2>&1 || true
    else
        grep -m1 'model name' /proc/cpuinfo 2>/dev/null || true
        nproc 2>/dev/null || true
    fi
    printf '\n== memory ==\n'
    free -h 2>/dev/null || true

    if (( with_hardware )); then
        printf '\n== pci gpu ==\n'
        if command -v lspci >/dev/null 2>&1; then
            lspci -nnk 2>/dev/null |
                awk 'BEGIN { RS = ""; ORS = "\n\n" } /VGA|3D|Display/' || true
        else
            printf 'lspci not found\n'
        fi
        printf '\n== vulkaninfo --summary ==\n'
        if command -v vulkaninfo >/dev/null 2>&1; then
            if command -v timeout >/dev/null 2>&1; then
                timeout 20 vulkaninfo --summary 2>&1 || printf 'vulkaninfo failed or timed out\n'
            else
                vulkaninfo --summary 2>&1 || true
            fi
        else
            printf 'vulkaninfo not found\n'
        fi
        printf '\n== nvidia-smi ==\n'
        if command -v nvidia-smi >/dev/null 2>&1; then
            nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1 || true
        else
            printf 'nvidia-smi not found\n'
        fi
    fi
} > "$system_raw"
sanitize < "$system_raw" > "$tmp/system/system.txt"
rm -f -- "$system_raw"

copy_config() {
    local src=$1 name=$2
    [[ -f $src ]] || return 0
    [[ -e $tmp/config/$name ]] && return 0
    sanitize < "$src" > "$tmp/config/$name"
}
copy_config "${BB_CONFIG:-$data/bbport.ini}" bbport.ini
copy_config "$data/bbport.ini" bbport.ini
copy_config "${BB_MODS_CONFIG:-$data/mods.json}" mods.json
copy_config "$data/mods.last" mods.last
copy_config "${BB_MODS_DIR:-$data/mods}/enabled.toml" mods-enabled.toml
copy_config "${BB_PATCHES_CONFIG:-$data/patches.json}" patches.json
# The signed manifest (scripts/build_identity.py); its first line is in summary.txt.
copy_config "$data/build-id" build-id
copy_config "$root/build-id" build-id
copy_config "$root/out/build-id" build-id

cat > "$tmp/README.txt" <<'EOF'
bine support archive
====================

Contents:
  summary.txt      version, git commit, data directory, number of logs
  system/          OS, kernel, CPU, memory, GPU, Vulkan and session information
  logs/            the newest log, crash and frame-statistics files found
  config/          bbport.ini, mods.json, mods.last, mods-enabled.toml, patches.json and
                   build-id (the signed build manifest, when there is one)

Privacy: home paths in the collected text files are replaced with ~. Values of common secret
keys (password/passwd/token/secret/npid/online_id, trophy_key and extra_env) are redacted.
Saves, the user directory, game files, the launcher's settings.json and shader caches are not
collected. Review summary.txt and config/ before posting; the collector cannot know about a
secret placed in a custom BB_* variable.

Attach the whole .tar.gz to the issue. Do not paste game files, keys or saves.
EOF

stamp=$(date '+%Y%m%d-%H%M%S')
archive=$(mktemp "$out_dir/bine-support-$stamp-XXXXXX.tar.gz")
chmod 600 -- "$archive"
if ! (command -v tar >/dev/null 2>&1 && command -v gzip >/dev/null 2>&1 &&
      tar --owner=0 --group=0 --numeric-owner -czf "$archive" -C "$tmp" . 2>/dev/null); then
    if [[ -n $python ]]; then
        "$python" - "$tmp" "$archive" <<'PY'
import os, sys, tarfile
src, dst = sys.argv[1], sys.argv[2]
def clean(ti):
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = ""
    return ti
with tarfile.open(dst, "w:gz") as tf:
    tf.add(src, arcname=".", filter=clean)
PY
    else
        tar --owner=0 --group=0 --numeric-owner -czf "$archive" -C "$tmp" .
    fi
fi
archive_final=1

printf 'Log archive: %s\n' "$archive"
