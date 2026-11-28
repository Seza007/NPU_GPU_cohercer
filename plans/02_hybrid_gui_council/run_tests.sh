#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TMP=$(mktemp -d)
trap 'rm -rf -- "$TMP"' EXIT
names=()
counts=()
statuses=()
details=()
failed=0

record() {
  names+=("$1")
  statuses+=("$2")
  counts+=("$3")
  details+=("$4")
  if [[ "$2" != PASS ]]; then failed=1; fi
}

syntax_log="$TMP/bash-syntax.log"
syntax_failed=0
while IFS= read -r -d '' script; do
  if ! bash -n "$script" >>"$syntax_log" 2>&1; then syntax_failed=1; fi
done < <(find "$ROOT" -type f -name '*.sh' -not -path '*/.git/*' -print0)
if ((syntax_failed)); then
  record "bash -n all scripts" FAIL "-" "$syntax_log"
else
  record "bash -n all scripts" PASS "-" ""
fi

run_suite() {
  local name=$1
  local path=$2
  local log="$TMP/$1.log"
  local count
  if (cd "$ROOT" && python3 -W error::ResourceWarning -m unittest discover -s "$path" -t .) >"$log" 2>&1; then
    count="$(sed -nE 's/^Ran ([0-9]+) tests?.*/\1/p' "$log" | tail -n 1)"
    record "$name" PASS "$count" ""
  else
    count="$(sed -nE 's/^Ran ([0-9]+) tests?.*/\1/p' "$log" | tail -n 1)"
    if [[ -z "$count" ]]; then count="-"; fi
    record "$name" FAIL "$count" "$log"
  fi
}

for package in common setup bench brain memory gate eval cvector hands gui parity hw; do
  run_suite "$package" "$package/tests"
done
run_suite integration tests

printf '\n%-24s %-8s %s\n' 'Suite' 'Tests' 'Result'
printf '%-24s %-8s %s\n' '------------------------' '--------' '------'
for i in "${!names[@]}"; do
  printf '%-24s %-8s %s\n' "${names[$i]}" "${counts[$i]}" "${statuses[$i]}"
done
if ((failed)); then
  printf '\nFailure details:\n' >&2
  for i in "${!names[@]}"; do
    if [[ "${statuses[$i]}" != PASS ]]; then
      printf '\n--- %s ---\n' "${names[$i]}" >&2
      if [[ -f "${details[$i]}" ]]; then cat "${details[$i]}" >&2; fi
    fi
  done
  exit 1
fi
