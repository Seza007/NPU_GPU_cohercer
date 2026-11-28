#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"

if [[ ! -f "$ROOT/VERSION" ]]; then
  printf 'build.sh: missing %s\n' "$ROOT/VERSION" >&2
  exit 1
fi
VERSION=$(tr -d '[:space:]' < "$ROOT/VERSION")
if [[ -z "$VERSION" ]]; then
  printf 'build.sh: VERSION is empty\n' >&2
  exit 1
fi

DIST="$ROOT/dist"
NAME="local-admin-agent-$VERSION"
ARCHIVE="$DIST/$NAME.tar.gz"

BUILD_TMP=$(mktemp -d -t laa-build.XXXXXX)

mkdir -p "$DIST"

cleanup() {
  rm -rf -- "$BUILD_TMP"
}
trap cleanup EXIT

# Bound the test run at 4,000,000 KiB (about 3.8 GiB) of virtual memory.
if ! ulimit -v 4000000; then
  printf 'build.sh: could not set the virtual-memory limit\n' >&2
  exit 1
fi

bash "$ROOT/run_tests.sh"

STAGE="$BUILD_TMP/stage"
ARCHIVE_TMP="$BUILD_TMP/$NAME.tar.gz"
mkdir -p "$STAGE/$NAME"

tar -C "$ROOT" \
  --exclude='./dist' \
  --exclude='./dist/*' \
  --exclude='./dist/**' \
  --exclude='./.git' \
  --exclude='*/.git' \
  --exclude='./.build-tmp' \
  --exclude='./.build-tmp/*' \
  --exclude='./hw/logs' \
  --exclude='./hw/logs/*' \
  --exclude='__pycache__' \
  --exclude='*/__pycache__' \
  --exclude='*.pyc' \
  --exclude='*.sqlite' \
  --exclude='*.sqlite3' \
  --exclude='*.sqlite-*' \
  --exclude='*.db' \
  --exclude='*.db-*' \
  -cf - . | tar -C "$STAGE/$NAME" -xf -

tar -C "$STAGE" -czf "$ARCHIVE_TMP" "$NAME"
mv -f "$ARCHIVE_TMP" "$ARCHIVE"

(
  cd "$DIST"
  sha256sum "$NAME.tar.gz" > SHA256SUMS
)

printf 'Built %s\n' "$ARCHIVE"
printf 'Wrote %s\n' "$DIST/SHA256SUMS"
