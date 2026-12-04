#!/bin/sh
# Determines what is live (ADR 0016 §4): the newest validly signed head among
#   DIR/artifact/head.json   the last head this workflow signed (last_head.sh)
#   DIR/live/head.json       the head the bucket's pointer names
# and writes DIR/floor.json ({"file", "release", "generated"}; release 0 = none valid) and
# DIR/pointer ("1" if latest/world-<major>.sig exists, else "0") and DIR/unsigned_release (the
# release of a phase-1 latest/world-<major>.json, else 0). A replayed older head can never win;
# a forged one, or one whose certificate is no longer valid, is ignored for the bucket copy. Needs keys/root.pub (+ keys/revocations.json if any).
#
#   live_head.sh DIR REMOTE      e.g. live_head.sh state cdn:omniabus-cdn
set -eu
[ $# -eq 2 ] || { echo "usage: live_head.sh DIR REMOTE" >&2; exit 2; }
DIR="$1"
REMOTE="$2"
MAJOR="${MAJOR:-1}"
here=$(dirname "$0")
mkdir -p "$DIR/live"
"$here/last_head.sh" "$DIR/artifact"
# Unverified release of the workflow's own last head (a floor for `recover`).
echo 0 > "$DIR/own_release_raw"
if [ -f "$DIR/artifact/head.json" ]; then
	python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["release"]))' \
		"$DIR/artifact/head.json" > "$DIR/own_release_raw" 2>/dev/null || echo 0 > "$DIR/own_release_raw"
fi
# Listing errors abort (captured outside any condition, so set -e sees them); only a pointer
# that is really absent counts as "nothing published". (S3 lists an absent prefix as empty,
# other backends report an error: list the top first.)
top=$(rclone lsf --s3-no-check-bucket --dirs-only "$REMOTE")
names=""
if printf '%s\n' "$top" | grep -qx 'latest/'; then
	names=$(rclone lsf --s3-no-check-bucket --files-only "$REMOTE/latest/")
fi
# The last unsigned (phase 1) release, if any: the first signed release must be higher.
echo 0 > "$DIR/unsigned_release"
echo 0 > "$DIR/live_release_raw"
if printf '%s\n' "$names" | grep -qx "world-$MAJOR.json"; then
	rclone cat --s3-no-check-bucket "$REMOTE/latest/world-$MAJOR.json" > "$DIR/unsigned_pointer.json"
	# Unverified content: garbage or an implausible number counts as "none" (with a warning)
	# instead of blocking every publish; transport errors above still abort.
	python3 - "$DIR/unsigned_pointer.json" > "$DIR/unsigned_release" <<'PY'
import json, sys
try:
    release = int(json.load(open(sys.argv[1], "rb"))["release"])
except Exception:
    release = 0
if not 1 <= release <= 2_000_000_000:
    print("::warning::latest/world-<major>.json is unreadable or out of range: ignored", file=sys.stderr)
    release = 0
print(release)
PY
fi
if printf '%s\n' "$names" | grep -qx "world-$MAJOR.sig"; then
	echo 1 > "$DIR/pointer"
	rclone copyto --s3-no-check-bucket "$REMOTE/latest/world-$MAJOR.sig" "$DIR/live/head.json.sig"
	# Pointer content is untrusted: unreadable or naming a missing head = ignored (and restored
	# by the re-sign job); transport errors abort.
	sha=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["sha256"])' "$DIR/live/head.json.sig" 2>/dev/null || true)
	case "$sha" in
	*[!0-9a-f]*|"") echo "::warning::live pointer is unreadable" ;;
	*)
		# Captured outside the condition: a listing error must abort, not read as "missing".
		heads=$(rclone lsf --s3-no-check-bucket --files-only --include "$sha.json" "$REMOTE/heads/$MAJOR/")
		if printf '%s\n' "$heads" | grep -qx "$sha.json"; then
			rclone copyto --s3-no-check-bucket "$REMOTE/heads/$MAJOR/$sha.json" "$DIR/live/head.json"
			# Unverified release number, only for an explicit recovery (`recover` input).
			python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["release"]))' \
				"$DIR/live/head.json" > "$DIR/live_release_raw" 2>/dev/null || echo 0 > "$DIR/live_release_raw"
		else
			echo "::warning::live pointer names a missing head $sha"
		fi
		;;
	esac
else
	echo 0 > "$DIR/pointer"
fi
set -- --root-key "$(cat keys/root.pub)" --major "$MAJOR"
[ -f keys/revocations.json ] && set -- "$@" --revocations keys/revocations.json
python3 "$here/omnia_cdn.py" head-floor --trusted "$DIR/artifact/head.json" --live "$DIR/live/head.json" "$@" > "$DIR/floor.json"
cat "$DIR/floor.json"
