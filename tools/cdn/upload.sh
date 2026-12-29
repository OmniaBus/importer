#!/bin/sh
# Uploads to the CDN bucket (ADR 0016) with rclone. DRY RUN unless --apply is given.
#
#   upload.sh [--apply] content DIR REMOTE     immutable content-addressed tree, e.g.
#                                              upload.sh content out/cdn cdn:omniabus-cdn
#   upload.sh [--apply] check LIST REMOTE      every key in LIST (a release's .objects file)
#                                              exists on REMOTE (read-only, always runs)
#   upload.sh [--apply] object FILE REMOTEKEY  one immutable object (no bucket listing), e.g.
#                                              upload.sh object head/head.json cdn:omniabus-cdn/heads/1/<sha256>.json
#   upload.sh [--apply] pointer FILE REMOTEKEY mutable pointer, e.g.
#                                              upload.sh pointer head/head.json cdn:omniabus-cdn/latest/world-1.json
#
# Order in a release (the pointer LAST, so a failure leaves the old release live):
#   content -> check -> pointer.  Re-running resumes: identical objects are skipped.
#
# The rclone remote comes from the environment, e.g. for a remote named "cdn":
#   RCLONE_CONFIG_CDN_TYPE=s3 RCLONE_CONFIG_CDN_PROVIDER=Cloudflare
#   RCLONE_CONFIG_CDN_ENDPOINT=https://<account id>.r2.cloudflarestorage.com
#   RCLONE_CONFIG_CDN_ACCESS_KEY_ID=… RCLONE_CONFIG_CDN_SECRET_ACCESS_KEY=…
# Never put credentials on the command line (they would show up in process lists and logs).
set -eu

IMMUTABLE="Cache-Control: public, max-age=31536000, immutable, no-transform"
MUTABLE="Cache-Control: public, max-age=60, no-transform"
DRY="--dry-run"
if [ "${1:-}" = "--apply" ]; then
	DRY=""
	shift
fi
[ $# -eq 3 ] || { sed -n '2,12p' "$0" >&2; exit 2; }
MODE="$1"
SRC="$2"
DEST="$3"
# Object-scoped R2 tokens cannot create or inspect buckets: --s3-no-check-bucket.
RCLONE_OPTS="--s3-no-check-bucket --retries 5 --low-level-retries 10 --stats-one-line --stats 30s"
[ -n "$DRY" ] && [ "$MODE" != check ] && echo "DRY RUN (pass --apply to upload)" >&2

case "$MODE" in
content)
	[ -d "$SRC" ] || { echo "not a directory: $SRC" >&2; exit 2; }
	# Only the immutable content prefixes (ADR 0016 §2): never latest/ or keys/ by accident.
	stray=$(find "$SRC" -mindepth 1 -maxdepth 1 ! -name tiles ! -name manifests ! -name packs \
		! -name assets ! -name releases ! -name heads ! -name sources ! -name index ! -name catalogue \
		! -name overview ! -name attribution ! -name mirror)
	if [ -n "$stray" ]; then
		echo "refusing to upload: not a content prefix (tiles manifests packs assets releases heads sources index catalogue overview attribution mirror):" >&2
		echo "$stray" >&2
		exit 1
	fi
	# Content addressing: a file named <64 hex>.<ext> must hash to its name. (.objects lists
	# are named after the release index they belong to, sources/ after the release.)
	# One sha256sum per batch of files (a full release has ~10^5 files).
	sums=$(mktemp)
	trap 'rm -f "$sums"' EXIT
	find "$SRC" -type f -name '*.*' ! -name '*.objects' -exec sha256sum {} + > "$sums"
	bad=$(awk '{
		path = $0; sub(/^[0-9a-f]+  /, "", path)
		name = path; sub(/.*\//, "", name)
		addr = substr(name, 1, 64)
		if (substr(name, 65, 1) == "." && addr ~ /^[0-9a-f]+$/ && length(addr) == 64 && addr != $1)
			print "hash mismatch: " path " (content " $1 ")"
	}' "$sums")
	if [ -n "$bad" ]; then
		echo "$bad" >&2
		echo "refusing to upload: content does not match its address" >&2
		exit 1
	fi
	# --immutable: identical objects are skipped, a different object under the same key is an
	# error and is never overwritten. --checksum compares MD5 (rclone stores it for multipart).
	# --fast-list: one recursive listing instead of one per directory (Class A operations).
	# shellcheck disable=SC2086
	rclone copy $DRY $RCLONE_OPTS --fast-list --immutable --checksum --transfers 16 --checkers 32 \
		--header-upload "$IMMUTABLE" "$SRC" "$DEST"
	;;
object)
	[ -f "$SRC" ] || { echo "no such file: $SRC" >&2; exit 2; }
	name=${DEST##*/}
	addr=$(printf '%s' "$name" | sed -n 's/^\([0-9a-f]\{64\}\)\..*/\1/p')
	if [ -n "$addr" ] && [ "$addr" != "$(sha256sum "$SRC" | cut -d' ' -f1)" ]; then
		echo "refusing to upload: $SRC does not hash to $name" >&2
		exit 1
	fi
	# shellcheck disable=SC2086
	rclone copyto $DRY $RCLONE_OPTS --immutable --checksum --header-upload "$IMMUTABLE" "$SRC" "$DEST"
	;;
check)
	[ -f "$SRC" ] || { echo "no such objects list: $SRC" >&2; exit 2; }
	tmp=$(mktemp -d)
	trap 'rm -rf "$tmp"' EXIT
	# Listed into a file first: in a pipeline a listing error would be masked by sort.
	# shellcheck disable=SC2086
	rclone lsf -R --fast-list --files-only $RCLONE_OPTS "$DEST" > "$tmp/listing"
	sort -u "$tmp/listing" > "$tmp/have"
	grep -v '^$' "$SRC" | sort -u > "$tmp/need"
	comm -23 "$tmp/need" "$tmp/have" > "$tmp/missing"
	if [ -s "$tmp/missing" ]; then
		echo "missing on $DEST ($(wc -l < "$tmp/missing") objects):" >&2
		head -n 20 "$tmp/missing" >&2
		exit 1
	fi
	echo "all $(wc -l < "$tmp/need") objects present"
	;;
pointer)
	[ -f "$SRC" ] || { echo "no such file: $SRC" >&2; exit 2; }
	case "$DEST" in
	*/latest/*|*/v0/index.json|*/v0/index.json.sig|*/keys/revocations.json) ;;
	*) echo "not a mutable pointer key: $DEST (latest/*, v0/index.json[.sig], keys/revocations.json)" >&2; exit 2 ;;
	esac
	# shellcheck disable=SC2086
	rclone copyto $DRY $RCLONE_OPTS --header-upload "$MUTABLE" "$SRC" "$DEST"
	;;
*)
	echo "unknown mode: $MODE" >&2
	exit 2
	;;
esac
