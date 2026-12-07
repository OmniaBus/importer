#!/bin/sh
# Uploads a head and then switches the pointer to it (ADR 0016 §4, steps 3 and 5).
#
#   switch_head.sh DIR REMOTE json   phase 1: pointer latest/world-<major>.json = DIR/head.json
#   switch_head.sh DIR REMOTE sig    phase 2: pointer latest/world-<major>.sig = DIR/head.json.sig
#   switch_head.sh DIR REMOTE index  ADR 0019: pointer latest/index-<major>.json = DIR/head.json
#   (REMOTE e.g. cdn:omniabus-cdn)
#
# Uses MAJOR (format major, default 1). The pointer is written last, so a failure leaves the
# previous head live.
set -eu
[ $# -eq 3 ] || { echo "usage: switch_head.sh DIR REMOTE json|sig|index" >&2; exit 2; }
DIR="$1"
REMOTE="$2"
MAJOR="${MAJOR:-1}"
case "$3" in
json) POINTER="$DIR/head.json"; KEY="latest/world-$MAJOR.json" ;;
sig) POINTER="$DIR/head.json.sig"; KEY="latest/world-$MAJOR.sig" ;;
index) POINTER="$DIR/head.json"; KEY="latest/index-$MAJOR.json" ;;
*) echo "pointer kind must be json, sig or index" >&2; exit 2 ;;
esac
[ -f "$POINTER" ] || { echo "missing $POINTER" >&2; exit 2; }
here=$(dirname "$0")
sha=$(sha256sum "$DIR/head.json" | cut -d' ' -f1)
# A single object: no listing of the bucket (copy --fast-list would list all of it).
"$here/upload.sh" --apply object "$DIR/head.json" "$REMOTE/heads/$MAJOR/$sha.json"
"$here/upload.sh" --apply pointer "$POINTER" "$REMOTE/$KEY"
