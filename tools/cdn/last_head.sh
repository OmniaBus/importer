#!/bin/sh
# Downloads the `world-head` artifact of this workflow's newest qualifying run into DIR
# (DIR/head.json + head.json.sig). Leaves DIR without head.json if no run has one.
#
#   last_head.sh DIR        in GitHub Actions (needs GH_TOKEN with actions: read)
#
# Only runs of THIS repository on main started by `schedule` or `workflow_dispatch` count:
# `pull_request` runs (also from forks whose branch happens to be called main) run the PR's
# version of the workflow and must never supply a head. The caller still verifies the head
# (omnia_cdn.py head-floor) — this is a source, not a proof. Any API error aborts: falling
# back to an older run would re-sign an older release.
set -eu
[ $# -eq 1 ] || { echo "usage: last_head.sh DIR" >&2; exit 2; }
DIR="$1"
mkdir -p "$DIR"
R="$GITHUB_REPOSITORY"
workflow=$(basename "${GITHUB_WORKFLOW_REF%@*}")
ids=$(gh api "repos/$R/actions/workflows/$workflow/runs?branch=main&status=completed&per_page=50" \
	--jq ".workflow_runs[] | select((.event == \"schedule\" or .event == \"workflow_dispatch\")
		and .head_branch == \"main\" and .head_repository.full_name == \"$R\") | .id")
for id in $ids; do
	n=$(gh api "repos/$R/actions/runs/$id/artifacts?name=world-head" \
		--jq '[.artifacts[] | select(.expired == false)] | length')
	[ "$n" -gt 0 ] || continue
	gh run download "$id" --repo "$R" --name world-head --dir "$DIR"
	echo "last signed head: run $id"
	exit 0
done
echo "no world-head artifact in the last 50 qualifying runs"
