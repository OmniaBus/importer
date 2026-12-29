#!/bin/sh
# Installs the pinned rclone release into /usr/local/bin. Every CI job that runs rclone uses
# this (tests/test_ci_rclone.py checks it).
#
# Not apt: Ubuntu's rclone 1.60.1 reads back each upload with HEAD ?versionId=<id>, which R2
# answers with 501, so every upload failed once and only passed on the retry (fixed in 1.61.0).
# It also let `copyto --immutable` overwrite a changed object (fixed in 1.76.0).
#
# To upgrade: take VERSION and the linux-amd64.zip hash from the signed SHA256SUMS of the release
# (https://downloads.rclone.org/v<version>/SHA256SUMS, keys: https://rclone.org/KEYS).
set -eu

VERSION=1.76.1
SHA256=76e009a1d5d9325eeec3f9e0f6140c48f7b06a8cc66cec4d8ce8f1024ffa6c31

name="rclone-v$VERSION-linux-amd64"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fsSL --proto '=https' --retry 5 --retry-all-errors --max-time 120 -o "$tmp/$name.zip" \
	"https://github.com/rclone/rclone/releases/download/v$VERSION/$name.zip"
echo "$SHA256  $tmp/$name.zip" | sha256sum -c -
unzip -q -j "$tmp/$name.zip" "$name/rclone" -d "$tmp"
sudo install -m 0755 "$tmp/rclone" /usr/local/bin/rclone
# The one that runs from here on must be this one.
got=$(rclone version | head -n 1)
echo "$got"
[ "$got" = "rclone v$VERSION" ] || { echo "expected rclone v$VERSION on PATH" >&2; exit 1; }
