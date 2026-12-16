#!/bin/sh
# Install a checksum-pinned gitleaks binary. The first argument is the destination directory.
set -eu
version=8.30.1
checksum=551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb
dest=${1:-"$HOME/.local/bin"}
archive="gitleaks_${version}_linux_x64.tar.gz"
url="https://github.com/gitleaks/gitleaks/releases/download/v${version}/${archive}"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fsSL -o "$tmp/$archive" "$url"
echo "$checksum  $tmp/$archive" | sha256sum -c -
tar -xzf "$tmp/$archive" -C "$tmp" gitleaks
mkdir -p "$dest"
mv "$tmp/gitleaks" "$dest/gitleaks"
chmod 755 "$dest/gitleaks"
