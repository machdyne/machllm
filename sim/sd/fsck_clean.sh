#!/bin/sh
# a FAT image fsck.fat finds nothing to say about (its version line and
# the summary only)
out=$(fsck.fat -n "$1" 2>&1) || { echo "$out"; exit 1; }
[ "$(echo "$out" | wc -l)" -eq 2 ] || { echo "$out"; exit 1; }
