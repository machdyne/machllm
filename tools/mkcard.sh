#!/bin/sh
# machllm: put models (and a system prompt) in /sys/machllm on an SD
# card's FAT partition, or build a card image.
#
#   tools/mkcard.sh /media/you/CARD  model.mlm ... [sp.txt]      copy to a mounted card
#   tools/mkcard.sh -i card.img SIZE_MB model.mlm ... [sp.txt]   make an image (mtools)
#
# The firmware lists the .mlm files in /sys/machllm (8.3 names) and
# loads the first one at power-up; :load N picks another. A .txt file
# given goes there as sp.txt, the system prompt.
set -e
name83() {
	case "$1" in
	*.txt) echo "sp.txt" ;;
	*) b=$(basename "$1" .mlm | tr 'A-Z' 'a-z' | tr -cd 'a-z0-9_' | cut -c1-8); echo "$b.mlm" ;;
	esac
}
if [ "$1" = "-i" ]; then
	img=$2; size=$3; shift 3
	rm -f "$img"; truncate -s "${size}M" "$img"
	mkfs.fat -F 32 -n MACHLLM "$img" > /dev/null
	mmd -i "$img" ::sys ::sys/machllm
	for m in "$@"; do mcopy -i "$img" "$m" "::sys/machllm/$(name83 "$m")"; echo "/sys/machllm/$(name83 "$m")"; done
	echo "write it with: dd if=$img of=/dev/sdX bs=4M conv=fsync"
else
	dst=$1; shift
	mkdir -p "$dst/sys/machllm"
	for m in "$@"; do cp "$m" "$dst/sys/machllm/$(name83 "$m")"; echo "$dst/sys/machllm/$(name83 "$m")"; done
	sync
fi
