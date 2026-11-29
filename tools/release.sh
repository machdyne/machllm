#!/bin/sh
# Build a machllm release into build/release (docs/releases.md).
#
#   tools/release.sh 2026.11.29.1           the release, tagged 2026.11.29.1
#   BOARDS=sergei_ml2 SEEDS="2" tools/release.sh test
#   ONLY=bits BOARDS=mozart_ml2 tools/release.sh TAG    one board's bitstream only
#   ONLY=card tools/release.sh TAG                       the card, MANIFEST and sums
#                                                        (over the bitstreams there)
#
#   machllm-<board>.bit     the bitstream (MEM_MHZ=90, with the screen and
#                           keyboard), for Sergei ML2 and Mozart ML2, tried
#                           with seeds until every clock meets its
#                           constraint (the first that does is kept; if
#                           none does, the fastest, marked so). The seeds:
#                           SEEDS, or the board's list below
#   machllm-card.zip        the card's files: sys/machllm/bonsai.mlm
#                           (Bonsai 1.7B, converted from PrismML's GGUF)
#                           and docs/machllm/; the same for both boards
#   BONSAI-LICENSE.txt,     the model's licence and notice (Apache-2.0)
#   BONSAI-NOTICE.txt
#   MANIFEST.json, SHA256SUMS, NOTES.md
#
# The GGUF is fetched from Hugging Face once (build/models/) and checked
# against MODEL_SHA256; MODEL_GGUF=<file> uses one you have (Ollama's
# blob, say). Running it again keeps what is already built: delete
# build/release (or one file in it) to make that again.
#
# Needs: Yosys, nextpnr-ecp5, ecppack and ecpbram (the OSS CAD Suite),
# riscv64-unknown-elf-gcc, python3 with numpy, curl, zip.
set -eu
cd "$(dirname "$0")/.."

TAG=${1:-$(git describe --tags --always --dirty 2>/dev/null || echo untagged)}
OUT=build/release
BOARDS=${BOARDS:-"sergei_ml2 mozart_ml2"}
MEM_MHZ=${MEM_MHZ:-90}
SEEDS=${SEEDS:-}
TESTED=${TESTED:-"sergei_ml2 mozart_ml2"}   # boards a bitstream like this has been run on
ONLY=${ONLY:-}
HF=https://huggingface.co/prism-ml/Bonsai-1.7B-gguf/resolve/main
MODEL_SHA256=${MODEL_SHA256:-3d7c6c90dd98717a203adb22d5eacd2581850e40aa5327e144b97766cae5f7e3}

case "$ONLY" in bits) need="yosys nextpnr-ecp5 ecppack ecpbram riscv64-unknown-elf-gcc python3" ;;
card) need="curl zip python3" ;; *) need="yosys nextpnr-ecp5 ecppack ecpbram riscv64-unknown-elf-gcc curl zip python3" ;; esac
for t in $need; do
	command -v "$t" >/dev/null 2>&1 || { echo "release: $t is missing (docs/releases.md)"; exit 1; }
done
[ "$ONLY" = card ] || [ -f ext/zeitlos/rtl/cpu/zeitlos32ps/zeitlos32ps.v ] || { echo "release: no ext/zeitlos: git submodule update --init --recursive"; exit 1; }
mkdir -p "$OUT/log"
echo "release: machllm $TAG into $OUT"

timing() {  # nextpnr log -> "pass|fail fmax target" of the clock with the least margin
	python3 - "$1" <<'EOF'
import re, sys
last = {}   # each clock's last report: after routing (nextpnr gives one before it too)
for l in open(sys.argv[1], errors="replace"):
    m = re.search(r"Max frequency for clock\s+'([^']+)':\s*([\d.]+) MHz \((PASS|FAIL) at ([\d.]+) MHz\)", l)
    if m:
        last[m.group(1)] = (float(m.group(2)), m.group(3), float(m.group(4)))
worst = None
for f, ok, t in last.values():
    k = (ok == "PASS", f / t)
    if worst is None or k < worst[0]:
        worst = (k, ok.lower(), f, t)
print("unknown 0 0" if worst is None else f"{worst[1]} {worst[2]} {worst[3]}")
EOF
}

failed=""
[ "$ONLY" = card ] && BOARDS=""
for b in $BOARDS; do
	dest=$OUT/machllm-$b.bit
	[ -f "$dest" ] && { echo "release: $b: have it"; continue; }
	d=build/${b}_mem$MEM_MHZ
	best=""; best_f=0
	# the seed that met timing last (OSS CAD Suite 2026-10-01, 2026-11-29) first
	case "$b" in sergei_ml2) seeds="5 2 1 3 4 6 7 8" ;; *) seeds="3 1 2 4 5 6 7 8" ;; esac
	seeds=${SEEDS:-$seeds}
	for s in $seeds; do
		rm -f "$d/soc.config" "$d/machllm.bit"      # placement again, synthesis kept
		echo "release: $b, seed $s"
		if ! make BOARD="$b" MEM_MHZ="$MEM_MHZ" SEED="$s" > "$OUT/log/$b-seed$s.log" 2>&1; then
			echo "release: $b, seed $s: the build failed ($OUT/log/$b-seed$s.log)"
			continue
		fi
		cp "$d/pnr.log" "$OUT/log/$b-seed$s-pnr.log"
		set -- $(timing "$d/pnr.log")
		echo "release: $b, seed $s: $1, slowest clock $2 MHz against $3"
		if [ "$1" = pass ]; then
			cp "$d/machllm.bit" "$dest"
			echo "$b seed=$s timing=pass fmax=$2 target=$3" > "$OUT/log/$b.result"
			best=pass
			break
		fi
		if python3 -c "import sys; sys.exit(0 if float('$2') > float('$best_f') else 1)"; then
			best_f=$2
			cp "$d/machllm.bit" "$OUT/log/$b-best.bit"
			echo "$b seed=$s timing=fail fmax=$2 target=$3" > "$OUT/log/$b.result"
			best=fail
		fi
	done
	if [ "$best" = fail ]; then
		mv "$OUT/log/$b-best.bit" "$dest"
		echo "release: $b: no seed met timing; keeping the fastest (MANIFEST.json says so)"
	elif [ -z "$best" ]; then
		failed="$failed $b"
	fi
done

if [ "$ONLY" = bits ]; then
	[ -z "$failed" ] || { echo "release: NOT BUILT:$failed (see $OUT/log)"; exit 1; }
	echo "release: the bitstreams are in $OUT"; exit 0
fi

# The model: Bonsai 1.7B, PrismML's GGUF, converted.
mkdir -p build/models
gguf=${MODEL_GGUF:-build/models/Bonsai-1.7B-Q1_0.gguf}
if [ ! -f "$gguf" ]; then
	echo "release: fetching Bonsai-1.7B-Q1_0.gguf from Hugging Face (248 MB)"
	if ! curl -fL -o "$gguf.part" "$HF/Bonsai-1.7B-Q1_0.gguf"; then
		rm -f "$gguf.part"
		echo "release: could not fetch the model from $HF"
		echo "release: download it by hand and give its path as MODEL_GGUF=..."
		exit 1
	fi
	mv "$gguf.part" "$gguf"
fi
got=$(sha256sum "$gguf" | cut -d' ' -f1)
if [ "$got" != "$MODEL_SHA256" ]; then
	echo "release: $gguf is $got, not $MODEL_SHA256 (MODEL_SHA256): not the model this release is for"
	exit 1
fi
for f in LICENSE NOTICE.txt; do
	t=$OUT/BONSAI-$(basename "$f" .txt).txt
	[ -f "$t" ] || curl -fsSL -o "$t" "$HF/$f"
done
if [ ! -f "$OUT/machllm-card.zip" ]; then
	python3 tools/mlm_convert.py gguf "$gguf" build/models/bonsai.mlm > "$OUT/log/convert.log" 2>&1
	rm -rf "$OUT/card"
	mkdir -p "$OUT/card/docs/machllm" "$OUT/card/sys/machllm"
	cp build/models/bonsai.mlm "$OUT/card/sys/machllm/bonsai.mlm"
	cp "$OUT/BONSAI-LICENSE.txt" "$OUT/BONSAI-NOTICE.txt" "$OUT/card/docs/machllm/"
	cat > "$OUT/card/docs/machllm/README.txt" <<EOT
machllm $TAG: a language model computer (https://github.com/machdyne/machllm)

/sys/machllm/bonsai.mlm is Bonsai 1.7B by PrismML (1-bit weights in
the Qwen3-1.7B layout), converted from its GGUF (Bonsai-1.7B-Q1_0.gguf,
SHA-256 $MODEL_SHA256) with machllm's tools/mlm_convert.py. Its licence
is Apache-2.0: BONSAI-LICENSE.txt and BONSAI-NOTICE.txt here.

machllm loads the first .mlm in /sys/machllm on the card's first FAT
partition at power-up (:load N picks another). A system prompt goes in
/sys/machllm/sp.txt (or :sp TEXT). Type a question on the USB keyboard
and read the answer on the screen.
EOT
	# (stored: 1-bit weights don't compress)
	(cd "$OUT/card" && zip -q -0 -r -X ../machllm-card.zip sys docs)
	rm -rf "$OUT/card"
fi

python3 - "$OUT" "$TAG" "$(git rev-parse HEAD 2>/dev/null || echo unknown)" "$TESTED" "$MODEL_SHA256" <<'EOF'
import datetime, json, os, sys
out, tag, commit, tested, msha = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split(), sys.argv[5]
boards = {}
for f in sorted(os.listdir(os.path.join(out, "log"))):
    if f.endswith(".result"):
        parts = open(os.path.join(out, "log", f)).read().split()
        b, kv = parts[0], dict(p.split("=") for p in parts[1:])
        boards[b] = {"file": f"machllm-{b}.bit", "seed": int(kv["seed"]), "timing": kv["timing"],
                     "fmax_mhz": float(kv["fmax"]), "target_mhz": float(kv["target"]),
                     "run_on_board": b in tested}
json.dump({"project": "machllm", "version": tag, "commit": commit,
           "date": datetime.date.today().isoformat(), "boards": boards,
           "card": {"file": "machllm-card.zip",
                    "model": {"name": "Bonsai 1.7B (PrismML)", "gguf": "Bonsai-1.7B-Q1_0.gguf",
                              "gguf_sha256": msha, "licence": "Apache-2.0"}}},
          open(os.path.join(out, "MANIFEST.json"), "w"), indent=1)
rows = "\n".join(f"| {b} | {v['fmax_mhz']:.1f} MHz against {v['target_mhz']:.1f} | {v['timing']} | "
                 f"{'yes' if v['run_on_board'] else 'no'} |" for b, v in sorted(boards.items()))
open(os.path.join(out, "NOTES.md"), "w").write(f"""machllm {tag} ({commit[:12]}).

| Board | Slowest clock | Timing | Run on a board |
|---|---|---|---|
{rows}

`machllm-card.zip` holds the card's files, the same for both boards: `sys/machllm/bonsai.mlm`, Bonsai 1.7B by
PrismML converted for machllm (Apache-2.0: BONSAI-LICENSE.txt,
BONSAI-NOTICE.txt), and `docs/machllm/`.
""")
EOF
(cd "$OUT" && rm -f SHA256SUMS && sha256sum machllm-*.bit machllm-card.zip BONSAI-*.txt MANIFEST.json > SHA256SUMS)
echo "release: done: $OUT"
cat "$OUT/NOTES.md"
if [ -n "$failed" ]; then
	echo "release: NOT BUILT:$failed (see $OUT/log)"
	exit 1
fi
