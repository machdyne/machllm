# Making a release

A release is a GitHub release of a tag, with the bitstreams, the card's
files (the model) and their checksums. Machdyne's `fertig` takes machllm
from these (by the tag), so nothing else needs to be built anywhere.

| File | What it is |
|---|---|
| `machllm-sergei_ml2.bit`, `machllm-mozart_ml2.bit` | The bitstreams: DDR3 at 180 MT/s (`MEM_MHZ=90`), with the screen and the USB keyboard; Mozart's loads the card over one data line |
| `machllm-card.zip` | The card's files, the same for both boards: `sys/machllm/bonsai.mlm` (Bonsai 1.7B, converted, 244 MB) and `docs/machllm/` |
| `BONSAI-LICENSE.txt`, `BONSAI-NOTICE.txt` | The model's licence (Apache-2.0) and notice, from PrismML |
| `MANIFEST.json` | The tag, the commit, each board's slowest clock against its target, the seed, whether a bitstream like it has been run on a board (`TESTED` in `tools/release.sh`), and the model's source and checksum |
| `SHA256SUMS` | Every file's checksum |

The names never change from one release to the next; the tag is the
version. Any tag will do; Machdyne's are dates, `yyyy.mm.dd.n` (`2026.11.29.1`, with `.2` for a second release that day).

The model is fetched from Hugging Face
(`prism-ml/Bonsai-1.7B-gguf`, `Bonsai-1.7B-Q1_0.gguf`) and checked
against the SHA-256 in `tools/release.sh` (`MODEL_SHA256`), then
converted with `tools/mlm_convert.py`. If PrismML changes the file, the
release stops rather than ship another model: check the new one, then
change `MODEL_SHA256`.


There are two ways to make a release. Both give the same files.

## A: GitHub builds it

1. Commit and push everything that should be in the release.
2. Make the tag and push it:
   ```
   git tag -a 2026.11.29.1 -m "machllm 2026.11.29.1"
   git push origin 2026.11.29.1
   ```
3. Watch it under **Actions → release** on GitHub. There is a job for
   each board, side by side: synthesis and placement (up to eight seeds,
   until timing is met), from one to a few hours. Then **publish**
   converts the model, writes the sums and publishes the release.
4. If it fails or runs out of time (GitHub stops a job after six hours),
   nothing is published. Delete the half-made release if there is one,
   and make this tag the other way (B).

## B: a computer of your own builds it

**Once**, install the tools (Debian or Ubuntu):

```
sudo apt install gcc-riscv64-unknown-elf python3-numpy zip curl git
sudo apt install gh && gh auth login             # the GitHub CLI, logged in
git submodule update --init --recursive          # ext/zeitlos
```

and Yosys, nextpnr-ecp5, ecppack and ecpbram: the OSS CAD Suite release
GitHub's build uses (the `OSS_CAD` line in `.github/workflows/release.yml`),
unpacked somewhere and put first in the path:

```
curl -LO https://github.com/YosysHQ/oss-cad-suite-build/releases/download/2026-10-01/oss-cad-suite-linux-x64-20261001.tgz
tar -C ~/tools -xzf oss-cad-suite-linux-x64-20261001.tgz
export PATH=~/tools/oss-cad-suite/bin:$PATH      # in each shell that builds
```

**Each release:**

1. Get the commit to release, with nothing uncommitted:
   ```
   git pull
   git submodule update --init --recursive
   git status          # should say "nothing to commit"
   ```
2. Build it. For each board, synthesis is about half an hour, each
   placement as long again; it stops at the first seed that meets timing. It can be
   stopped and started again: what is built is kept.
   ```
   rm -rf build/release
   tools/release.sh 2026.11.29.1
   ```
   If you have the GGUF already (Ollama's blob, say), give it:
   `MODEL_GGUF=~/.ollama/models/blobs/sha256-... tools/release.sh 2026.11.29.1`.
3. Read what it printed at the end, or `build/release/NOTES.md`: each
   board's speed and whether it met timing. If it ends with
   `NOT BUILT`, the log is in `build/release/log/`.
4. Publish it. This makes the tag (if it doesn't exist yet), pushes it,
   and uploads the files:
   ```
   tools/gh-release.sh 2026.11.29.1 --draft      # a draft first, to look at on GitHub
   tools/gh-release.sh 2026.11.29.1              # or straight away
   ```
   A draft is made public with the **Publish release** button on its
   page on GitHub.
