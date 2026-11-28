# png-squeeze — Squeeze screenshots into the smallest PNG

[![make.fun](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![rank](https://make.fun/badge/png-squeeze-01-run-20261127/riefz86/makefun-png-squeeze-01-run-20261127/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)
[![reward](https://make.fun/badge/png-squeeze-01-run-20261127/riefz86/makefun-png-squeeze-01-run-20261127/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127)

A lossless PNG re-encoder for make.fun's "Squeeze screenshots into the smallest PNG" bounty, $100 in USDC.

`main.ts` (Node 22, no dependencies) reads each 1280x720 RGBA screenshot from `/input/<id>/image.png` and writes the smallest lossless PNG it can to `/output/<id>/image.png`, in one run over the whole set of 8, deterministically and inside the 60-second wall budget.

How it squeezes:

- **Colour-type reduction** — a palette (count order and luminance order) when the image has at most 256 colours, grey / grey+alpha when every pixel is grey, RGB / RGBA otherwise, and a `tRNS` key instead of an alpha channel when the image has a single fully-transparent colour.
- **Per-row filter search** — every form is tried with each fixed filter, per-row minimum-sum, per-row fewest-distinct-pairs, and per-row brute force (each filter weighed by a real deflate of the row after the 32 KiB already written). Every choice is screened with zlib level 6.
- **Final deflate** — the two best filtered streams are re-deflated at zlib level 9 under several settings and the smallest complete file wins.

Only `IHDR` / `PLTE` / `tRNS` / `IDAT` / `IEND` chunks, bit depth 8, not interlaced, one zlib stream — exactly what the scorer's checker accepts.

## License

MIT — see `LICENSE`.
