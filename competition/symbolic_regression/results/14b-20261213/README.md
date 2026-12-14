# Completed 14B study evidence

[Qwen3-14B_SFT_GRPO_Study.pdf](Qwen3-14B_SFT_GRPO_Study.pdf) is the original three-page PDF, preserved byte for byte. Its SHA-256 is `aebf5a62789bd23b1d81f9b80e4301652de81fd68d3c9328d782f6537fd7773c`.

The four CSVs contain the plotted SFT epoch measurements, GRPO step losses and fresh-round rewards, fixed GRPO validation measurements, and the full-precision application comparison. Empty training-reward cells mean that the logged update did not start a fresh rollout round.

[sources.json](sources.json) retains the original PDF-builder hash and scientific source hashes; `source_files[*].path` is resolved beneath `runs/`. Each corresponding source record is copied unchanged. The original machine paths inside archived records are provenance labels; rebuilding reads the portable directory layout beneath the supplied `--runs-root`.

The `runs/` subtree includes the source training configurations/results, training and validation logs, and application `comparison.json`, `comparison.csv`, and `verification.json`. These are measurements and provenance; the bundle contains no model weights, dataset arrays, raw generation transcripts, or token-ID sequences. The archived trainer configuration's `<HUB_TOKEN>` value is a literal redacted placeholder.

See [STUDY_14B.md](../../STUDY_14B.md) for interpretation and the portable report command. Regeneration produces a fresh PDF and source manifest; creation metadata can change its byte hash. Keep this archived PDF as the record of the completed report.
