The final comparison uses the original frozen 512 requests, eight sampled answers
per request, seed `20261212`, temperature `1`, top-p `1`, top-k `0`, maximum 128
new tokens, batch size 8, and one Modal H100. Training-time greedy validation is
a separate diagnostic and is not the final performance measure.

Reuse the original 14B base generations and verified score. The original main
test result is **65.185546875%** across 256 questions × 8 answers; validation and
the longer-number test retain their separate scores.

From the Halo checkout, prepare 32B requests by cloning the original request
schema and ordering. Only model metadata changes:

```sh
python -m competition.symbolic_regression.numeracy_evaluate prepare \
  --dataset ~/halo-runs/number-cookbook-20261211/dataset \
  --reference-requests ~/halo-runs/number-cookbook-20261211/requests-evaluation.json \
  --model Qwen/Qwen3-32B --revision 9216db5781bf21249d130ec9da846c4624c16137 \
  --samples 8 --output /PATH/requests-32b.json
```

Run a matched evaluation after the validation-selected adapter is available.
For the 32B base evaluation, omit `--adapter`; use the same remaining arguments.
For 14B, use the original request file, model `Qwen/Qwen3-14B`, and revision
`40c069824f4251a91eefaf281ebe4c544efd3e18`.

```sh
modal run \
  competition/symbolic_regression/modal_baseline.py \
  --requests /PATH/requests-32b.json --output /PATH/selected-32b-evaluation \
  --model Qwen/Qwen3-32B --revision 9216db5781bf21249d130ec9da846c4624c16137 \
  --adapter /model-cache/convergence/SELECTED_RUN_ID/adapter \
  --samples 8 --seed 20261212 --batch-size 8 --max-new-tokens 128 \
  --temperature 1 --top-p 1 --top-k 0
```

The launcher verifies the adapter's recorded base revision and weight hashes,
including `numeracy_provenance.json`, before loading it. The generation loop and
its per-batch seeding are unchanged.

Score against the original generation protocol. This checks sampling settings,
seed, batch seeds, GPU, package versions, and complete sample coverage:

```sh
python -m competition.symbolic_regression.numeracy_evaluate score \
  --dataset ~/halo-runs/number-cookbook-20261211/dataset \
  --requests /PATH/requests-32b.json \
  --generations /PATH/selected-32b-evaluation/generations.json \
  --reference-generations ~/halo-runs/number-cookbook-20261211/base-evaluation/generations.json \
  --samples 8 --output /PATH/selected-32b-score.json
```

The scorer preserves the existing `metrics`, `groups`, `samples_per_question`,
sampling, seed, and provenance fields consumed by the comparison plots.
