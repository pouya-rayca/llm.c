# Speculative decoding on the llm.c CPU path

How much work is lost when the draft distribution drifts away from the target? This extension separates token verification, a controlled experiment and an end-to-end GPT-2 adapter. The ordinary training binary remains unchanged.

```sh
bash dev/speculative/run.sh > measured.csv
```

The script compiles three programs with a C11 compiler, runs boundary tests and passes two tiny randomly initialized networks through the upstream CPU implementation. It also reproduces the [transition study](results.csv). No pretrained checkpoints, network access or GPU are required.

## Why the sampler works

At a fixed prefix, the draft draws token x with probability q(x). Retaining it with probability min(1,p(x)/q(x)) delivers min(p(x),q(x)) of output mass. The rejection probability equals the sum of the positive parts of p−q. Drawing from those normalized positive parts restores the exact remaining target mass. Conditioning on every accepted prefix repeats the same argument. A fully accepted draft block gets one additional draw from the target.

```mermaid
flowchart LR
    A[Draft k tokens] --> B[Score proposed prefix with target]
    B --> C{First rejection?}
    C -->|Yes| D[Retain prefix and sample positive residual]
    C -->|No| E[Append target bonus token]
    D --> F[Discard unverified suffix]
    F --> A
    E --> A
```

[The verifier](../../llmc/speculative.c) consumes padded probability rows. It normalizes active weights in double precision, ignores padding and uses two passes over the residual vocabulary. No heap storage is needed inside the verifier. Target rows beyond the first rejection are never consumed. Invalid probability rows used in a decision fail before output is written. A proposal with zero draft mass is inconsistent with the sampling contract.

## A controlled study

The four-state experiment uses a nonuniform target with a forbidden transition. It mixes the draft with a uniform distribution at five noise levels, sweeps lookahead from one to sixteen and records 120,000 emitted tokens per setting. The final block is shortened to respect the exact token budget. The maximum row total variation compares empirical conditional transitions to their known targets.

With a uniform draft the measured tokens per target call increased from 2.648 to 2.694 when lookahead doubled from eight to sixteen. Draft work rose from 362,572 to 712,703 tokens. A throughput decision needs both figures and actual hardware timings. This experiment measures counts only. The 0.03 total variation threshold is a regression guard for this seeded simulation.

## Use target and draft checkpoints

```sh
cc -std=gnu11 -O2 llmc/speculative.c dev/speculative/decode.c -lm -o /tmp/spec-decode
/tmp/spec-decode target.bin draft.bin
```

Use trusted version 3 float32 checkpoints compatible with the upstream CPU reader. Both networks must share a tokenizer, token semantics and vocabulary size, with at least 32 context positions. The adapter checks vocabulary dimensions. Tokenizer identity remains the caller’s responsibility. The prompt is token zero and the output contains 32 token IDs including the prompt.

The adapter recomputes all positions for each draft step. Causal attention makes future padding irrelevant. A production decoder would need cache truncation after rejection, variable-length batching and hardware profiling. The fixture checks equal-model acceptance, different-model decoding and padded vocabulary handling. Pretrained-model quality and acceleration are outside the study.
