# When is doubling speculative lookahead worth the extra draft work?

[Extension guide](dev/speculative/README.md) · [Reference verifier](llmc/speculative.c) · [Transition study](dev/speculative/study.c) · [Boundary tests](dev/speculative/test.c)

## Count work at a fixed output length

The [recorded study](dev/speculative/results.csv) emits 120,000 tokens in every condition. Noise mixes the target transition probabilities with a uniform draft. Compare lookahead 16 with lookahead 8 while holding the noise level fixed.

| Noise | Target calls saved | Additional draft tokens | Draft tokens per saved call |
|---:|---:|---:|---:|
| 0.00 | 6,275 | 6,275 | 1.00 |
| 0.25 | 5,172 | 69,325 | 13.40 |
| 0.50 | 3,320 | 158,700 | 47.80 |
| 0.75 | 1,801 | 253,238 | 140.61 |
| 1.00 | 777 | 350,131 | 450.62 |

Each block yields the accepted draft prefix and one target token, either a correction or a bonus. The count identity below catches a dropped or double-counted token. It cannot certify the output distribution.

## Audit the recorded counts

From the repository root, run the following with Python. To regenerate the data first, follow the [C11 build and test instructions](dev/speculative/README.md).

```sh
python - <<'PYTHON'
import csv
with open("dev/speculative/results.csv") as f:
    rows = list(csv.DictReader(f))

for noise in sorted({r["noise"] for r in rows}):
    short, long = sorted(
        (r for r in rows if r["noise"] == noise and r["lookahead"] in ("8", "16")),
        key=lambda r: int(r["lookahead"])
    )
    for row in (short, long):
        assert int(row["blocks"]) + int(row["retained"]) == 120_000
    saved = int(short["blocks"]) - int(long["blocks"])
    extra = int(long["drafted"]) - int(short["drafted"])
    print(noise, saved, extra, round(extra / saved, 2))
PYTHON
```

## A conditional break-even calculation

Suppose one target call costs the same at either block size and every draft token has a constant cost. At noise 0.50, each target call saved must then cost more than 47.8 draft tokens for lookahead 16 to reduce modeled work. If the target itself gets slower with block size, the comparison needs its measured cost at both lengths.

The last block may be shorter to hit the exact output length. Use the actual drafted-token count in the CSV. Multiplying nominal lookahead by the block count can overestimate the denominator of an acceptance rate.

## Check correctness separately

Inspect the worst-row total variation alongside the work counts. A sampler can emit exactly the right number of tokens with the wrong conditional distribution. The [verifier tests](dev/speculative/test.c) exercise rejection and edge cases that a finite simulation can miss.

These are synthetic transition counts. The [GPT-2 CPU adapter](dev/speculative/decode.c) recomputes context and supplies no hardware speed claim. This study belongs to the downstream fork of [karpathy/llm.c](https://github.com/karpathy/llm.c).
