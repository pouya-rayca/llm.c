# Speculative decoding in llm.c

**Research fork of [karpathy/llm.c](https://github.com/karpathy/llm.c)** · [Original project below](#llmc) · [C interface](llmc/speculative.h) · [Reproduction guide](RESEARCH.md)

How many extra draft tokens would you spend to avoid one target-model call? For the four-state workload in this fork, the answer can be **one** or **more than 450** depending on how closely the draft follows the target. An acceptance rate alone cannot tell you whether the extra work makes sense.

This extension implements a verifier in C, connects it to the upstream CPU GPT-2 path and gives the sampling law a controlled test in which every transition probability is known. The ordinary training programs are unchanged. No model download is needed for the experiments below.

![Doubling lookahead from eight to sixteen saves fewer target calls and spends more draft tokens as noise increases.](figures/speculative-work.svg)

The two panels show the same intervention. Increase the maximum lookahead from eight tokens to sixteen and hold emitted length fixed. The left panel counts a benefit and the right counts its cost. Each point comes from a pair of rows in the [recorded sweep](dev/speculative/results.csv).

## Run the three checks

Use a Bash shell and a C compiler with GNU C11 support. Run from the checkout root. The script creates temporary binaries and removes them on exit. Redirect standard output alone so diagnostic messages stay out of the CSV.

```sh
bash dev/speculative/run.sh > measured.csv
diff -u dev/speculative/results.csv measured.csv
```

| Stage | What runs | What a passing run establishes |
|---|---|---|
| [Boundary cases](dev/speculative/test.c) | Two-token probability tables, invalid inputs and a finite enumeration | The verifier handles specific accept, reject, padding and failure paths |
| [CPU adapter](dev/speculative/decode.c) | Two tiny models with generated weights | The draft and target can exchange token IDs and probability rows through the upstream CPU path |
| [Transition study](dev/speculative/study.c) | Five noise settings at five lookaheads | Conditional output frequencies stay within the seeded regression tolerance |

The fixture exercises the interface with random weights. It cannot tell us whether any trained draft model is useful. The transition study isolates the sampler from model quality and lets an implementation error show up as a change in a known conditional distribution.

## Trace one rejected block

Suppose the accepted prefix is already fixed. The draft proposes three tokens. The target accepts the first and rejects the second. The output contains two tokens, the first proposal and a freshly sampled correction. The third proposal depended on a token that never became part of the output.

```mermaid
sequenceDiagram
    participant D as Draft
    participant V as Verifier
    participant T as Target
    participant O as Output
    D->>V: Propose A, B and C
    T->>V: Conditional rows for the proposed path
    V->>V: Accept A
    V->>V: Reject B
    V->>V: Draw correction X after A
    V->>O: Commit A and X
    O-->>D: Continue after A and X
```

The prefix used to compute each probability row is part of the interface. Row zero conditions on everything committed before the block. Row one additionally assumes A. Row two assumes both A and B. After B is rejected, row two describes the wrong history. Even a perfectly normalized probability vector is unsafe to use at the wrong position.

There is one other way to finish. If every draft token survives, the last target row describes precisely the accepted prefix. The verifier draws a bonus token from that row. Both cases obey the same accounting identity.

```text
produced = accepted + 1
emitted tokens over the run = retained proposals + verified blocks
```

This identity gives a cheap independent check on every line of the CSV. It also explains why the final block in a fixed-length experiment may contain no proposals. If just one token remains, the final target draw fills the budget.

## The distribution after a rejection

Write $q(x)$ for the draft probability and $p(x)$ for the target probability at the current prefix. A proposal drawn from $q$ is accepted with probability $\min(1,p(x)/q(x))$ on the support of $q$. The probability of producing $x$ directly from that proposal is therefore $\min(p(x),q(x))$.

Consider the first row of the [binary test](dev/speculative/test.c). The input arrays contain weights, which the verifier normalizes over the active vocabulary.

| Token | Draft | Target | Accepted mass | Remaining target mass |
|---|---:|---:|---:|---:|
| 0 | 0.75 | 0.25 | 0.25 | 0 |
| 1 | 0.25 | 0.75 | 0.25 | 0.50 |

When token 0 is proposed, its acceptance probability is one third. Token 1 always survives. Half the proposal mass is rejected overall. Every one of those rejections must return token 1 to restore the desired distribution.

```mermaid
flowchart TD
    Q["Draw one proposal"] -->|0.75| A["Token 0"]
    Q -->|0.25| B["Token 1"]
    A -->|"Accept one third"| C["Output 0 · mass 0.25"]
    A -->|"Reject two thirds"| D["Residual draw · mass 0.50"]
    B --> E["Output 1 · mass 0.25"]
    D --> F["Output 1 · total mass 0.75"]
    E --> F
```

Drawing again from the unmodified target after rejection would put another 0.125 of probability on token 0 and break the law. The correct distribution on rejection is proportional to the positive part of $p-q$. Its normalizer is exactly the total rejection mass.

$$
\sum_x \max(0,p(x)-q(x))=1-\sum_x \min(p(x),q(x)).
$$

The test partitions the proposal and acceptance coins into twelve equally likely cells. Three produce token 0. This verifies the binary case without a Monte Carlo tolerance. Applying the same argument conditionally to every retained prefix gives the sequential construction.

## Calling the verifier safely

[spec_verify](llmc/speculative.c) accepts nonnegative float weights with a common row stride. It accumulates normalization sums in double precision. The residual sampler makes one pass to find total positive mass and another to locate the sampled token. It needs no heap-allocated residual vector.

```mermaid
flowchart LR
    subgraph Inputs
        T["Target · count + 1 rows"]
        D["Draft · count rows"]
        X["Proposal IDs"]
        U["Independent coins"]
    end
    T --> V["spec_verify"]
    D --> V
    X --> V
    U --> V
    V --> R["Status and counts"]
    V --> Y["Committed token IDs"]
```

For a block of length `count`, allocate space for `count + 1` output IDs and the same number of uniform coins. The last coin is for the bonus or correction draw. Keep the output storage disjoint from the inputs. Provide an actual vocabulary size and a stride at least that large. Padding is ignored. Every coin must be in the half-open interval from zero to one.

| Return value | First diagnostic |
|---|---|
| `SPEC_ARGUMENT` | Check dimensions, buffer pointers, token IDs and coin bounds |
| `SPEC_PROBABILITY` | Look for a negative, nonfinite or all-zero active row |
| `SPEC_IMPOSSIBLE` | A proposed token has zero draft mass in its corresponding row |
| `SPEC_NUMERICAL` | Inspect the residual normalization and floating-point build options |

The implementation checks all coins before verification. It reads conditional rows only as needed and commits the output after selecting the final token. The test deliberately inserts NaNs in inactive padding and verifies that a failed call leaves a sentinel output unchanged. Compile with ordinary IEEE arithmetic. Fast-math transformations can invalidate checks on nonfinite values.

## A benchmark that counts work

The target has four states. In state 1 it assigns probabilities 0.05, 0.70, 0.25 and zero to the four possible successors. The draft interpolates each target row with the uniform distribution using the noise value in the CSV. At maximum noise the draft can propose a forbidden transition. Such a proposal must never survive in that context.

Every setting produces 120,000 output tokens. The study counts proposals even when an early rejection makes their suffix useless. It estimates conditional transitions from the output and records the largest row total variation distance. The threshold of 0.03 is a seeded regression guard, with no claim of a universal statistical guarantee.

| Uniform draft | Verified blocks | Drafted tokens | Retained | Tokens per block |
|---|---:|---:|---:|---:|
| Lookahead 4 | 49,251 | 197,000 | 70,749 | 2.4365 |
| Lookahead 8 | 45,323 | 362,572 | 74,677 | 2.6477 |
| Lookahead 16 | 44,546 | 712,703 | 75,454 | 2.6938 |

The last step saves 777 blocks while adding 350,131 draft tokens. Under a deliberately simple cost model, a saved verification would have to be worth more than 450.62 draft steps to justify that change. The [full sensitivity calculation](RESEARCH.md) shows how the ratio depends on noise. A real verification pass can itself cost more at longer lookahead. Measure the actual pass durations, memory traffic and synchronization before making a throughput claim.

## From synthetic rows to GPT-2

```sh
cc -std=gnu11 -O2 llmc/speculative.c dev/speculative/decode.c -lm -o /tmp/spec-decode
/tmp/spec-decode
```

For a separate checkpoint experiment, pass paths to compatible target and draft binaries in that order. The CPU adapter expects trusted version 3 float32 checkpoints, matching vocabulary dimensions and at least 32 context positions. The two models must interpret each token ID identically. A matching vocabulary size alone cannot establish that.

The adapter starts from token zero and returns 32 token IDs including the prompt. It recomputes context during draft steps. To turn this into a cached decoder, define what happens to keys and values after the first rejection, then test a run in which the correction changes every later token. A stale suffix can produce plausible outputs while silently changing the next conditional distribution.

The [extension guide](dev/speculative/README.md) collects the checkpoint command and implementation notes. The original project's training documentation follows the divider.

This is a downstream fork of [karpathy/llm.c](https://github.com/karpathy/llm.c) based on [revision f1e2ace6](https://github.com/karpathy/llm.c/commit/f1e2ace651495b74ae22d45d1723443fd00ecd3a). The extension was developed with AI assistance. The upstream project retains its authorship and license. Changes here have not been reviewed or endorsed by upstream maintainers.

---

# llm.c

LLMs in simple, pure C/CUDA with no need for 245MB of PyTorch or 107MB of cPython. Current focus is on pretraining, in particular reproducing the [GPT-2](https://github.com/openai/gpt-2) and [GPT-3](https://arxiv.org/abs/2005.14165) miniseries, along with a parallel PyTorch reference implementation in [train_gpt2.py](train_gpt2.py). You'll recognize this file as a slightly tweaked [nanoGPT](https://github.com/karpathy/nanoGPT), an earlier project of mine. Currently, llm.c is a bit faster than PyTorch Nightly (by about 7%). In addition to the bleeding edge mainline code in [train_gpt2.cu](train_gpt2.cu), we have a simple reference CPU fp32 implementation in ~1,000 lines of clean code in one file [train_gpt2.c](train_gpt2.c). I'd like this repo to only maintain C and CUDA code. Ports to other languages or repos are very welcome, but should be done in separate repos, and I am happy to link to them below in the "notable forks" section. Developer coordination happens in the [Discussions](https://github.com/karpathy/llm.c/discussions) and on Discord, either the `#llmc` channel on the [Zero to Hero](https://discord.gg/3zy8kqD9Cp) channel, or on `#llmdotc` on [GPU MODE](https://discord.gg/gpumode) Discord.

## quick start

The best introduction to the llm.c repo today is reproducing the GPT-2 (124M) model. [Discussion #481](https://github.com/karpathy/llm.c/discussions/481) steps through this in detail. We can reproduce other models from the GPT-2 and GPT-3 series in both llm.c and in the parallel implementation of PyTorch. Have a look at the [scripts README](scripts/README.md).

debugging tip: when you run the `make` command to build the binary, modify it by replacing `-O3` with `-g` so you can step through the code in your favorite IDE (e.g. vscode).

## quick start (1 GPU, fp32 only)

If you won't be training on multiple nodes, aren't interested in mixed precision, and are interested in learning CUDA, the fp32 (legacy) files might be of interest to you. These are files that were "checkpointed" early in the history of llm.c and frozen in time. They are simpler, more portable, and possibly easier to understand. Run the 1 GPU, fp32 code like this:

```bash
chmod u+x ./dev/download_starter_pack.sh
./dev/download_starter_pack.sh
make train_gpt2fp32cu
./train_gpt2fp32cu
```

The download_starter_pack.sh script is a quick & easy way to get started and it downloads a bunch of .bin files that help get you off the ground. These contain: 1) the GPT-2 124M model saved in fp32, in bfloat16, 2) a "debug state" used in unit testing (a small batch of data, and target activations and gradients), 3) the GPT-2 tokenizer, and 3) the tokenized [tinyshakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) dataset. Alternatively, instead of running the .sh script, you can re-create these artifacts manually as follows:

```bash
pip install -r requirements.txt
python dev/data/tinyshakespeare.py
python train_gpt2.py
```

## quick start (CPU)

The "I am so GPU poor that I don't even have one GPU" section. You can still enjoy seeing llm.c train! But you won't go too far. Just like the fp32 version above, the CPU version is an even earlier checkpoint in the history of llm.c, back when it was just a simple reference implementation in C. For example, instead of training from scratch, you can finetune a GPT-2 small (124M) to output Shakespeare-like text, as an example:

```bash
chmod u+x ./dev/download_starter_pack.sh
./dev/download_starter_pack.sh
make train_gpt2
OMP_NUM_THREADS=8 ./train_gpt2
```

If you'd prefer to avoid running the starter pack script, then as mentioned in the previous section you can reproduce the exact same .bin files and artifacts by running `python dev/data/tinyshakespeare.py` and then `python train_gpt2.py`.

The above lines (1) download an already tokenized [tinyshakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) dataset and download the GPT-2 (124M) weights, (3) init from them in C and train for 40 steps on tineshakespeare with AdamW (using batch size 4, context length only 64), evaluate validation loss, and sample some text. Honestly, unless you have a beefy CPU (and can crank up the number of OMP threads in the launch command), you're not going to get that far on CPU training LLMs, but it might be a good demo/reference. The output looks like this on my MacBook Pro (Apple Silicon M3 Max):

```
[GPT-2]
max_seq_len: 1024
vocab_size: 50257
num_layers: 12
num_heads: 12
channels: 768
num_parameters: 124439808
train dataset num_batches: 1192
val dataset num_batches: 128
num_activations: 73323776
val loss 5.252026
step 0: train loss 5.356189 (took 1452.121000 ms)
step 1: train loss 4.301069 (took 1288.673000 ms)
step 2: train loss 4.623322 (took 1369.394000 ms)
step 3: train loss 4.600470 (took 1290.761000 ms)
... (trunctated) ...
step 39: train loss 3.970751 (took 1323.779000 ms)
val loss 4.107781
generating:
---
Come Running Away,
Greater conquer
With the Imperial blood
the heaviest host of the gods
into this wondrous world beyond.
I will not back thee, for how sweet after birth
Netflix against repounder,
will not
flourish against the earlocks of
Allay
---
```

## datasets

The data files inside `/dev/data/(dataset).py` are responsible for downloading, tokenizing and saving the tokens to .bin files, readable easily from C. So for example when you run:

```bash
python dev/data/tinyshakespeare.py
```

We download and tokenize the [tinyshakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt) dataset. The output of this looks like this:

```
writing 32,768 tokens to ./dev/data/tinyshakespeare/tiny_shakespeare_val.bin
writing 305,260 tokens to ./dev/data/tinyshakespeare/tiny_shakespeare_train.bin
```

The .bin files contain a short header (1024 bytes) and then a stream of tokens in uint16, indicating the token ids with the GPT-2 tokenizer. More datasets are available in `/dev/data`.

## test

I am also attaching a simple unit test for making sure our C code agrees with the PyTorch code. On the CPU as an example, compile and run with:

```bash
make test_gpt2
./test_gpt2
```

This now loads the `gpt2_124M_debug_state.bin` file that gets written by train_gpt2.py, runs a forward pass, compares the logits and loss with the PyTorch reference implementation, then it does 10 iterations of training with Adam and makes sure the losses match PyTorch. To test the GPU version we run:

```bash
# fp32 test (cudnn not supported)
make test_gpt2cu PRECISION=FP32 && ./test_gpt2cu
# mixed precision cudnn test
make test_gpt2cu USE_CUDNN=1 && ./test_gpt2cu
```

This tests both the fp32 path and the mixed precision path. The test should pass and print `overall okay: 1`.

## tutorial

I attached a very small tutorial here, in [doc/layernorm/layernorm.md](doc/layernorm/layernorm.md). It's a simple, step-by-step guide to implementing a single layer of the GPT-2 model, the layernorm layer. This is a good starting point to understand how the layers are implemented in C.

**flash attention**. As of May 1, 2024 we use the Flash Attention from cuDNN. Because cuDNN bloats the compile time from a few seconds to ~minute and this code path is right now very new, this is disabled by default. You can enable it by compiling like this:

```bash
make train_gpt2cu USE_CUDNN=1
```

This will try to compile with cudnn and run it. You have to have cuDNN installed on your system. The [cuDNN installation instructions](https://developer.nvidia.com/cudnn) with apt-get will grab the default set of cuDNN packages. For a minimal setup, the cuDNN dev package is sufficient, e.g. on Ubuntu 22.04 for CUDA 12.x:

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get -y install libcudnn9-dev-cuda-12
```

On top of this you need the [cuDNN frontend](https://github.com/NVIDIA/cudnn-frontend/tree/main), but this is just header files. Simply clone the repo to your disk. The Makefile currently looks for it in either your home directory or the current directory. If you have put it elsewhere, add `CUDNN_FRONTEND_PATH=/path/to/your/cudnn-frontend/include` to the `make` command-line.

## multi-GPU training

Make sure you install MPI and NCCL, e.g. on Linux:

```bash
sudo apt install openmpi-bin openmpi-doc libopenmpi-dev
```

For NCCL follow the instructions from the [official website](https://developer.nvidia.com/nccl/nccl-download) (e.g. network installer)

and then:

```bash
make train_gpt2cu
mpirun -np <number of GPUs> ./train_gpt2cu
```

or simply run one of our scripts under `./scripts/`.

## multi-node training

Make sure you've installed `NCCL` following instructions from [multi-GPU](#multi-gpu-training) section.

There are 3 ways we currently support that allow you to run multi-node training:
1) Use OpenMPI to exchange nccl id and initialize NCCL. See e.g. `./scripts/multi_node/run_gpt2_124M_mpi.sh` script for details.
2) Use shared file system to init NCCL. See `./scripts/multi_node/run_gpt2_124M_fs.sbatch` script for details.
3) Use TCP sockets to init NCCL. See `./scripts/multi_node/run_gpt2_124M_tcp.sbatch` script for details.

Note:
* If you're running in a slurm environment and your slurm doesn't support PMIx (which we assume will be a common situation given that `slurm-wlm` dropped PMIx support) you will have to use FS (2) or TCP (3) approach. To test whether your slurm supports PMIx run: `srun --mpi=list` and see whether you get `pmix` in the output.
* If you don't have slurm set up, you can kick off a multi-node run using `mpirun` - MPI (1).

None of these 3 methods is superior, we just offer you options so that you can run in your specific environment.

## experiments / sweeps

Just as an example process to sweep learning rates on a machine with 4 GPUs on TinyStories. Run a shell script `sweep.sh` (after you of course `chmod u+x sweep.sh`):

```bash
#!/bin/bash

learning_rates=(3e-5 1e-4 3e-4 1e-3)

for i in {0..3}; do
    export CUDA_VISIBLE_DEVICES=$i
    screen -dmS "tr$i" bash -c "./train_gpt2cu -i data/TinyStories -v 250 -s 250 -g 144 -l ${learning_rates[$i]} -o stories$i.log"
done

# you can bring these down with
# screen -ls | grep -E "tr[0-3]" | cut -d. -f1 | xargs -I {} screen -X -S {} quit
```

This example opens up 4 screen sessions and runs the four commands with different LRs. This writes the log files `stories$i.log` with all the losses, which you can plot as you wish in Python. A quick example of how to parse and plot these logfiles is in [dev/vislog.ipynb](dev/vislog.ipynb).

## repo

A few more words on what I want this repo to be:

First, I want `llm.c` to be a place for education. E.g. our `dev/cuda` folder is a place for a library of kernels for all the layers that are manually hand-written and very well documented, starting from very simple kernels all the way to more complex / faster kernels. If you have a new kernel with various different tradeoffs, please feel free to contribute it here.

That said, I also want `llm.c` to be very fast too, even practically useful to train networks. E.g. to start, we should be able to reproduce the big GPT-2 (1.6B) training run. This requires that we incorporate whatever fastest kernels there are, including the use of libraries such as cuBLAS, cuBLASLt, CUTLASS, cuDNN, etc. I also think doing so serves an educational purpose to establish an expert upper bound, and a unit of measurement, e.g. you could say that your manually written kernels are 80% of cuBLAS speed, etc. Then you can choose to do a super fast run, or you can choose to "drag and drop" whatever manual kernels you wish to use, and run with those.

However, as a constraint, I want to keep the mainline `llm.c` in the root folder simple and readable. If there is a PR that e.g. improves performance by 2% but it "costs" 500 lines of complex C code, and maybe an exotic 3rd party dependency, I may reject the PR because the complexity is not worth it. As a concrete example - making cuBLAS for matmuls the default in the root training loop is a no-brainer: it makes the mainline code much faster, it is a single line of interpretable code, and it is a very common dependency. On the side of this, we can have manual implementations that can compete with cuBLAS in `dev/cuda`.

Lastly, I will be a lot more sensitive to complexity in the root folder of the project, which contains the main / default files of the project. In comparison, the `dev/` folder is a bit more of a scratch space for us to develop a library of kernels or classes and share useful or related or educational code, and some of this code could be ok to be (locally) complex.

## notable forks

- AMD support
  - [llm.c](https://github.com/anthonix/llm.c) by @[anthonix](https://github.com/anthonix): support for AMD devices, such as the 7900 XTX

- C#
  - [llm.cs](https://github.com/azret/llm.cs) by @[azret](https://github.com/azret): a C# port of this project
  - [Llm.cs](https://github.com/nietras/Llm.cs) by @[nietras](https://github.com/nietras): a C# port of this project with focus on easy to get started on any platform. Clone and run ✅

- CUDA C++
  - [llm.cpp](https://github.com/gevtushenko/llm.c) by @[gevtushenko](https://github.com/gevtushenko): a port of this project using the [CUDA C++ Core Libraries](https://github.com/NVIDIA/cccl)
     - A presentation this fork was covered in [this lecture](https://www.youtube.com/watch?v=WiB_3Csfj_Q) in the [GPU MODE Discord Server](https://discord.gg/cudamode)

- C++/CUDA
  - [llm.cpp](https://github.com/zhangpiu/llm.cpp/tree/master/llmcpp) by @[zhangpiu](https://github.com/zhangpiu): a port of this project using the [Eigen](https://gitlab.com/libeigen/eigen), supporting CPU/CUDA.

- WebGPU C++
  - [gpu.cpp](https://github.com/AnswerDotAI/gpu.cpp) by @[austinvhuang](https://github.com/austinvhuang): a library for portable GPU compute in C++ using native WebGPU. Aims to be a general-purpose library, but also porting llm.c kernels to WGSL.
  
- C++
  - [llm.cpp](https://github.com/GaoYusong/llm.cpp) by @[GaoYusong](https://github.com/GaoYusong): a port of this project featuring a C++ single-header [tinytorch.hpp](https://github.com/GaoYusong/llm.cpp/blob/main/tinytorch.hpp) library

- Go
  - [llm.go](https://github.com/joshcarp/llm.go) by @[joshcarp](https://github.com/joshcarp): a Go port of this project

- Java
  - [llm.java](https://github.com/harryjackson/llm.java) by @[harryjackson](https://github.com/harryjackson): a Java port of this project

- Metal
  - [llm.metal](https://github.com/regrettable-username/llm.metal) by @[regrettable-username](https://github.com/regrettable-username): LLM training in simple, raw C/Metal Shading Language

- Mojo
  - [llm.🔥](https://github.com/dorjeduck/llm.mojo) by @[dorjeduck](https://github.com/dorjeduck): a Mojo port of this project

- OpenCL
  - [llm.c](https://github.com/krrishnarraj/llm.c) by @[krrishnarraj](https://github.com/krrishnarraj): an OpenCL port of this project

- Rust
  -  [llm.rs](https://github.com/yijunyu/llm.rs) by @[Yijun Yu](https://github.com/yijunyu): a Rust rewrite with the aim to have same performance
  -  [llm.rs](https://github.com/ToJen/llm.rs) by @[ToJen](https://github.com/ToJen): a Rust port of this project

- Swift
  - [llm.swift](https://github.com/otabuzzman/llm.swift) by @[otabuzzman](https://github.com/otabuzzman): a Swift port of this project

- Zig
  - [llm.zig](https://github.com/Saimirbaci/llm.zig) by @[saimirbaci](https://github.com/Saimirbaci): a Zig port of this project
 
- Habana Gaudi2
  - [llm.tpc](https://github.com/abhilash1910/llm.tpc) by @[abhilash1910](https://github.com/abhilash1910): a Habana Gaudi2 port of this project 

- Nim
  - [llm.nim](https://github.com/Vindaar/llm.nim) by @[Vindaar](https://github.com/Vindaar): a Nim port of this project

## discussions

Ways of organizing development:

- Experiencing a concrete issue with the repo? Use [Issues](https://github.com/karpathy/llm.c/issues).
- Have some code to contribute? Open a [PR](https://github.com/karpathy/llm.c/pulls)
- Chat about the repo, ask questions, etc.? Look at [Discussions](https://github.com/karpathy/llm.c/discussions).
- Something faster? I created a new `#llmc` channel on my [Zero to Hero Discord channel](https://discord.gg/3zy8kqD9Cp).

## license

MIT
