# gpt

[![PkgGoDev](https://pkg.go.dev/badge/github.com/itsubaki/gpt)](https://pkg.go.dev/github.com/itsubaki/gpt)
[![tests](https://github.com/itsubaki/gpt/workflows/tests/badge.svg)](https://github.com/itsubaki/gpt/actions)

A GPT implementation in Go from scratch.

## Quick Start

``` shell
% make testdata example
```

```python
### Instruction:
check if number is prime

### Response:
def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0:
            return False
    return True
```

## Architecture

```
Token IDs
    ↓
Embedding
    ↓
┌─────────────────────────────┐
│ Transformer Block × N       │
│                             │
│ RMSNorm                     │
│   ↓                         │
│ Multi-Head Attention + RoPE │
│   ↓                         │
│ Residual                    │
│   ↓                         │
│ RMSNorm                     │
│   ↓                         │
│ SwiGLU                      │
│   ↓                         │
│ Residual                    │
└─────────────────────────────┘
    ↓
RMSNorm
    ↓
Linear
    ↓
Logits
```

## BPE Tokenizer Training

```shell
% make dl
curl -fs -o testdata/tiny_codes.txt      https://raw.githubusercontent.com/oreilly-japan/deep-learning-from-scratch-6/refs/heads/main/codebot/tiny_codes.txt
curl -fs -o testdata/tiny_codes_sft.json https://raw.githubusercontent.com/oreilly-japan/deep-learning-from-scratch-6/refs/heads/main/codebot/tiny_codes_sft.json
```

```shell
% make bpetrain
go run cmd/bpetrain/main.go -vocab-size 1000
Training BPE 100%|██████████████████████████████| 743/743
saved merge rules to testdata/merge_rules.gob
...
995 -> "cle"
996 -> " on"
997 -> " R"
998 -> "ery"
999 -> "<|endoftext|>"

byte count: 6487033
token count: 2677398
compression ratio: 2.4228870717017044
encoding time: 1.295052208s
saved tokens to testdata/tiny_codes.bin
```

```shell
% make tokenize
go run cmd/tokenize/main.go --text 'def is_prime(n: int) -> bool: return n >= 2 and all(n % i for i in range(2, int(n**0.5) + 1))'
"def"(304) " is"(381) "_"( 95) "prime"(973) "("( 40) "n"(110) ":"( 58) " int"(871) ")"( 41) " -"(447) ">"( 62) " b"(345) "o"(111) "ol"(419) ":"( 58) " return"(307) " n"(291) " >"(538) "="( 61) " 2"(371) " and"(411) " all"(895) "("( 40) "n"(110) " %"(596) " i"(274) " for"(318) " i"(274) " in"(290) " range"(393) "("( 40) "2"( 50) ","( 44) " int"(871) "("( 40) "n"(110) "**"(923) "0"( 48) "."( 46) "5"( 53) ")"( 41) " +"(347) " 1"(314) "))"(379)
```

Newly trained BPE rules match CodeBot on `tiny_codes.txt` (743 merges and 2,677,398 token IDs). Existing Go checkpoints require their original merge rules. Loading an unversioned rules file selects the original whitespace handling.

## Pre-Training

```shell
% make pretrain
go run cmd/pretrain/main.go
Pre-Training 100%|██████████████████████████████| 20000/20000
```

Pre-training saves a checkpoint every 100 iterations and at the end of training.
The default path is `<model-path>.checkpoint`. Use `--checkpoint-path` to choose another file.
Keep the checkpoint separate from the token file, model outputs, and `loss.csv`.

```shell
% go run ./cmd/pretrain --resume --max-iters 30000
```

Use the same token file. The checkpoint supplies the model configuration, weights,
AdamW state, gradient clipping threshold, batch size, and shuffle position.
Resuming rebuilds `loss.csv` from the saved history and trains up to
`--max-iters` total iterations, including completed iterations.

<img src="https://raw.githubusercontent.com/itsubaki/gpt/refs/heads/images/loss.png">

```shell
% make generate
go run cmd/generate/main.go --prompt 'def add(a, b):'
```

```
def add(a, b):
    if b == 0:
        return (a)
    return a + b

print(a, b)
```

## Supervised Fine-Tuning (SFT)

SFT uses the maximum context length stored in the pretrained model.

```shell
%  make sft
go run cmd/sft/main.go
SFT          100%|██████████████████████████████| 500/500
```

<img src="https://raw.githubusercontent.com/itsubaki/gpt/refs/heads/images/loss_sft.png">

```shell
% make chat
go run cmd/chat/main.go --prompt 'create a for loop from 1 to 5'
```

```
### Instruction:
create a for loop from 1 to 5

### Response:
for i in range(1, 6):
    print(i)
```

```
### Instruction:
Who are you?

### Response:
I'm CodeBot. How can I assist you today?
```

```
### Instruction:
3+9=

### Response:
12
```

## Group Relative Policy Optimization (GRPO)

```shell
%  make grpo
go run cmd/grpo/main.go
GRPO         100%|██████████████████████████████| 100/100
```

<img src="https://raw.githubusercontent.com/itsubaki/gpt/refs/heads/images/loss_grpo.png">

```shell
% make eval
go run cmd/eval/main.go --model-path testdata/model_gpt_sft.gob  --batch-size 20
4+6=10 true
9+5=15 false
5+3=6  false
9+4=13 true
...
accuracy: 60 %

go run cmd/eval/main.go --model-path testdata/model_gpt_grpo.gob --batch-size 20
7+3=10 true
3+5=8  true
6+4=10 true
9+4=13 true
...
accuracy: 100 %
```

## Notes

### Code completion before and after SFT

Next-token accuracy on Python code fell after supervised fine-tuning (SFT) in both Go models and in the book's Python implementation. Each row compares the pretrained and SFT checkpoints on the same 512 target tokens across eight evenly spaced windows.

| Model | Pretrained | After SFT |
|---|---:|---:|
| Go, multi-head attention (MHA) | 446/512 (87.1%) | 312/512 (60.9%) |
| Go, grouped-query attention (6 query heads, 2 KV heads) | 452/512 (88.3%) | 311/512 (60.7%) |
| Python, CodeBot (MHA) | 404/512 (78.9%) | 329/512 (64.3%) |

Each window starts with one input token followed by 64 targets. Context resets at each window boundary. At each position, the model receives the preceding ground-truth tokens (teacher forcing). A prediction counts as correct when the highest-scoring token matches the next token in the corpus.

The Go runs used `testdata/tiny_codes.bin`. The Python evaluation used the book's [CodeBot implementation](https://github.com/itsubaki/deep-learning-from-scratch-6/blob/c9b6e2ed531b08dd9f451a091a34e9645148e2e2/codebot/model.py) in evaluation mode with the [published checkpoints](https://huggingface.co/datasets/koki0702/zero-llm-data/tree/main/codebot) (`model_pretrain.pt` and `model_sft.pt`) and `codebot/tiny_codes.bin`. The Go scores above used the original Go tokenizer, which split whitespace differently. Compare checkpoints within each row.

### Larger samples from the Python CodeBot corpus

The drop persisted across two larger samples of 16,384 targets each. For each sample, window starts were evenly spaced from the first token to the last possible start for a full window.

| Windows × targets per window | Pretrained | After SFT | Windows with lower accuracy after SFT |
|---|---:|---:|---:|
| 256 × 64 | 12,973/16,384 (79.2%) | 9,907/16,384 (60.5%) | 253/256 |
| 64 × 256 | 14,138/16,384 (86.3%) | 10,026/16,384 (61.2%) | 64/64 |

SFT updates all model parameters to predict responses to instructions, without mixing in the original pretraining objective. The drop in code completion accuracy is consistent with forgetting during fine-tuning, but these comparisons do not establish the cause or demonstrate overfitting.

This measures next-token prediction with correct context, rather than the correctness of freely generated programs. The samples come from the pretraining corpus, so these results do not measure generalization to unseen code.

## References

- [ゼロから作るDeep Learning ❻](https://www.oreilly.co.jp/books/9784814401611/)
- [oreilly-japan/deep-learning-from-scratch-6](https://github.com/oreilly-japan/deep-learning-from-scratch-6)
