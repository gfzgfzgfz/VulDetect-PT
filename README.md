# VulDetect-PT

VulDetect-PT is a prompt-tuning approach for statement-level software vulnerability
detection using pre-trained code models. It builds CodeLlama fill-in-the-middle
inputs with soft prompts, fuses statement-type prompts and sliced-code segment
prompts, and predicts vulnerable / non-vulnerable labels at the statement level.

This repository contains the method implementation (`method.py`). The dataset is
distributed separately via Baidu Netdisk (see [Dataset](#dataset)).

## Repository structure

```
.
├── method.py        # VulDetect-PT model and training / inference entry point
├── README.md
└── 数据集/           # Not tracked in Git; download from Baidu Netdisk (see below)
    ├── full_data_vul_lines_all.csv       # BigVul dataset (statement-level labels)
    ├── 2015-10-27-openssl-v1-0-1e.zip    # OpenSSL project source snapshot
    └── 2015-10-27-ffmpeg-v1-2-2.zip      # FFmpeg project source snapshot
```

## Requirements

- Python 3.8+
- PyTorch
- Transformers
- A local CodeLlama-7B model directory with fill-in-the-middle (`<PRE>`/`<SUF>`/`<MID>`) tokens

```bash
pip install torch transformers
```

## Dataset

The dataset is not stored in this repository because the files exceed GitHub's
100 MB per-file limit. Download it from Baidu Netdisk:

- Link: https://pan.baidu.com/s/1115_a4Ew2-k3VZbMAiTN3g?pwd=zh6j
- Extraction code: `zh6j`

After downloading, place the files under a `数据集/` folder as shown above.

### Dataset contents

- **`full_data_vul_lines_all.csv`** — the BigVul dataset. Each row is a function
  with metadata (`commit_id`, `CWE ID`, `CVE ID`, `project`), the function code
  before and after the fix (`func_before`, `func_after`), a function-level
  vulnerability flag (`vul`), and statement-level vulnerable-line annotations
  (`vul_lines`). The `vul_lines` field enables fine-grained statement-level
  localization.
- **`2015-10-27-openssl-v1-0-1e.zip` / `2015-10-27-ffmpeg-v1-2-2.zip`** — source
  snapshots of the OpenSSL and FFmpeg projects, used to recover full file context
  for program slicing (AST / PDG construction).

### Preparing training data

`method.py` consumes a JSONL file, one record per code segment:

```json
{
  "project": "openssl",
  "function_id": "CVE-xxxx:file.c:foo",
  "lines": ["int x = ...;", "if (...) {", "..."],
  "labels": [0, 1, 0],
  "statement_types": ["IdentifierDeclStatement", "Condition", "ExpressionStatement"],
  "segment_label": 1,
  "slice_lines": [0, 1, 2]
}
```

Field notes:

- `lines` — the statements of the code segment, in order.
- `labels` — per-statement labels (`1` vulnerable, `0` not). If omitted, the
  `segment_label` is broadcast to every line.
- `statement_types` — one of `Function`, `IdentifierDeclStatement`, `Condition`,
  `ExpressionStatement`, `Return`. If omitted, a lightweight regex-based
  classifier assigns a type automatically.
- `segment_label` — coarse-grained (function/segment) vulnerability label.
- `slice_lines` — line indices produced by your slicer. If omitted, a fallback
  heuristic selects a window around candidate vulnerability nodes (API calls,
  pointer dereferences, array accesses, arithmetic expressions).

To reproduce the paper's setup, convert `full_data_vul_lines_all.csv` into this
JSONL format: use `func_before` (split into lines) as `lines`, `vul_lines` to
derive per-statement `labels`, `vul` as `segment_label`, and replace the fallback
`statement_types` / `slice_lines` with AST/PDG outputs from your static-analysis
pipeline for final experiments.

## Usage — `method.py`

Set the local CodeLlama path with `--model_path` (or the `CODELLAMA_PATH`
environment variable). The backbone stays frozen by default; only soft prompts,
the soft verbalizer, and the fusion/prediction heads are trained.

### Train and predict

```bash
python method.py \
  --model_path /path/to/CodeLlama-7b \
  --train_jsonl data/train.jsonl \
  --test_jsonl data/test.jsonl \
  --output_jsonl predictions.jsonl \
  --epochs 3 \
  --batch_size 1 \
  --max_length 512
```

### Inference only

```bash
python method.py \
  --model_path /path/to/CodeLlama-7b \
  --test_jsonl data/test.jsonl \
  --output_jsonl predictions.jsonl
```

### Key arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--model_path` | `CODELLAMA_PATH` env | Local CodeLlama-7B directory (required). |
| `--train_jsonl` | none | Training JSONL. Omit to skip training. |
| `--test_jsonl` | none | Test JSONL. Omit to skip inference. |
| `--output_jsonl` | `predictions.jsonl` | Where predictions are written. |
| `--epochs` | 3 | Training epochs. |
| `--lr` | 2e-5 | Learning rate. |
| `--batch_size` | 1 | Batch size. |
| `--max_length` | 512 | Max token length per input. |
| `--num_soft_prompt_tokens` | 8 | Number of soft prompt tokens. |
| `--freeze_codellama` / `--unfreeze_codellama` | frozen | Freeze the backbone (default) or fine-tune it for ablations. |
| `--torch_dtype` | `bfloat16` | `float16`, `bfloat16`, or `float32`. |
| `--device_map` | `auto` | Device placement for the backbone. |

### Output format

Each line of the output JSONL is one statement-level prediction:

```json
{"source_id": "CVE-xxxx:file.c:foo", "line_index": 1, "label": 1, "prediction": 1, "vulnerable_probability": 0.87}
```
