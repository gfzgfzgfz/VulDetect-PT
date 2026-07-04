"""
VulDetect-PT method implementation.

This file follows the method described in the paper:
1. Load a local CodeLlama-7B model.
2. Build CodeLlama infilling inputs with <PRE>/<SUF>/<MID> plus soft prompts.
3. Fuse statement-type prompts and sliced-code segment prompts.
4. Predict vulnerable/non-vulnerable labels at statement level.

The script is intentionally not executed here. It is designed as a runnable
research implementation once local data and a local CodeLlama path are supplied.

Expected JSONL data format, one sample per code segment:
{
  "project": "openssl",
  "function_id": "CVE-xxxx:file.c:foo",
  "lines": ["int x = ...;", "if (...) {", "..."],
  "labels": [0, 1, 0],
  "statement_types": ["IdentifierDeclStatement", "Condition", "ExpressionStatement"],
  "segment_label": 1,
  "slice_lines": [0, 1, 2]
}

If statement_types or slice_lines are absent, lightweight fallback heuristics are
used. For final experiments, replace those heuristics with AST/PDG outputs from
your static-analysis pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


STATEMENT_TYPES = [
    "Function",
    "IdentifierDeclStatement",
    "Condition",
    "ExpressionStatement",
    "Return",
]
STATEMENT_TYPE_TO_ID = {name: idx for idx, name in enumerate(STATEMENT_TYPES)}


@dataclass
class MethodConfig:
    model_path: str
    max_length: int = 512
    hidden_size: int = 4096
    num_classes: int = 2
    num_soft_prompt_tokens: int = 8
    dropout: float = 0.1
    freeze_codellama: bool = True
    local_files_only: bool = True
    torch_dtype: str = "bfloat16"
    device_map: str = "auto"


@dataclass
class StatementExample:
    text: str
    label: int
    statement_type: str
    slice_context: str
    segment_label: int
    source_id: str
    line_index: int


def classify_statement_type(line: str) -> str:
    """Fallback statement-type classifier used when AST labels are unavailable."""
    stripped = line.strip()
    if re.match(r"^[A-Za-z_][\w\s\*]*\s+[A-Za-z_]\w*\s*\([^;]*\)\s*\{?$", stripped):
        return "Function"
    if stripped.startswith(("if", "else if", "while", "for", "switch")):
        return "Condition"
    if stripped.startswith("return"):
        return "Return"
    if re.match(r"^(const\s+)?(unsigned\s+|signed\s+)?(int|char|short|long|float|double|size_t|void|bool|struct)\b", stripped):
        return "IdentifierDeclStatement"
    return "ExpressionStatement"


def candidate_vulnerability_nodes(lines: Sequence[str]) -> List[int]:
    """
    Lightweight fallback for locating slicing criteria.

    The paper uses AST traversal to identify API calls, pointer references,
    array accesses, and arithmetic expressions. This fallback approximates those
    criteria so the data pipeline remains usable before plugging in AST/PDG.
    """
    patterns = [
        r"\b(memcpy|memmove|strcpy|strncpy|strcat|sprintf|snprintf|scanf|gets|malloc|free)\s*\(",
        r"\*\s*[A-Za-z_]\w*|[A-Za-z_]\w*\s*->\s*[A-Za-z_]\w*",
        r"[A-Za-z_]\w*\s*\[[^\]]+\]",
        r"[A-Za-z_]\w*\s*(\+|-|\*|/|%)\s*[A-Za-z_0-9]",
    ]
    selected = []
    for idx, line in enumerate(lines):
        if any(re.search(pattern, line) for pattern in patterns):
            selected.append(idx)
    return selected


def build_slice_context(lines: Sequence[str], slice_lines: Optional[Sequence[int]] = None, window: int = 2) -> str:
    """
    Build a sliced-code prompt context.

    If slice_lines is supplied by an external static analyzer, it is used
    directly. Otherwise, a small forward/backward window around candidate
    vulnerability nodes is used as a practical fallback.
    """
    if slice_lines is None:
        centers = candidate_vulnerability_nodes(lines)
        if not centers:
            centers = list(range(min(len(lines), 3)))
        indices = set()
        for center in centers:
            for pos in range(max(0, center - window), min(len(lines), center + window + 1)):
                indices.add(pos)
        slice_lines = sorted(indices)
    return "\n".join(lines[i] for i in slice_lines if 0 <= i < len(lines))


CODELLAMA_PREFIX_TOKEN = "<PRE>"
CODELLAMA_SUFFIX_TOKEN = "<SUF>"
CODELLAMA_MIDDLE_TOKEN = "<MID>"


def validate_codellama_infill_tokens(tokenizer) -> None:
    """Ensure the tokenizer exposes CodeLlama fill-in-the-middle tokens."""
    unk_id = getattr(tokenizer, "unk_token_id", None)
    missing = []
    for token in (CODELLAMA_PREFIX_TOKEN, CODELLAMA_SUFFIX_TOKEN, CODELLAMA_MIDDLE_TOKEN):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is None or (unk_id is not None and token_id == unk_id):
            missing.append(token)
    if missing:
        joined = ", ".join(missing)
        raise ValueError(
            f"The tokenizer does not define CodeLlama infilling token(s): {joined}. "
            "Use a CodeLlama tokenizer with fill-in-the-middle support."
        )


def build_codellama_infill_prompt(statement: str, slice_context: str) -> str:
    """
    Serialize the paper's abstract [X]/[MASK] prompt for CodeLlama.

    The paper uses [X] for the code input and [MASK] for the prediction slot.
    CodeLlama does not consume literal [CLS], [SEP], or [MASK] tokens, so the
    implementation maps the template to its FIM format:
    <PRE> prefix <SUF> suffix <MID>.
    """
    prefix = (
        "Slice context:\n"
        f"{slice_context}\n"
        "Target statement:\n"
        f"{statement}\n"
    )
    suffix = (
        "\nTask: determine whether the target statement is vulnerable.\n"
        "Label words: bad = vulnerable; good = non-vulnerable.\n"
        "Answer:"
    )
    return f"{CODELLAMA_PREFIX_TOKEN}{prefix}{CODELLAMA_SUFFIX_TOKEN}{suffix}{CODELLAMA_MIDDLE_TOKEN}"


class VulnerabilityJsonlDataset(Dataset):
    """Flatten segment-level JSONL records into statement-level examples."""

    def __init__(self, path: str | Path):
        self.examples: List[StatementExample] = []
        path = Path(path)
        with path.open("r", encoding="utf-8") as handle:
            for row_no, raw in enumerate(handle, start=1):
                if not raw.strip():
                    continue
                record = json.loads(raw)
                lines = record["lines"]
                labels = record.get("labels", [record.get("segment_label", 0)] * len(lines))
                statement_types = record.get("statement_types")
                if statement_types is None:
                    statement_types = [classify_statement_type(line) for line in lines]
                slice_context = build_slice_context(lines, record.get("slice_lines"))
                source_id = record.get("function_id") or f"{path.name}:{row_no}"
                segment_label = int(record.get("segment_label", max(labels) if labels else 0))
                for idx, line in enumerate(lines):
                    self.examples.append(
                        StatementExample(
                            text=line,
                            label=int(labels[idx]),
                            statement_type=statement_types[idx],
                            slice_context=slice_context,
                            segment_label=segment_label,
                            source_id=source_id,
                            line_index=idx,
                        )
                    )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> StatementExample:
        return self.examples[index]


class VulDetectCollator:
    """Tokenize statement text plus sliced-code context for CodeLlama."""

    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length
        validate_codellama_infill_tokens(tokenizer)
        self.tokenizer.truncation_side = "left"

    def __call__(self, batch: Sequence[StatementExample]) -> Dict[str, torch.Tensor | List[str]]:
        texts = [build_codellama_infill_prompt(item.text, item.slice_context) for item in batch]
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        type_ids = [STATEMENT_TYPE_TO_ID.get(item.statement_type, STATEMENT_TYPE_TO_ID["ExpressionStatement"]) for item in batch]
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "type_ids": torch.tensor(type_ids, dtype=torch.long),
            "segment_labels": torch.tensor([item.segment_label for item in batch], dtype=torch.long),
            "labels": torch.tensor([item.label for item in batch], dtype=torch.long),
            "source_ids": [item.source_id for item in batch],
            "line_indices": torch.tensor([item.line_index for item in batch], dtype=torch.long),
        }


class SoftVerbalizer(nn.Module):
    """
    Learnable label-word mapping.

    The paper maps encoded statement representations h(x) to category vectors
    v_i. Scores are computed as dot products h(x) * v_i.
    """

    def __init__(self, hidden_size: int, num_classes: int):
        super().__init__()
        self.label_vectors = nn.Parameter(torch.empty(num_classes, hidden_size))
        nn.init.normal_(self.label_vectors, mean=0.0, std=0.02)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden @ self.label_vectors.t()


class VulDetectPT(nn.Module):
    """
    Prompt-tuned statement-level vulnerability detector using local CodeLlama.

    Core fusion follows the paper:
    T = W_t * t + b_t
    H = [T; V]
    P = [L; S]
    Z = [P; X]
    """

    def __init__(self, config: MethodConfig):
        super().__init__()
        self.config = config
        dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }.get(config.torch_dtype, torch.bfloat16)

        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_path,
            local_files_only=config.local_files_only,
            use_fast=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.codellama = AutoModelForCausalLM.from_pretrained(
            config.model_path,
            local_files_only=config.local_files_only,
            torch_dtype=dtype,
            device_map=config.device_map,
            output_hidden_states=True,
        )
        self.hidden_size = int(getattr(self.codellama.config, "hidden_size", config.hidden_size))

        if config.freeze_codellama:
            for param in self.codellama.parameters():
                param.requires_grad = False

        self.soft_prompt = nn.Parameter(torch.empty(config.num_soft_prompt_tokens, self.hidden_size))
        nn.init.normal_(self.soft_prompt, mean=0.0, std=0.02)

        self.type_embedding = nn.Embedding(len(STATEMENT_TYPES), len(STATEMENT_TYPES))
        self.type_embedding.weight.data.copy_(torch.eye(len(STATEMENT_TYPES)))
        self.type_embedding.weight.requires_grad = False
        self.type_projection = nn.Linear(len(STATEMENT_TYPES), self.hidden_size)

        self.segment_label_embedding = nn.Embedding(config.num_classes, self.hidden_size)
        self.slice_projection = nn.Linear(self.hidden_size * 2, self.hidden_size)
        self.fusion_projection = nn.Linear(self.hidden_size * 2, self.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.verbalizer = SoftVerbalizer(self.hidden_size, config.num_classes)

    def _last_token_pool(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        lengths = attention_mask.sum(dim=1).clamp(min=1) - 1
        batch = torch.arange(hidden.size(0), device=hidden.device)
        return hidden[batch, lengths]

    def _move_prompt_heads(self, device: torch.device) -> None:
        """Keep lightweight prompt/fusion heads on the same device as pooled states."""
        self.type_embedding.to(device)
        self.type_projection.to(device)
        self.segment_label_embedding.to(device)
        self.slice_projection.to(device)
        self.fusion_projection.to(device)
        self.verbalizer.to(device)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        type_ids: torch.Tensor,
        segment_labels: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        token_embedder = self.codellama.get_input_embeddings()
        embed_device = token_embedder.weight.device
        input_ids = input_ids.to(embed_device)
        attention_mask = attention_mask.to(embed_device)
        token_embeds = token_embedder(input_ids)
        batch_size = token_embeds.size(0)

        soft_prompt = self.soft_prompt.unsqueeze(0).expand(batch_size, -1, -1).to(
            device=token_embeds.device,
            dtype=token_embeds.dtype,
        )
        prompt_mask = torch.ones(
            batch_size,
            soft_prompt.size(1),
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        inputs_embeds = torch.cat([soft_prompt, token_embeds], dim=1)
        full_attention_mask = torch.cat([prompt_mask, attention_mask], dim=1)

        outputs = self.codellama(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        hidden_states = outputs.hidden_states[-1]
        statement_vector = self._last_token_pool(hidden_states, full_attention_mask)
        self._move_prompt_heads(statement_vector.device)
        type_ids = type_ids.to(statement_vector.device)
        segment_labels = segment_labels.to(statement_vector.device)

        one_hot_type = self.type_embedding(type_ids)
        type_vector = self.type_projection(one_hot_type.to(statement_vector.dtype))
        type_fused = self.fusion_projection(torch.cat([type_vector, statement_vector], dim=-1))

        segment_vector = self.segment_label_embedding(segment_labels).to(type_fused.dtype)
        slice_prompt_vector = self.slice_projection(torch.cat([segment_vector, statement_vector], dim=-1))
        fused_vector = self.dropout(type_fused + slice_prompt_vector)
        logits = self.verbalizer(fused_vector)

        result = {"logits": logits, "probs": F.softmax(logits, dim=-1)}
        if labels is not None:
            result["loss"] = F.cross_entropy(logits, labels.to(logits.device))
        return result


def build_model_and_tokenizer(args: argparse.Namespace) -> VulDetectPT:
    model_path = args.model_path or os.environ.get("CODELLAMA_PATH")
    if not model_path:
        raise ValueError("Provide --model_path or set CODELLAMA_PATH to the local CodeLlama directory.")
    config = MethodConfig(
        model_path=model_path,
        max_length=args.max_length,
        num_soft_prompt_tokens=args.num_soft_prompt_tokens,
        freeze_codellama=args.freeze_codellama,
        local_files_only=not args.allow_remote_files,
        torch_dtype=args.torch_dtype,
        device_map=args.device_map,
    )
    return VulDetectPT(config)


def train_one_epoch(model: VulDetectPT, dataloader: DataLoader, optimizer: torch.optim.Optimizer) -> float:
    model.train()
    total_loss = 0.0
    steps = 0
    for batch in dataloader:
        labels = batch.pop("labels")
        batch.pop("source_ids", None)
        batch.pop("line_indices", None)
        outputs = model(**batch, labels=labels)
        loss = outputs["loss"]
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss.detach().cpu())
        steps += 1
    return total_loss / max(steps, 1)


@torch.no_grad()
def predict(model: VulDetectPT, dataloader: DataLoader) -> List[Dict[str, object]]:
    model.eval()
    rows: List[Dict[str, object]] = []
    for batch in dataloader:
        source_ids = batch.pop("source_ids")
        line_indices = batch.pop("line_indices")
        labels = batch.pop("labels")
        outputs = model(**batch)
        probs = outputs["probs"].detach().cpu()
        preds = probs.argmax(dim=-1)
        for idx in range(len(source_ids)):
            rows.append(
                {
                    "source_id": source_ids[idx],
                    "line_index": int(line_indices[idx]),
                    "label": int(labels[idx]),
                    "prediction": int(preds[idx]),
                    "vulnerable_probability": float(probs[idx, 1]),
                }
            )
    return rows


def make_dataloader(path: str | Path, tokenizer, max_length: int, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = VulnerabilityJsonlDataset(path)
    collator = VulDetectCollator(tokenizer, max_length=max_length)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collator)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VulDetect-PT with local CodeLlama.")
    parser.add_argument("--model_path", default=None, help="Local CodeLlama-7B directory. Overrides CODELLAMA_PATH.")
    parser.add_argument("--train_jsonl", default=None, help="Training JSONL file.")
    parser.add_argument("--test_jsonl", default=None, help="Test JSONL file.")
    parser.add_argument("--output_jsonl", default="predictions.jsonl", help="Prediction output path.")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--num_soft_prompt_tokens", type=int, default=8)
    parser.add_argument(
        "--freeze_codellama",
        dest="freeze_codellama",
        action="store_true",
        default=True,
        help="Keep the CodeLlama backbone frozen during prompt tuning. This is the default.",
    )
    parser.add_argument(
        "--unfreeze_codellama",
        dest="freeze_codellama",
        action="store_false",
        help="Update the CodeLlama backbone; intended only for full fine-tuning ablations.",
    )
    parser.add_argument("--allow_remote_files", action="store_true")
    parser.add_argument("--torch_dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--device_map", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = build_model_and_tokenizer(args)

    if args.train_jsonl:
        train_loader = make_dataloader(
            args.train_jsonl,
            model.tokenizer,
            args.max_length,
            args.batch_size,
            shuffle=True,
        )
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
        for _ in range(args.epochs):
            train_one_epoch(model, train_loader, optimizer)

    if args.test_jsonl:
        test_loader = make_dataloader(
            args.test_jsonl,
            model.tokenizer,
            args.max_length,
            args.batch_size,
            shuffle=False,
        )
        predictions = predict(model, test_loader)
        with Path(args.output_jsonl).open("w", encoding="utf-8") as handle:
            for row in predictions:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
