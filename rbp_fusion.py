"""Portable RBP-motif fusion: pretrained M1 + pretrained M2 + replaceable M3.

Architecture (the sequence encoder never queries M1/M2 through attention):
    UTR -> M1 7-mer profile --+-> M1<->M2 attention -> mean/max pooling --+
    UTR + cell -> M2 --------+                                         +-> task head
    UTR -> replaceable sequence encoder -> sequence attention pooling -+

Only torch is needed to import this file. Optional backends use transformers
or the official UTR-LM source. Training additionally uses numpy for splits.
No local project modules, datasets or drive-specific paths are imported.

Python API:
    encoder = YourEncoder()  # hidden_size; forward(strings) -> (tokens, valid_mask)
    upstream = RBPFeatures.from_pretrained("pretrained_rbp.pt")
    model = RBPFusion(encoder, upstream, outputs=1)
    model.fit_normalization(training_sequences, cell="K562")
    optimizer = torch.optim.AdamW(model.parameter_groups())
    prediction = model(sequences, cell="K562")
    loss = torch.nn.functional.mse_loss(prediction, labels)
    loss.backward()  # updates M1 profile, all M2, M3, fusion and head
    optimizer.step()

CLI: python rbp_fusion.py --help
The bundled upstream weights alone are NOT a fitted downstream predictor.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import importlib
import importlib.util
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import torch
from torch import nn
from torch.nn import functional as F


FORMAT = "rbp-motif-upstream-v1"
TASK_FORMAT = "rbp-motif-task-v1"
INFERENCE_FORMAT = "rbp-motif-utrlm-inference-v1"
ENSEMBLE_FORMAT = "rbp-motif-ensemble-v1"
BASES = {base: i + 1 for i, base in enumerate("ACGT")}


def clean(sequence: str) -> str:
    value = str(sequence).strip().upper().replace("U", "T")
    if len(value) < 7 or any(base not in "ACGTN" for base in value):
        raise ValueError("Provide UTR sequences of >=7 nt using A/C/G/T/U/N only")
    if not any(set(value[i:i + 7]) <= set("ACGT") for i in range(len(value) - 6)):
        raise ValueError("Each sequence needs at least one unambiguous 7-mer")
    return value


def window_starts(length: int, width: int, stride: int) -> list[int]:
    if width < 7 or not 1 <= stride <= width:
        raise ValueError("Require width>=7 and 1<=stride<=width")
    last = max(0, length - width)
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


def kmer_ids(sequences: list[str], device) -> torch.Tensor:
    rows = []
    for sequence in sequences:
        ids = []
        for start in range(len(sequence) - 6):
            word = sequence[start:start + 7]
            if all(base in BASES for base in word):
                index = 0
                for base in word:
                    index = index * 4 + BASES[base] - 1
                ids.append(index)
        rows.append(ids)
    result = torch.full((len(rows), max(map(len, rows))), -1, dtype=torch.long, device=device)
    for index, row in enumerate(rows):
        result[index, :len(row)] = torch.tensor(row, dtype=torch.long, device=device)
    return result


class Module1(nn.Module):
    """Full trained-model-derived RBP x 4**7 preference table, not a protein encoder."""

    def __init__(self, profiles: torch.Tensor, coverage: torch.Tensor):
        super().__init__()
        self.profile = nn.Parameter(profiles.detach().float().clone())
        self.register_buffer("coverage", coverage.detach().float().clone())

    def forward(self, ids):
        valid = ids >= 0
        values = self.profile[:, ids.clamp_min(0)].permute(1, 0, 2)
        mask = valid[:, None]
        mean = values.masked_fill(~mask, 0).sum(2) / mask.sum(2).clamp_min(1)
        maximum = values.masked_fill(~mask, -1e4).amax(2)
        return torch.stack([mean, maximum], dim=2)


class Module2(nn.Module):
    """Exact CNN/Transformer parameter layout of the pretrained binding model.

    Short UTRs are right-padded with zero tokens. Encoder padding behavior is
    preserved from pretraining (no new attention padding mask is introduced).
    """

    def __init__(self, num_rbps: int, num_cells: int, d_model=64, nhead=4,
                 layers=3, dropout=0.1, conv_kernels=(5, 7, 9),
                 window_nt=150, rbp_guided_attention=True):
        super().__init__()
        if not rbp_guided_attention:
            raise ValueError("This fusion implementation requires RBP-guided M2 weights")
        self.window_nt = int(window_nt)
        self.conv_kernels = tuple(conv_kernels)
        self.token_embedding = nn.Embedding(6, d_model, padding_idx=0)
        if self.conv_kernels:
            if any(kernel % 2 == 0 for kernel in self.conv_kernels):
                raise ValueError("Convolution kernels must be odd")
            self.conv_branches = nn.ModuleList([
                nn.Conv1d(d_model, d_model, kernel, padding=kernel // 2)
                for kernel in self.conv_kernels
            ])
            self.conv_projection = nn.Conv1d(d_model * len(self.conv_kernels), d_model, 1)
            self.conv_norm = nn.LayerNorm(d_model)
            self.conv_dropout = nn.Dropout(dropout)
        self.position_embedding = nn.Parameter(torch.randn(1, window_nt + 1, d_model) * .02)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, d_model * 4, dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.rna_norm = nn.LayerNorm(d_model)
        self.rbp_embedding = nn.Embedding(num_rbps, d_model)
        self.rbp_attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.guided_norm = nn.LayerNorm(d_model)
        self.cell_embedding = nn.Embedding(num_cells, d_model)
        self.classifier = nn.Sequential(nn.Linear(d_model * 5, d_model * 2), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(d_model * 2, 1))

    def forward(self, windows, cell_id: int):
        tokens = self.token_embedding(windows)
        if self.conv_kernels:
            local = torch.cat([F.gelu(branch(tokens.transpose(1, 2)))
                               for branch in self.conv_branches], dim=1)
            tokens = self.conv_norm(tokens + self.conv_dropout(
                self.conv_projection(local).transpose(1, 2)))
        encoded = self.encoder(torch.cat([
            self.cls_token.expand(len(windows), -1, -1), tokens
        ], dim=1) + self.position_embedding)
        rbp = self.rbp_embedding.weight[None].expand(len(windows), -1, -1)
        guided, _ = self.rbp_attention(rbp, encoded[:, 1:], encoded[:, 1:], need_weights=False)
        rna = self.guided_norm(self.rna_norm(encoded[:, 0])[:, None] + guided)
        cell = self.cell_embedding.weight[cell_id][None, None].expand_as(rbp)
        features = torch.cat([rna, rbp, torch.abs(rna - rbp), rna * rbp, cell], dim=2)
        return self.classifier(features).squeeze(-1).sigmoid()


def validate_bundle(saved: dict):
    if saved.get("format") != FORMAT:
        raise ValueError("Unsupported upstream bundle format")
    names, cells = saved["rbp_names"], saved["cell_to_id"]
    profiles, coverage, valid = saved["m1_profiles"], saved["m1_coverage"], saved["m2_valid"]
    count = len(names)
    if len(set(names)) != count or sorted(cells.values()) != list(range(len(cells))):
        raise ValueError("Invalid or duplicate RBP/cell identifiers")
    if profiles.shape != (count, 4 ** 7) or coverage.shape != (count,) or valid.shape != (count,):
        raise ValueError("RBP table, masks and metadata do not align")
    if not torch.isfinite(profiles).all() or not ((coverage == 0) | (coverage == 1)).all():
        raise ValueError("Invalid M1 weights or coverage")
    if not ((valid == 0) | (valid == 1)).all() or not coverage.any() or not valid.any():
        raise ValueError("Invalid or empty RBP validity masks")
    config = saved["m2_config"]
    if config["num_rbps"] != count or config["num_cells"] != len(cells):
        raise ValueError("M2 architecture does not match RBP/cell metadata")


def save_pretrained_bundle(path, *, profiles, coverage, rbp_names, cell_to_id,
                           m2_config, m2_state, m2_valid, provenance=None):
    """Export trusted existing upstream weights; no fitting or random replacement."""
    saved = {
        "format": FORMAT, "rbp_names": list(rbp_names), "cell_to_id": dict(cell_to_id),
        "m1_profiles": torch.as_tensor(profiles).detach().cpu().float().clone(),
        "m1_coverage": torch.as_tensor(coverage).detach().cpu().float().clone(),
        "m2_valid": torch.as_tensor(m2_valid).detach().cpu().float().clone(),
        "m2_config": dict(m2_config),
        "m2_state": {key: value.detach().cpu().clone() for key, value in m2_state.items()},
        "provenance": provenance or {},
    }
    validate_bundle(saved)
    Module2(**saved["m2_config"]).load_state_dict(saved["m2_state"], strict=True)
    torch.save(saved, path)


class RBPFeatures(nn.Module):
    def __init__(self, bundle: dict, stride=25):
        super().__init__()
        validate_bundle(bundle)
        self.rbp_names = list(bundle["rbp_names"])
        self.cell_to_id = dict(bundle["cell_to_id"])
        self.m2_config = dict(bundle["m2_config"])
        self.provenance = dict(bundle.get("provenance", {}))
        self.stride = int(stride)
        self.module1 = Module1(bundle["m1_profiles"], bundle["m1_coverage"])
        self.module2 = Module2(**bundle["m2_config"])
        self.module2.load_state_dict(bundle["m2_state"], strict=True)
        window_starts(150, self.module2.window_nt, self.stride)
        self.register_buffer("m2_valid", bundle["m2_valid"].float().clone())
        count = len(self.rbp_names)
        for name in ("m1", "m2"):
            self.register_buffer(name + "_mean", torch.zeros(count, 2))
            self.register_buffer(name + "_std", torch.ones(count, 2))
        self.register_buffer("normalization_fitted", torch.tensor(False))

    @classmethod
    def from_pretrained(cls, path, stride=25):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        return cls(saved, stride)

    def raw_features(self, sequences, cell):
        if cell not in self.cell_to_id:
            raise ValueError(f"Unknown cell {cell!r}; choose from {list(self.cell_to_id)}")
        device = self.module1.profile.device
        m1 = self.module1(kmer_ids(sequences, device))
        rows, owners = [], []
        width = self.module2.window_nt
        for owner, sequence in enumerate(sequences):
            for start in window_starts(len(sequence), width, self.stride):
                values = [BASES.get(base, 5) for base in sequence[start:start + width]]
                rows.append(values + [0] * (width - len(values)))
                owners.append(owner)
        windows = torch.tensor(rows, dtype=torch.long, device=device)
        owner_ids = torch.tensor(owners, dtype=torch.long, device=device)
        scores = self.module2(windows, self.cell_to_id[cell])
        m2 = torch.stack([torch.stack([scores[owner_ids == i].mean(0),
                                      scores[owner_ids == i].amax(0)], dim=1)
                          for i in range(len(sequences))])
        return m1, m2

    def forward(self, sequences, cell):
        m1, m2 = self.raw_features(sequences, cell)
        m1 = (m1 - self.m1_mean) / self.m1_std
        m2 = (m2 - self.m2_mean) / self.m2_std
        return (torch.cat([m1, self.module1.coverage[None, :, None].expand(len(m1), -1, -1)], 2),
                torch.cat([m2, self.m2_valid[None, :, None].expand(len(m2), -1, -1)], 2))

    @torch.no_grad()
    def fit_normalization(self, sequences, cell, batch_size=8):
        """Call ONLY on the current fit split, before downstream parameter updates."""
        if not sequences:
            raise ValueError("Empty normalization training split")
        was_training = self.training
        self.eval()
        sums, squares, count = [None, None], [None, None], 0
        try:
            for start in range(0, len(sequences), batch_size):
                selected = [clean(s) for s in sequences[start:start + batch_size]]
                features = self.raw_features(selected, cell)
                for i, values in enumerate(features):
                    values = values.double()
                    sums[i] = values.sum(0) if sums[i] is None else sums[i] + values.sum(0)
                    squares[i] = (values ** 2).sum(0) if squares[i] is None else squares[i] + (values ** 2).sum(0)
                count += len(selected)
            for i, name in enumerate(("m1", "m2")):
                mean = sums[i] / count
                std = (squares[i] / count - mean ** 2).clamp_min(0).sqrt().clamp_min(1e-4)
                getattr(self, name + "_mean").copy_(mean.float())
                getattr(self, name + "_std").copy_(std.float())
            self.normalization_fitted.fill_(True)
        finally:
            self.train(was_training)


class AttentionPool(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Parameter(torch.randn(width) * width ** -.5)
        self.norm = nn.LayerNorm(width)

    def forward(self, tokens, valid):
        if not valid.any(1).all():
            raise ValueError("Each M3 sample must contain at least one valid token")
        tokens = self.norm(tokens)
        scores = torch.einsum("bld,d->bl", tokens, self.query).masked_fill(~valid, -1e4)
        return torch.einsum("bl,bld->bd", scores.softmax(1), tokens)


class RBPFusion(nn.Module):
    """Plug in any differentiable M3 returning [B,L,H] tokens and [B,L] mask."""
    def __init__(self, module3, upstream=None, outputs=1, fusion_dim=128, heads=8):
        super().__init__()
        if fusion_dim % heads or outputs < 1:
            raise ValueError("Require fusion_dim divisible by heads and outputs>=1")
        self.module3, self.upstream = module3, upstream
        self.sequence_projection = nn.Sequential(nn.Linear(module3.hidden_size, fusion_dim),
                                                  nn.GELU(), nn.LayerNorm(fusion_dim))
        self.pool = AttentionPool(fusion_dim)
        if upstream is not None:
            self.rbp_identity = nn.Embedding(len(upstream.rbp_names), 16)
            self.m1_projection = nn.Sequential(nn.Linear(19, fusion_dim), nn.GELU(), nn.LayerNorm(fusion_dim))
            self.m2_projection = nn.Sequential(nn.Linear(19, fusion_dim), nn.GELU(), nn.LayerNorm(fusion_dim))
            self.m1_to_m2 = nn.MultiheadAttention(fusion_dim, heads, dropout=.1, batch_first=True)
            self.m2_to_m1 = nn.MultiheadAttention(fusion_dim, heads, dropout=.1, batch_first=True)
        width = fusion_dim if upstream is None else 5 * fusion_dim
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, fusion_dim),
                                  nn.GELU(), nn.Dropout(.15), nn.Linear(fusion_dim, outputs))

    @staticmethod
    def rbp_pool(values, mask):
        mean = values.masked_fill(~mask[:, :, None], 0).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        maximum = values.masked_fill(~mask[:, :, None], torch.finfo(values.dtype).min).amax(1)
        return torch.cat([mean, maximum], dim=1)

    def forward(self, sequences: list[str], cell: str):
        if not sequences:
            raise ValueError("Empty sequence batch")
        sequences = [clean(sequence) for sequence in sequences]
        tokens, mask = self.module3(sequences)
        if tokens.ndim != 3 or mask.shape != tokens.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("M3 must return tokens[B,L,H] and boolean mask[B,L]")
        sequence = self.pool(self.sequence_projection(tokens), mask)
        if self.upstream is not None:
            m1, m2 = self.upstream(sequences, cell)
            identity = self.rbp_identity.weight[None].expand(len(sequences), -1, -1)
            x1 = self.m1_projection(torch.cat([m1, identity], dim=2))
            x2 = self.m2_projection(torch.cat([m2, identity], dim=2))
            valid1, valid2 = m1[:, :, 2] > 0, m2[:, :, 2] > 0
            c1, _ = self.m1_to_m2(x1, x2, x2, key_padding_mask=~valid2, need_weights=False)
            c2, _ = self.m2_to_m1(x2, x1, x1, key_padding_mask=~valid1, need_weights=False)
            sequence = torch.cat([self.rbp_pool(c1, valid1), self.rbp_pool(c2, valid2), sequence], dim=1)
        output = self.head(sequence)
        return output.squeeze(1) if output.shape[1] == 1 else output

    def fit_normalization(self, sequences, cell, batch_size=8):
        if self.upstream is not None:
            self.upstream.fit_normalization(sequences, cell, batch_size)

    def parameter_groups(self, backbone_lr=1e-5, head_lr=3e-4,
                         m1_lr=1e-6, m2_final_lr=1e-5, m2_backbone_lr=1e-6):
        upstream_ids = set() if self.upstream is None else {id(p) for p in self.upstream.parameters()}
        backbone_ids = {id(p) for p in self.module3.parameters()}
        groups = [
            {"name": "module3", "params": [p for p in self.module3.parameters() if p.requires_grad], "lr": backbone_lr},
            {"name": "fusion_and_head", "params": [p for p in self.parameters()
             if p.requires_grad and id(p) not in upstream_ids | backbone_ids], "lr": head_lr},
        ]
        if self.upstream is not None:
            final, backbone = [], []
            for name, parameter in self.upstream.module2.named_parameters():
                if parameter.requires_grad:
                    (final if name.startswith(("rbp_attention.", "guided_norm.", "classifier.")) else backbone).append(parameter)
            groups += [
                {"name": "module1", "params": [p for p in self.upstream.module1.parameters() if p.requires_grad], "lr": m1_lr},
                {"name": "module2_final", "params": final, "lr": m2_final_lr},
                {"name": "module2_backbone", "params": backbone, "lr": m2_backbone_lr},
            ]
        return [group for group in groups if group["params"]]


class ChunkEncoder(nn.Module):
    """Adapters may expose base tokens or chunk tokens; this adapter uses chunks."""
    def __init__(self, hidden_size, chunk_nt=100, chunk_stride=100, chunk_batch=32):
        super().__init__()
        window_starts(100, chunk_nt, chunk_stride)
        self.hidden_size, self.chunk_nt = int(hidden_size), int(chunk_nt)
        self.chunk_stride, self.chunk_batch = int(chunk_stride), int(chunk_batch)
        if self.chunk_batch < 1:
            raise ValueError("chunk_batch must be positive")

    def forward(self, sequences):
        chunks, counts = [], []
        for sequence in sequences:
            selected = [sequence[i:i + self.chunk_nt] for i in
                        window_starts(len(sequence), self.chunk_nt, self.chunk_stride)]
            chunks.extend(selected)
            counts.append(len(selected))
        flat = torch.cat([self.encode_chunks(chunks[i:i + self.chunk_batch])
                          for i in range(0, len(chunks), self.chunk_batch)], dim=0)
        # pad_sequence preserves gradients from the task loss to every chunk.
        tokens = nn.utils.rnn.pad_sequence(flat.split(counts), batch_first=True)
        valid = torch.arange(tokens.shape[1], device=tokens.device)[None] < torch.tensor(counts, device=tokens.device)[:, None]
        return tokens, valid


class HuggingFaceEncoder(ChunkEncoder):
    """HF encoder with optional overlapping k-mer input (3UTRBERT: kmer=3)."""
    def __init__(self, checkpoint, kmer=1, chunk_nt=100, chunk_stride=100,
                 chunk_batch=32, trust_remote_code=False):
        from transformers import AutoModel, AutoTokenizer
        super().__init__(1, chunk_nt, chunk_stride, chunk_batch)
        self.encoder = AutoModel.from_pretrained(str(checkpoint), local_files_only=True,
                                                 trust_remote_code=trust_remote_code)
        self.tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True,
                                                       trust_remote_code=trust_remote_code)
        self.hidden_size = int(self.encoder.config.hidden_size)
        self.kmer = int(kmer)
        if self.kmer < 1:
            raise ValueError("kmer must be positive")

    def encode_chunks(self, chunks):
        if self.kmer > 1:
            chunks = [" ".join(s[i:i + self.kmer] for i in range(len(s) - self.kmer + 1)) for s in chunks]
        inputs = self.tokenizer(chunks, return_tensors="pt", padding=True, truncation=True,
                                max_length=self.chunk_nt + 2)
        device = next(self.encoder.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        hidden = self.encoder(**inputs, return_dict=True).last_hidden_state
        # Preserve the existing benchmark's attention-mask mean pooling.
        mask = inputs["attention_mask"].to(hidden.dtype)[:, :, None]
        return (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)


class UTRLMEncoder(ChunkEncoder):
    """Official six-layer 128-dimensional UTR-LM; needs its source checkout."""
    def __init__(self, checkpoint, repo, chunk_nt=100, chunk_stride=100, chunk_batch=32,
                 _restore_from_task=False):
        super().__init__(128, chunk_nt, chunk_stride, chunk_batch)
        scripts = Path(repo) / "Scripts"
        if not scripts.is_dir():
            raise FileNotFoundError(f"Official UTR-LM Scripts directory not found: {scripts}")
        sys.path.insert(0, str(scripts))
        from esm.data import Alphabet
        from esm.model.esm2_secondarystructure import ESM2
        self.alphabet = Alphabet(mask_prob=0.0, standard_toks="AGCT")
        self.encoder = ESM2(num_layers=6, embed_dim=128, attention_heads=16, alphabet=self.alphabet)
        if _restore_from_task:
            # The caller must strictly load the COMPLETE fitted task state
            # before any prediction. No external M3 weight file is needed.
            return
        if checkpoint is None or not Path(checkpoint).is_file():
            raise FileNotFoundError("UTR-LM training requires a local pretrained checkpoint")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = saved.get("model_state", saved.get("state_dict", saved))
        cleaned = {}
        for name, value in state.items():
            while name.startswith(("module.", "model.", "esm2.")):
                name = name.split(".", 1)[1]
            cleaned[name] = value
        self.encoder.load_state_dict(cleaned, strict=True)

    def encode_chunks(self, chunks):
        alphabet = self.alphabet
        device = next(self.encoder.parameters()).device
        tokens = torch.full((len(chunks), max(map(len, chunks)) + 1), alphabet.padding_idx,
                             dtype=torch.long, device=device)
        tokens[:, 0] = alphabet.cls_idx
        for i, sequence in enumerate(chunks):
            tokens[i, 1:len(sequence) + 1] = torch.tensor(alphabet.encode(sequence), device=device)
        result = self.encoder(tokens, repr_layers=[6], need_head_weights=False,
                               return_contacts=False, return_representation=True)
        hidden = result["representations"][6]
        mask = tokens.ne(alphabet.padding_idx)
        mask[:, 0] = False
        return (hidden * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


def load_custom_factory(spec, kwargs):
    """spec='package.module:create_encoder' or '/path/to/adapter.py:create_encoder'."""
    location, name = spec.rsplit(":", 1)
    if location.endswith(".py"):
        module_spec = importlib.util.spec_from_file_location("rbp_custom_encoder", location)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(location)
    encoder = getattr(module, name)(**kwargs)
    if not isinstance(encoder, nn.Module) or not hasattr(encoder, "hidden_size"):
        raise TypeError("Factory must return nn.Module with hidden_size and forward(strings)")
    return encoder


def make_encoder(args):
    common = dict(chunk_nt=args.chunk_nt, chunk_stride=args.chunk_stride, chunk_batch=args.chunk_batch)
    if args.backend == "hf":
        return HuggingFaceEncoder(args.checkpoint, kmer=args.kmer,
                                   trust_remote_code=args.trust_remote_code, **common)
    if args.backend == "utrlm":
        return UTRLMEncoder(args.checkpoint, args.repo, **common)
    if not args.factory:
        raise ValueError("custom backend requires --factory")
    return load_custom_factory(args.factory, json.loads(args.factory_kwargs))


def build_model(args, outputs):
    upstream = RBPFeatures.from_pretrained(args.rbp_weights, args.window_stride) if args.mode == "fused" else None
    return RBPFusion(make_encoder(args), upstream, outputs, args.fusion_dim, args.heads)


def read_table(path, sequence_column, target_columns=None):
    opener = gzip.open if str(path).endswith(".gz") else open
    plain = str(path).removesuffix(".gz")
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t" if plain.endswith(".tsv") else ",")
        sequences, targets = [], []
        for row in reader:
            sequences.append(clean(row[sequence_column]))
            if target_columns:
                values = [float(row[column]) for column in target_columns]
                if not all(math.isfinite(value) for value in values):
                    raise ValueError("Non-finite target encountered; curate labels before training")
                targets.append(values)
    if not sequences:
        raise ValueError("Empty input table")
    return sequences, targets


def metrics(actual, predicted):
    def ranks(values):
        order = sorted(range(len(values)), key=values.__getitem__)
        result, start = [0.0] * len(order), 0
        while start < len(order):
            end = start + 1
            while end < len(order) and values[order[end]] == values[order[start]]:
                end += 1
            for index in order[start:end]:
                result[index] = (start + end - 1) / 2
            start = end
        return torch.tensor(result, dtype=torch.float64)
    actual, predicted = actual.double().reshape(-1), predicted.double().reshape(-1)
    a, p = ranks(actual.tolist()), ranks(predicted.tolist())
    a, p = a - a.mean(), p - p.mean()
    denominator = a.norm() * p.norm()
    variance = ((actual - actual.mean()) ** 2).sum()
    return {"spearman": float((a * p).sum() / denominator) if denominator > 0 else None,
            "mae": float((actual - predicted).abs().mean()),
            "rmse": float(((actual - predicted) ** 2).mean().sqrt()),
            "r2": float(1 - ((actual - predicted) ** 2).sum() / variance) if variance > 0 else None}


def target_metrics(actual, predicted, columns):
    result = {name: metrics(actual[:, i], predicted[:, i]) for i, name in enumerate(columns)}
    result["consensus"] = metrics(actual.mean(1), predicted.mean(1))
    return result


@torch.no_grad()
def infer(model, sequences, cell, batch_size):
    model.eval()
    values = [model(sequences[i:i + batch_size], cell).detach().cpu()
              for i in range(0, len(sequences), batch_size)]
    result = torch.cat(values)
    return result[:, None] if result.ndim == 1 else result


def train(args):
    import numpy as np
    columns = [column.strip() for column in args.target_columns.split(",")]
    sequences, rows = read_table(args.data, args.sequence_column, columns)
    y = torch.tensor(rows, dtype=torch.float32)
    if args.folds < 2 or args.folds > len(sequences) or not 0 < args.validation_fraction < 1:
        raise ValueError("Require 2<=folds<=records and 0<validation_fraction<1")
    if args.log_target and (y <= 0).any():
        raise ValueError("--log-target requires strictly positive labels")
    target = y.log() if args.log_target else y
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "run_config.json").exists():
        raise FileExistsError("Output already contains a run; select a new --output")
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config["training_data_sha256"] = hashlib.sha256(Path(args.data).read_bytes()).hexdigest()
    for label, resource in (("initial_rbp_sha256", args.rbp_weights), ("initial_m3_sha256", args.checkpoint)):
        if resource is not None and Path(resource).is_file():
            config[label] = hashlib.sha256(Path(resource).read_bytes()).hexdigest()
    (args.output / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    device = torch.device(args.device)
    folds = np.array_split(np.random.default_rng(args.seed).permutation(len(y)), args.folds)
    oof = torch.full_like(y, float("nan"))
    fold_ids = torch.zeros(len(y), dtype=torch.int64)
    reports = []
    for fold, test in enumerate(folds, 1):
        remaining = np.setdiff1d(np.arange(len(y)), test)
        indices = np.random.default_rng(args.seed + fold).permutation(remaining)
        validation_size = max(1, round(len(indices) * args.validation_fraction))
        validation, fit = indices[:validation_size], indices[validation_size:]
        if len(fit) == 0:
            raise ValueError("Split has no fit records; use more data or less validation")
        torch.manual_seed(args.seed + fold)
        random.seed(args.seed + fold)
        model = build_model(args, len(columns)).to(device)
        model.fit_normalization([sequences[i] for i in fit], args.cell, args.batch_size)
        center, scale = target[fit].mean(0), target[fit].std(0, unbiased=False).clamp_min(1e-5)
        groups = model.parameter_groups()
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
        folder = args.output / f"fold_{fold}"
        folder.mkdir()
        path = folder / "best.pt"
        best, stale, history = float("inf"), 0, []
        for epoch in range(1, args.epochs + 1):
            model.train()
            permutation = np.random.default_rng(args.seed + fold * 1000 + epoch).permutation(fit)
            total_loss, count = 0.0, 0
            for start in range(0, len(permutation), args.batch_size):
                batch = permutation[start:start + args.batch_size]
                expected = ((target[batch] - center) / scale).to(device)
                optimizer.zero_grad(set_to_none=True)
                prediction = model([sequences[i] for i in batch], args.cell).reshape(-1, len(columns))
                loss = F.mse_loss(prediction, expected)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                loss.backward()
                limits = {"module3": .5, "fusion_and_head": 1., "module1": .1,
                          "module2_final": .25, "module2_backbone": .1}
                for group in groups:
                    nn.utils.clip_grad_norm_(group["params"], limits[group["name"]])
                optimizer.step()
                total_loss += float(loss.detach()) * len(batch)
                count += len(batch)
            val = center + scale * infer(model, [sequences[i] for i in validation], args.cell, args.batch_size)
            rmse = float(((target[validation] - val) ** 2).mean().sqrt())
            history.append({"epoch": epoch, "train_mse_scaled": total_loss / count, "validation_rmse": rmse})
            print(json.dumps({"fold": fold, **history[-1]}), flush=True)
            if rmse < best - 1e-4:
                best, stale = rmse, 0
                torch.save({"format": TASK_FORMAT, "config": config, "target_columns": columns,
                            "center": center, "scale": scale, "epoch": epoch,
                            "validation_rmse": rmse,
                            "fit_records": len(fit),
                            "upstream_spec": None if model.upstream is None else {
                                "rbp_names": model.upstream.rbp_names,
                                "cell_to_id": model.upstream.cell_to_id,
                                "m2_config": model.upstream.m2_config,
                                "provenance": model.upstream.provenance},
                            "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()}}, path)
            else:
                stale += 1
                if stale >= args.patience:
                    break
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model_state"], strict=True)
        prediction = center + scale * infer(model, [sequences[i] for i in test], args.cell, args.batch_size)
        if args.log_target:
            prediction = prediction.exp()
        oof[test], fold_ids[test] = prediction, fold
        report = {"fold": fold, "fit": len(fit), "validation": len(validation), "test": len(test),
                  "best_epoch": saved["epoch"], "metrics": target_metrics(y[test], prediction, columns), "history": history}
        reports.append(report)
        (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        del saved, model, optimizer, groups
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if not torch.isfinite(oof).all():
        raise RuntimeError("OOF predictions contain missing/non-finite values")
    torch.save({"actual": y, "prediction": oof, "fold": fold_ids}, args.output / "oof.pt")
    summary = {"architecture": "M1<->M2_bidirectional_then_concat_sequence" if args.mode == "fused" else "sequence_only",
               "records": len(y), "seed": args.seed, "folds": args.folds,
               "metrics": target_metrics(y, oof, columns), "fold_reports": reports}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["metrics"], indent=2), flush=True)


def load_fitted_task(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Fitted task checkpoint not found: {path}. pretrained_rbp.pt contains only M1/M2. "
            "Train on labeled UTR data first, or download a published fitted task model; "
            "metrics/OOF predictions cannot reconstruct its weights. No prediction was produced."
        )
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or saved.get("format") not in (TASK_FORMAT, INFERENCE_FORMAT):
        raise ValueError("A fitted task checkpoint is required; an M1/M2 upstream bundle is not a functional predictor")
    for field in ("config", "model_state", "target_columns", "center", "scale", "epoch"):
        if field not in saved:
            raise ValueError(f"Incomplete fitted checkpoint: missing {field}")
    if int(saved["epoch"]) < 1 or not saved["target_columns"]:
        raise ValueError("Checkpoint has no completed supervised training epoch or output targets")
    state = saved["model_state"]
    for prefix in ("module3.", "head.", "sequence_projection.", "pool."):
        if not any(key.startswith(prefix) for key in state):
            raise ValueError(f"Incomplete fitted model: missing {prefix} parameters")
    n = len(saved["target_columns"])
    if saved["center"].numel() != n or saved["scale"].numel() != n:
        raise ValueError("Target normalization and output dimension do not match")
    if not torch.isfinite(saved["center"]).all() or not torch.isfinite(saved["scale"]).all() or not (saved["scale"] > 0).all():
        raise ValueError("Invalid fitted target normalization")
    if saved["config"]["mode"] == "fused":
        fitted = state.get("upstream.normalization_fitted")
        if fitted is None or not bool(fitted):
            raise ValueError("Upstream feature normalization was not fitted on training data")
        for prefix in ("upstream.module1.", "upstream.module2.", "m1_to_m2.", "m2_to_m1."):
            if not any(key.startswith(prefix) for key in state):
                raise ValueError(f"Incomplete fusion checkpoint: missing {prefix}")
    return saved


def export_task(args):
    saved = load_fitted_task(args.task_checkpoint)
    if saved["config"]["backend"] != "utrlm":
        raise ValueError("This self-contained weight export supports the selected default UTR-LM backend")
    if saved["format"] == INFERENCE_FORMAT:
        raise ValueError("Already an exported inference checkpoint")
    spec = saved.get("upstream_spec")
    if saved["config"]["mode"] == "fused" and spec is None:
        resource = args.rbp_weights or saved["config"].get("rbp_weights")
        if resource is None or not Path(resource).is_file():
            raise ValueError("Legacy checkpoint needs --rbp-weights once to recover RBP/cell architecture metadata")
        upstream = torch.load(resource, map_location="cpu", weights_only=True)
        validate_bundle(upstream)
        spec = {key: upstream[key] for key in ("rbp_names", "cell_to_id", "m2_config", "provenance")}
    exported = dict(saved)
    exported.update(format=INFERENCE_FORMAT, upstream_spec=spec,
                    export_source_sha256=hashlib.sha256(Path(args.task_checkpoint).read_bytes()).hexdigest(),
                    export_notes="All fitted M1/M2/M3, fusion/head weights and normalization are embedded; UTR-LM source code remains a runtime dependency")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError("Select a new export path; existing task weights are not overwritten")
    torch.save(exported, args.output)
    load_fitted_task(args.output)
    print(json.dumps({"exported": str(args.output), "cell": saved["config"]["cell"],
                      "targets": saved["target_columns"], "complete_fitted_weights": True,
                      "needs_external_pretrained_rbp_pt": False,
                      "needs_external_m3_weight_file": False,
                      "needs_utrlm_source_code": True}, indent=2))


def restore_exported_task(saved, repo):
    config = argparse.Namespace(**saved["config"])
    if config.backend != "utrlm":
        raise ValueError("Unsupported exported backend")
    if repo is None:
        raise FileNotFoundError("Provide --repo pointing to official UTR-LM source (Scripts/esm). No separate M3 weight file is required")
    encoder = UTRLMEncoder(None, repo, config.chunk_nt, config.chunk_stride,
                           config.chunk_batch, _restore_from_task=True)
    upstream = None
    if config.mode == "fused":
        spec, state = saved["upstream_spec"], saved["model_state"]
        bundle = {"format": FORMAT, **spec,
                  "m1_profiles": state["upstream.module1.profile"],
                  "m1_coverage": state["upstream.module1.coverage"],
                  "m2_valid": state["upstream.m2_valid"],
                  "m2_state": {key.removeprefix("upstream.module2."): value
                               for key, value in state.items() if key.startswith("upstream.module2.")}}
        upstream = RBPFeatures(bundle, config.window_stride)
    model = RBPFusion(encoder, upstream, len(saved["target_columns"]), config.fusion_dim, config.heads)
    # Refuse partial/non-strict loading. Random constructor values must all be replaced.
    model.load_state_dict(saved["model_state"], strict=True)
    return model, config


def checkpoint_paths(paths):
    if len(paths) == 1 and Path(paths[0]).suffix == ".json":
        manifest = Path(paths[0])
        content = json.loads(manifest.read_text(encoding="utf-8"))
        if content.get("format") != ENSEMBLE_FORMAT or not content.get("members"):
            raise ValueError("Not a fitted task ensemble manifest")
        result = []
        for member in content["members"]:
            path = manifest.parent / member["file"]
            if not path.is_file():
                raise FileNotFoundError(f"Missing fitted ensemble member: {path}")
            if member.get("sha256"):
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest != member["sha256"]:
                    raise ValueError(f"Task checkpoint hash mismatch: {path}")
            result.append(path)
        return result
    return [Path(path) for path in paths]


def predict(args):
    sequences, _ = read_table(args.data, args.sequence_column)
    predictions, signature = [], None
    for path in checkpoint_paths(args.task_checkpoint):
        saved = load_fitted_task(path)
        current = (saved["config"]["cell"], tuple(saved["target_columns"]), bool(saved["config"]["log_target"]))
        if signature is not None and current != signature:
            raise ValueError("Cannot ensemble different cells, target definitions, or target transforms")
        signature = current
        if saved["format"] == INFERENCE_FORMAT:
            model, config = restore_exported_task(saved, args.repo)
        else:
            config = argparse.Namespace(**saved["config"])
            for name in ("checkpoint", "rbp_weights", "repo", "factory"):
                if getattr(args, name, None):
                    setattr(config, name, getattr(args, name))
            model = build_model(config, len(saved["target_columns"]))
            model.load_state_dict(saved["model_state"], strict=True)
        model.to(args.device)
        value = saved["center"] + saved["scale"] * infer(model, sequences, config.cell, args.batch_size)
        if config.log_target:
            value = value.exp()
        if not torch.isfinite(value).all():
            raise FloatingPointError("Non-finite predictions; no output file was written")
        predictions.append(value)
        del model
        if str(args.device).startswith("cuda"):
            torch.cuda.empty_cache()
    prediction = torch.stack(predictions).mean(0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sequence"] + ["predicted_" + column for column in saved["target_columns"]])
        writer.writerows([sequence, *values] for sequence, values in zip(sequences, prediction.tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="Inspect pretrained RBP metadata; no training")
    inspect.add_argument("--rbp-weights", type=Path, required=True)
    train_parser = sub.add_parser("train", help="Independent fold training on a curated CSV/TSV")
    train_parser.add_argument("--rbp-weights", type=Path)
    train_parser.add_argument("--backend", choices=("hf", "utrlm", "custom"), required=True)
    train_parser.add_argument("--checkpoint", type=Path)
    train_parser.add_argument("--repo", type=Path)
    train_parser.add_argument("--factory")
    train_parser.add_argument("--factory-kwargs", default="{}")
    train_parser.add_argument("--kmer", type=int, default=1)
    train_parser.add_argument("--trust-remote-code", action="store_true")
    train_parser.add_argument("--mode", choices=("baseline", "fused"), default="fused")
    train_parser.add_argument("--cell", required=True)
    train_parser.add_argument("--data", type=Path, required=True)
    train_parser.add_argument("--sequence-column", default="sequence")
    train_parser.add_argument("--target-columns", required=True, help="Comma-separated regression labels")
    train_parser.add_argument("--log-target", action="store_true", help="Use for positive half-life labels if desired")
    train_parser.add_argument("--seed", type=int, default=20261125)
    train_parser.add_argument("--folds", type=int, default=5)
    train_parser.add_argument("--validation-fraction", type=float, default=.1)
    train_parser.add_argument("--epochs", type=int, default=12)
    train_parser.add_argument("--patience", type=int, default=3)
    train_parser.add_argument("--batch-size", type=int, default=2)
    train_parser.add_argument("--fusion-dim", type=int, default=128)
    train_parser.add_argument("--heads", type=int, default=8)
    train_parser.add_argument("--window-stride", type=int, default=25)
    train_parser.add_argument("--chunk-nt", type=int, default=100)
    train_parser.add_argument("--chunk-stride", type=int, default=100)
    train_parser.add_argument("--chunk-batch", type=int, default=32)
    train_parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train_parser.add_argument("--output", type=Path, required=True)
    inference = sub.add_parser("predict", help="Predict from one fitted task/fold checkpoint")
    inference.add_argument("--task-checkpoint", type=Path, nargs="+", required=True,
                           help="One fitted checkpoint, several same-task fold checkpoints, or an ensemble JSON")
    inference.add_argument("--data", type=Path, required=True)
    inference.add_argument("--sequence-column", default="sequence")
    inference.add_argument("--output", type=Path, required=True)
    inference.add_argument("--batch-size", type=int, default=2)
    inference.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    for name in ("checkpoint", "rbp-weights", "repo", "factory"):
        inference.add_argument("--" + name)
    task_info = sub.add_parser("inspect-task", help="Validate a fitted downstream checkpoint; upstream weights are rejected")
    task_info.add_argument("--task-checkpoint", type=Path, required=True)
    export = sub.add_parser("export-task", help="Export fitted UTR-LM task weights without external M1/M2/M3 weight dependencies")
    export.add_argument("--task-checkpoint", type=Path, required=True)
    export.add_argument("--rbp-weights", type=Path)
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "inspect":
        saved = torch.load(args.rbp_weights, map_location="cpu", weights_only=True)
        validate_bundle(saved)
        print(json.dumps({"format": saved["format"], "rbps": len(saved["rbp_names"]),
                          "complete_functional_predictor": False,
                          "provides": ["pretrained_M1_profile", "pretrained_M2_binding_network"],
                          "required_for_function_prediction": "fitted task checkpoint including M3, fusion/head and normalization",
                          "profile_shape": list(saved["m1_profiles"].shape),
                          "m1_covered_rbps": int(saved["m1_coverage"].sum()),
                          "m2_active_rbps": int(saved["m2_valid"].sum()),
                          "cells": saved["cell_to_id"], "m2_config": saved["m2_config"],
                          "provenance": saved["provenance"]}, indent=2))
    elif args.command == "train":
        if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
            parser.error("epochs, patience and batch-size must be positive")
        if args.mode == "fused" and args.rbp_weights is None:
            parser.error("fused mode requires --rbp-weights")
        train(args)
    elif args.command == "inspect-task":
        saved = load_fitted_task(args.task_checkpoint)
        print(json.dumps({"format": saved["format"], "cell": saved["config"]["cell"],
                          "targets": saved["target_columns"], "best_epoch": saved["epoch"],
                          "fitted_task_weights_valid": True,
                          "self_contained_weights": saved["format"] == INFERENCE_FORMAT}, indent=2))
    elif args.command == "export-task":
        export_task(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
