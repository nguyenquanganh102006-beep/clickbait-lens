"""Fine-tune a pretrained text encoder for all five Type labels."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv, verify_release
from src.type_classification.features import TEXT_MODEL, TEXT_REVISION, dataset_rows, load_features
from scripts.optimize_type_macro import calibrate, f1_columns


BAMIBERT_MODEL = "Qualcomm-AI-Research/BamiBERT"
BAMIBERT_REVISION = "57bc1340debbe4e348ec549047a763caebe4a977"
BAMIBERT_PATH = ROOT / "data/local" / f"bamibert-{BAMIBERT_REVISION[:7]}"
NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
NLI_REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
NLI_PATH = ROOT / "data/local" / f"mdeberta-nli-{NLI_REVISION[:7]}"


class TypeEncoder(nn.Module):
    def __init__(self, backbone, revision, thaw, auxiliary=False, image_dim=0, subtype=False):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone, revision=revision, local_files_only=True)
        self.encoder.requires_grad_(False)
        for layer in self.encoder.encoder.layer[-thaw:]:
            layer.requires_grad_(True)
        text_dim = self.encoder.config.hidden_size
        self.vision = (
            nn.Sequential(nn.LayerNorm(image_dim), nn.Linear(image_dim, 128), nn.GELU())
            if image_dim
            else None
        )
        head_dim = text_dim + (128 if image_dim else 0)
        self.head = nn.Sequential(
            nn.LayerNorm(head_dim),
            nn.Dropout(0.15),
            nn.Linear(head_dim, len(TYPES) + 3 * (int(auxiliary) + int(subtype))),
        )

    def forward(self, ids, mask, images=None):
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        if self.vision is not None:
            visual = self.vision(images.float())
            if self.training:
                visual = visual * (torch.rand(len(visual), 1, device=visual.device) >= 0.15)
            pooled = torch.cat([pooled, visual], dim=1)
        return self.head(pooled)


def score_passages(model, ids, mask):
    valid = mask.any(dim=-1)
    counts = valid.sum(dim=1, keepdim=True)
    scores = model(ids[valid], mask[valid]).float()
    slots = scores.new_full((*valid.shape, scores.shape[-1]), -1e4)
    slots[valid] = scores
    return torch.logsumexp(slots, dim=1) - counts.float().log(), slots


def body_text(row, focus):
    words = row["content"].split()
    if not focus or len(words) <= 140:
        return " ".join(words[:300])
    title_terms = set(re.findall(r"\w{3,}", row["title"].casefold()))
    chunks = [words[start : start + 90] for start in range(40, min(len(words), 2400), 75)]
    best = max(
        chunks,
        key=lambda chunk: len(
            title_terms.intersection(re.findall(r"\w{3,}", " ".join(chunk).casefold()))
        ),
    )
    return " ".join(words[:40] + best)


def subtype_targets(root, source, train):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if file_sha256(source) != manifest["source_sha256"]:
        raise ValueError("Auxiliary labels must come from the original source snapshot")
    train_ids = {r["article_id"] for r in train}
    annotations = {r["article_id"]: r for r in read_csv(source) if r["article_id"] in train_ids}
    names = ("framing", "image_text_mismatch", "context_manipulation")
    targets, masks = [], []
    for row in train:
        original = annotations[row["article_id"]]
        label = int(row["type_misleading_presentation"])
        if label != int(original["type_misleading_presentation"]):
            raise ValueError("Auxiliary label does not match dataset snapshot")
        values = json.loads(original["misleading_subtype"] or "null") if label else []
        known = not label or (
            isinstance(values, list) and bool(values) and set(values).issubset(names)
        )
        targets.append([int(known and name in values) for name in names])
        masks.append(known)
    return torch.tensor(targets, dtype=torch.float32), torch.tensor(masks, dtype=torch.bool)


def vote_targets(root, source, train, canonical, weight):
    source_hash = file_sha256(source)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if source_hash != manifest["source_sha256"]:
        raise ValueError("Votes must come from the original source snapshot")
    positions = {row["article_id"]: i for i, row in enumerate(train)}
    soft = canonical.clone()
    paired_rows = 0
    for row in read_csv(source):
        index = positions.get(row["article_id"])
        if index is None:
            continue
        ballots = {}
        for entry in json.loads(row["annotation_passes_json"] or "[]") or []:
            phase = entry.get("phase")
            if phase not in {"primary", "blind_review"}:
                continue
            types = (entry.get("output") or {}).get("types", {})
            values = [types.get(label, {}).get("label") for label in TYPES]
            if all(value in (0, 1) for value in values):
                if phase in ballots:
                    raise ValueError("Duplicate vote phase for training article")
                ballots[phase] = values
        if len(ballots) == 2:
            votes = torch.tensor(list(ballots.values()), dtype=canonical.dtype)
            disputed = votes[0] != votes[1]
            soft[index, disputed] = (1 - weight) * canonical[index, disputed] + weight * 0.5
            paired_rows += 1
    changed = (soft != canonical).sum(0).tolist()
    if not any(changed):
        raise ValueError("No disagreements between paired training votes")
    return soft, {
        "vote_source_sha256": source_hash,
        "paired_vote_rows": paired_rows,
        "softened_targets": dict(zip(TYPES, changed)),
    }


def evidence_views(root, source, train, focus):
    source_hash = file_sha256(source)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if source_hash != manifest["source_sha256"]:
        raise ValueError("Evidence must come from the original source snapshot")
    positions = {row["article_id"]: i for i, row in enumerate(train)}
    indexes, views = [], []
    for source_row in read_csv(source):
        index = positions.get(source_row["article_id"])
        if index is None:
            continue
        row = train[index]
        positive = [label for label in reversed(TYPES) if row[f"type_{label}"] == "1"]
        if not positive:
            continue
        evidence = json.loads(source_row["type_evidence"] or "{}") or {}
        content = " ".join(row["content"].split())
        original = body_text(row, focus).casefold()
        for label in positive:
            entry = evidence.get(label, {}) or {}
            span = " ".join((entry.get("content_span") or "").split())
            if len(span.split()) < 4 or span.casefold() in original:
                continue
            pattern = r"(?<!\S)" + re.escape(span) + r"(?!\S)"
            match = re.search(pattern, content, flags=re.IGNORECASE)
            if match is None:
                continue
            left = content[: match.start()].split()
            right = content[match.end() :].split()
            if len(left) < 40:
                continue
            matched_words = match.group().split()
            context = " ".join((left[-15:] + matched_words + right[:35])[:120])
            indexes.append(index)
            views.append({**row, "content": context})
            break
    if not views:
        raise ValueError("No grounded evidence outside the original training views")
    return indexes, views, source_hash


def encode(rows, tokenizer, length, segment=None, focus=False, query_prefix=True, title_only=False):
    titles = [r["title"] for r in rows]
    bodies = [] if title_only else [body_text(r, focus) for r in rows]
    if segment is not None:
        titles = [" ".join(segment(text)) for text in titles]
        bodies = [" ".join(segment(text)) for text in bodies]
    elif query_prefix:
        titles = ["query: " + title for title in titles]
    title_tokens = tokenizer(
        titles,
        add_special_tokens=False,
        truncation=True,
        max_length=(
            length - tokenizer.num_special_tokens_to_add(pair=False)
            if title_only
            else min(64, length // 2)
        ),
    )["input_ids"]
    content_tokens = [None] * len(rows)
    if not title_only:
        content_tokens = tokenizer(
            bodies,
            add_special_tokens=False,
            truncation=True,
            max_length=length,
        )["input_ids"]
    ids = np.full((len(rows), length), tokenizer.pad_token_id, dtype=np.int32)
    mask = np.zeros_like(ids, dtype=bool)
    for i, (title, content) in enumerate(zip(title_tokens, content_tokens)):
        if content is not None:
            available = length - tokenizer.num_special_tokens_to_add(pair=True) - len(title)
            content = content[:available]
        tokens = tokenizer.build_inputs_with_special_tokens(title, content)
        ids[i, : len(tokens)] = tokens
        mask[i, : len(tokens)] = True
    return torch.from_numpy(ids), torch.from_numpy(mask)


def encode_passages(rows, tokenizer, length, segment):
    from scripts.prepare_type_evidence_pilot import windows

    views, indexes = [], []
    for index, row in enumerate(rows):
        chosen = windows(row["title"], row["content"])["lead_plus_two"]
        for slot, passage in enumerate(dict.fromkeys(chosen)):
            views.append({"title": row["title"], "content": passage})
            indexes.append((index, slot))
    values, mask = encode(views, tokenizer, length, segment)
    ids = torch.full((len(rows), 3, length), tokenizer.pad_token_id, dtype=values.dtype)
    keep = torch.zeros(ids.shape, dtype=torch.bool)
    row_index, slot_index = zip(*indexes)
    ids[row_index, slot_index] = values
    keep[row_index, slot_index] = mask
    return ids, keep


def passage_targets(root, source, train, ids, tokenizer, segment):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    source_sha = file_sha256(source)
    if source_sha != manifest["source_sha256"]:
        raise ValueError("Passage evidence must come from the released annotation snapshot")
    positions = {r["article_id"]: i for i, r in enumerate(train)}
    targets = torch.zeros((*ids.shape[:2], len(TYPES)), dtype=torch.bool)
    for r in read_csv(source):
        idx = positions.get(r["article_id"])
        if idx is None:
            continue
        evidence = json.loads(r["type_evidence"] or "{}") or {}
        slots = []
        for sequence in ids[idx].tolist():
            # PhoBERT pair format has the first EOS immediately after the title.
            slots.append(
                sequence[sequence.index(tokenizer.eos_token_id) + 1 :]
                if tokenizer.eos_token_id in sequence
                else []
            )
        for j, name in enumerate(TYPES):
            if train[idx][f"type_{name}"] != "1":
                continue
            span = (evidence.get(name) or {}).get("content_span") or ""
            if len(span.split()) < 4:
                continue
            needle = tokenizer(" ".join(segment(span)), add_special_tokens=False)["input_ids"]
            if needle:
                targets[idx, :, j] = torch.tensor(
                    [
                        any(
                            hay[i : i + len(needle)] == needle
                            for i in range(len(hay) - len(needle) + 1)
                        )
                        for hay in slots
                    ]
                )
    if not targets.any():
        raise ValueError("No evidence spans match the encoded passages")
    return targets, {
        "passage_source_sha256": source_sha,
        "tokenized_evidence_counts": dict(zip(TYPES, targets.any(dim=1).sum(dim=0).tolist())),
    }


def run(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    verify_release(args.dataset_root)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    train = dataset_rows(args.dataset_root, "train")
    overlay_report = {}
    if args.train_overlay:
        overlay = json.loads(args.train_overlay.read_text(encoding="utf-8"))
        if (
            overlay.get("ready") is not True
            or overlay["split_sha256"] != file_sha256(args.dataset_root / "split_assignments.csv")
            or overlay["data_sha256"] != file_sha256(args.dataset_root / "data.csv")
        ):
            raise ValueError("Train overlay does not match the released dataset")
        positions = {r["article_id"]: r for r in train}
        seen = set()
        for change in overlay["changes"]:
            aid = change["article_id"]
            row = positions.get(aid)
            types = change["types"]
            if (
                row is None
                or aid in seen
                or change["old_types"] != {t: int(row[f"type_{t}"]) for t in TYPES}
                or set(types) != set(TYPES)
                or any(type(value) is not int or value not in (0, 1) for value in types.values())
            ):
                raise ValueError(f"Invalid train overlay row: {aid}")
            row.update({f"type_{t}": str(types[t]) for t in TYPES})
            seen.add(aid)
        overlay_report = {
            "train_overlay_sha256": file_sha256(args.train_overlay),
            "changed_train_articles": len(seen),
        }
    valid = dataset_rows(args.dataset_root, "validation")
    partition = read_csv(args.partition)
    if [r["article_id"] for r in partition] != [r["article_id"] for r in valid]:
        raise ValueError("Validation partition does not match dataset")
    cal = np.array([r["partition"] == "calibration" for r in partition])
    y_train = torch.tensor(
        [[int(r[f"type_{t}"]) for t in TYPES] for r in train], dtype=torch.float32
    )
    soft_targets, vote_report = y_train, {}
    if args.vote_source:
        soft_targets, vote_report = vote_targets(
            args.dataset_root, args.vote_source, train, y_train, args.vote_weight
        )
    y_valid = np.array([[int(r[f"type_{t}"]) for t in TYPES] for r in valid], dtype=bool)
    model_id = TEXT_MODEL
    backbone, revision = TEXT_MODEL, TEXT_REVISION
    if args.phobert:
        backbone, revision = str(args.phobert.resolve()), None
    elif args.bamibert:
        model_id = BAMIBERT_MODEL
        backbone, revision = str(BAMIBERT_PATH), BAMIBERT_REVISION
    elif args.nli_encoder:
        model_id = NLI_MODEL
        backbone, revision = str(NLI_PATH), NLI_REVISION
    tokenizer = AutoTokenizer.from_pretrained(
        backbone, revision=revision, local_files_only=True, use_fast=not args.phobert
    )
    segment = None
    if args.phobert:
        import py_vncorenlp

        start_dir = Path.cwd()
        try:
            pipeline = py_vncorenlp.VnCoreNLP(
                annotators=["wseg"],
                save_dir=str(args.word_segmenter.resolve()),
                max_heap_size="-Xmx1g",
            )
        finally:
            os.chdir(start_dir)
        segment = pipeline.word_segment
    preprocessing = {
        "version": 1,
        **({"title_only": True} if args.title_only else {}),
        **({"passages": "lead_plus_two_v1"} if args.passage_source else {}),
        "length": args.length,
        "focus_body": args.focus_body,
        "backbone": revision or args.phobert_revision,
        "data_sha256": file_sha256(args.dataset_root / "data.csv"),
        "segmenter": (
            (args.word_segmenter / "revision.txt").read_text().strip() if args.phobert else None
        ),
    }
    key = hashlib.sha256(json.dumps(preprocessing, sort_keys=True).encode()).hexdigest()[:16]
    cache = ROOT / "data/local/type-tokens" / f"{key}.npz"
    if cache.is_file():
        print(f"Reusing tokens: {cache.name}", flush=True)
        with np.load(cache) as saved:
            tx, tm, vx, vm = (torch.from_numpy(saved[k]) for k in ("tx", "tm", "vx", "vm"))
    else:
        print("Tokenizing train/validation", flush=True)
        encoding = dict(
            segment=segment,
            focus=args.focus_body,
            query_prefix=model_id == TEXT_MODEL,
            title_only=args.title_only,
        )
        if args.passage_source:
            tx, tm = encode_passages(train, tokenizer, args.length, segment)
            vx, vm = encode_passages(valid, tokenizer, args.length, segment)
        else:
            tx, tm = encode(train, tokenizer, args.length, **encoding)
            vx, vm = encode(valid, tokenizer, args.length, **encoding)
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_name(f"{cache.stem}-{os.getpid()}.tmp.npz")
        np.savez(temporary, tx=tx.numpy(), tm=tm.numpy(), vx=vx.numpy(), vm=vm.numpy())
        temporary.replace(cache)
    if args.prepare_tokens_only:
        prepared = {
            "cache": str(cache),
            "train_shape": list(tx.shape),
            "validation_shape": list(vx.shape),
        }
        (out / "prepared.json").write_text(json.dumps(prepared, indent=2), encoding="utf-8")
        print(json.dumps(prepared), flush=True)
        return
    device = torch.device(args.device)
    passage_report = {}
    if args.passage_source:
        targets, passage_report = passage_targets(
            args.dataset_root, args.passage_source, train, tx, tokenizer, segment
        )
        targets = targets.to(device)
    tx, tm, y_train = tx.to(device), tm.to(device), y_train.to(device)
    soft_targets = soft_targets.to(device) if args.vote_source else y_train
    vx, vm = vx.to(device), vm.to(device)
    evidence_report = {}
    if args.evidence_source:
        evidence_indexes, views, source_hash = evidence_views(
            args.dataset_root, args.evidence_source, train, args.focus_body
        )
        ex, em = encode(views, tokenizer, args.length, segment, query_prefix=model_id == TEXT_MODEL)
        ex, em = ex.to(device), em.to(device)
        view_index = torch.full((len(train),), -1, dtype=torch.long, device=device)
        view_index[evidence_indexes] = torch.arange(len(views), device=device)
        evidence_generator = torch.Generator(device=device).manual_seed(args.seed + 1)
        evidence_report = {"evidence_source_sha256": source_hash, "evidence_views": len(views)}
    ti, vi, image_dim = None, None, 0
    if args.image_cache:
        vectors = []
        for split, rows in (("train", train), ("validation", valid)):
            ids, data = load_features(args.dataset_root, split, args.text_cache, args.image_cache)
            if ids != [r["article_id"] for r in rows]:
                raise ValueError("Vision cache does not match the text rows")
            vectors.append((data["image"] * data["image_mask"][:, None]).to(device))
        ti, vi = vectors
        image_dim = ti.shape[-1]
    model = TypeEncoder(
        backbone,
        revision,
        args.layers,
        auxiliary=bool(args.aux_tc),
        image_dim=image_dim,
        subtype=bool(args.aux_subtype),
    ).to(device)
    split_hash = file_sha256(args.dataset_root / "split_assignments.csv")
    partition_hash = file_sha256(args.partition)
    inherited = set()
    if args.initialize_from:
        previous = json.loads(
            args.initialize_from.with_name("config.json").read_text(encoding="utf-8")
        )
        expected = {
            "split_sha256": split_hash,
            "partition_sha256": partition_hash,
            "revision": revision or args.phobert_revision,
            "length": args.length,
            "focus_body": args.focus_body,
            "aux_tc": args.aux_tc,
        }
        if (
            args.image_cache
            or args.title_only
            or previous.get("title_only")
            or previous.get("image_cache")
            or args.aux_subtype
            or previous.get("aux_subtype")
            or any(previous.get(k) != v for k, v in expected.items())
        ):
            raise ValueError("Warm start requires matching text architecture and preprocessing")
        weights = torch.load(args.initialize_from, weights_only=True, map_location="cpu")
        updated = {key for key, parameter in model.named_parameters() if parameter.requires_grad}
        if not updated <= weights.keys():
            raise ValueError("Warm-start checkpoint is missing parameters to be fine-tuned")
        incompatibility = model.load_state_dict(weights, strict=False)
        if incompatibility.unexpected_keys:
            raise ValueError(f"Unexpected warm-start parameters: {incompatibility.unexpected_keys}")
        inherited = set(weights)
        del weights
    if args.aux_tc:
        tc_classes = {"Consistent": 0, "Inconsistent": 1, "Insufficient Evidence": 2}
        tc_target = torch.tensor([tc_classes[r["consistency_tc"]] for r in train], device=device)
        tc_weights = (len(train) / tc_target.bincount(minlength=3).clamp_min(1)).sqrt()
    if args.aux_subtype:
        subtype_y, subtype_mask = subtype_targets(args.dataset_root, args.subtype_csv, train)
        subtype_y, subtype_mask = subtype_y.to(device), subtype_mask.to(device)
        pos_subtype = subtype_y.sum(0)
        subtype_weights = (
            ((subtype_mask.sum() - pos_subtype) / pos_subtype.clamp_min(1)).sqrt().clamp(max=20)
        )
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    checkpoint_parameters = {
        k: p for k, p in model.named_parameters() if k in trainable or k in inherited
    }
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for k, p in trainable.items() if k.startswith("encoder.")],
                "lr": args.lr,
            },
            {
                "params": [p for k, p in trainable.items() if not k.startswith("encoder.")],
                "lr": args.lr * 5,
            },
        ],
        weight_decay=0.01,
    )
    updates = (len(train) + args.batch_size - 1) // args.batch_size
    schedule = get_cosine_schedule_with_warmup(opt, updates // 10, updates * args.epochs)
    pos = y_train.sum(0)
    weight = ((len(train) - pos) / pos.clamp_min(1)).pow(args.weight_power).clamp(max=20)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight, reduction="none")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if args.nli_encoder else torch.float16
    if use_amp and args.nli_encoder and not torch.cuda.is_bf16_supported():
        raise ValueError("The NLI encoder requires BF16-capable CUDA or CPU")
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp and amp_dtype == torch.float16)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(
        {
            "model": "vinai/phobert-base-v2" if args.phobert else model_id,
            "revision": revision or args.phobert_revision,
            **(
                {
                    "backbone_weights_sha256": file_sha256(args.phobert / "pytorch_model.bin"),
                    "word_segmenter_revision": (args.word_segmenter / "revision.txt")
                    .read_text()
                    .strip(),
                }
                if args.phobert
                else {}
            ),
            **(
                {"backbone_weights_sha256": file_sha256(Path(backbone) / "model.safetensors")}
                if args.bamibert or args.nli_encoder
                else {}
            ),
            "label_origin": "pseudo",
            "amp_dtype": str(amp_dtype) if use_amp else None,
            "split_sha256": split_hash,
            "partition_sha256": partition_hash,
            **vote_report,
            **evidence_report,
            **passage_report,
            **overlay_report,
            **(
                {
                    "subtype_source_sha256": file_sha256(args.subtype_csv),
                    "known_subtype_positives": int(
                        (
                            subtype_mask & (y_train[:, TYPES.index("misleading_presentation")] == 1)
                        ).sum()
                    ),
                }
                if args.aux_subtype
                else {}
            ),
            **(
                {"initialize_sha256": file_sha256(args.initialize_from)}
                if args.initialize_from
                else {}
            ),
        }
    )
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    history, best_score = [], -1
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for step, idx in enumerate(
            torch.randperm(len(train), device=device).split(args.batch_size), 1
        ):
            opt.zero_grad(set_to_none=True)
            x, mask = tx[idx], tm[idx]
            if args.evidence_source:
                view = view_index[idx]
                replace = (view >= 0) & (
                    torch.rand(len(idx), device=device, generator=evidence_generator) < 0.35
                )
                x[replace] = ex[view[replace]]
                mask[replace] = em[view[replace]]
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                if args.passage_source:
                    prediction, passage_logits = score_passages(model, x, mask)
                else:
                    prediction = model(x, mask, ti[idx] if ti is not None else None)
                logits = prediction[:, : len(TYPES)]
                loss = loss_fn(logits, soft_targets[idx])
                if args.negative_gamma:
                    focus = torch.where(
                        y_train[idx].bool(),
                        1.0,
                        logits.detach().float().sigmoid().pow(args.negative_gamma),
                    )
                    loss = loss * focus
                if args.misleading_hard_negative != 1:
                    j = TYPES.index("misleading_presentation")
                    target = y_train[idx]
                    hard = (target[:, j] == 0) & target.bool().any(dim=1)
                    weighted = loss[:, j] * torch.where(hard, args.misleading_hard_negative, 1.0)
                    loss = torch.cat([loss[:, :j], weighted[:, None], loss[:, j + 1 :]], dim=1)
                loss = loss.mean()
                if args.passage_source:
                    target = targets[idx]
                    known = target.any(dim=1)
                    log_total = torch.logsumexp(passage_logits, dim=1)
                    log_hits = torch.logsumexp(passage_logits.masked_fill(~target, -1e4), dim=1)
                    loss = loss + args.passage_loss * (
                        (log_total - log_hits) * known
                    ).sum() / known.sum().clamp_min(1)
                if args.aux_tc:
                    loss = loss + args.aux_tc * nn.functional.cross_entropy(
                        prediction[:, len(TYPES) : len(TYPES) + 3],
                        tc_target[idx],
                        weight=tc_weights,
                    )
                if args.aux_subtype:
                    batch_subtype_mask = subtype_mask[idx]
                    per_label = nn.functional.binary_cross_entropy_with_logits(
                        prediction[:, -3:],
                        subtype_y[idx],
                        pos_weight=subtype_weights,
                        reduction="none",
                    )
                    loss = loss + args.aux_subtype * (
                        per_label.mean(1) * batch_subtype_mask
                    ).sum() / batch_subtype_mask.sum().clamp_min(1)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(trainable.values(), 1.0)
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= before:
                schedule.step()
            if step % 128 == 0:
                print(
                    f"Epoch {epoch}, {step}/{updates} batches, loss={loss.item():.4f}", flush=True
                )
        model.eval()
        probabilities = []
        with (
            torch.inference_mode(),
            torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp),
        ):
            for index in range(0, len(vx), args.batch_size * 2):
                section = slice(index, index + args.batch_size * 2)
                if args.passage_source:
                    scores, _ = score_passages(model, vx[section], vm[section])
                else:
                    scores = model(
                        vx[section], vm[section], vi[section] if vi is not None else None
                    )
                probabilities.append(scores[:, : len(TYPES)].float().sigmoid().cpu().numpy())
        prob = np.concatenate(probabilities).astype(np.float64)
        cuts = calibrate(y_valid[cal], prob[cal])
        calibration_score = float(f1_columns(y_valid[cal], prob[cal] >= cuts).mean())
        history.append({"epoch": epoch, "calibration_macro_f1": calibration_score})
        print(json.dumps(history[-1]), flush=True)
        if calibration_score > best_score:
            best_score = calibration_score
            best = {"epoch": epoch, "thresholds": cuts.tolist(), "calibration_macro_f1": best_score}
            torch.save(
                {k: p.detach().cpu() for k, p in checkpoint_parameters.items()},
                out / "trainable.pt",
            )
            np.savez(
                out / "validation.npz", ids=[r["article_id"] for r in valid], probabilities=prob
            )
    with np.load(out / "validation.npz") as archive:
        prob = archive["probabilities"]
    per_label = f1_columns(y_valid[~cal], prob[~cal] >= np.asarray(best["thresholds"]))
    result = {
        **best,
        "history": history,
        "seconds": time.perf_counter() - start,
        "selection_macro_f1": float(per_label.mean()),
        "selection_per_label": dict(zip(TYPES, per_label.tolist())),
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", required=True, type=Path)
    p.add_argument("--train-overlay", type=Path)
    p.add_argument("--prepare-tokens-only", action="store_true")
    p.add_argument(
        "--partition",
        default=ROOT / "results/type-macro-f1-opt-v1/validation_partition.csv",
        type=Path,
    )
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--length", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-power", type=float, default=0.5)
    p.add_argument("--negative-gamma", type=float, default=0.0)
    p.add_argument("--misleading-hard-negative", type=float, default=1.0)
    p.add_argument("--initialize-from", type=Path)
    p.add_argument("--focus-body", action="store_true")
    p.add_argument("--title-only", action="store_true")
    p.add_argument("--aux-tc", type=float, default=0.0)
    p.add_argument("--aux-subtype", type=float, default=0.0)
    p.add_argument("--subtype-csv", type=Path)
    p.add_argument("--vote-source", type=Path)
    p.add_argument("--vote-weight", type=float, default=0.35)
    p.add_argument("--evidence-source", type=Path)
    p.add_argument("--passage-source", type=Path)
    p.add_argument("--passage-loss", type=float, default=0.3)
    p.add_argument("--text-cache", type=Path)
    p.add_argument("--image-cache", type=Path)
    encoder = p.add_mutually_exclusive_group()
    encoder.add_argument("--phobert", type=Path)
    encoder.add_argument("--bamibert", action="store_true")
    encoder.add_argument("--nli-encoder", action="store_true")
    p.add_argument("--phobert-revision")
    p.add_argument("--word-segmenter", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.phobert and (not args.phobert_revision or not args.word_segmenter):
        p.error("PhoBERT requires a model revision and a Vietnamese word segmenter")
    if args.aux_subtype and not args.subtype_csv:
        p.error("Subtype supervision requires --subtype-csv")
    if args.train_overlay and (args.vote_source or args.aux_subtype):
        p.error("The label correction control must compare the reviewed labels directly")
    if args.image_cache and not args.text_cache:
        p.error("Image fusion requires --text-cache and --image-cache")
    if args.title_only and (args.focus_body or args.evidence_source or args.image_cache):
        p.error("Title-only mode cannot use body windows or images")
    if args.passage_source and (
        not args.phobert
        or args.title_only
        or args.image_cache
        or args.evidence_source
        or args.initialize_from
        or args.aux_tc
        or args.aux_subtype
    ):
        p.error("The evidence passage pilot requires a standalone text PhoBERT run")
    if not (
        1 <= args.layers <= 12
        and 32 <= args.length <= (512 if args.bamibert else 256)
        and args.epochs >= 1
        and args.batch_size >= 1
        and args.lr > 0
        and args.negative_gamma >= 0
        and args.misleading_hard_negative >= 1
        and args.aux_tc >= 0
        and args.aux_subtype >= 0
        and 0 < args.vote_weight <= 1
        and 0 <= args.passage_loss <= 1
    ):
        p.error("Invalid training arguments")
    run(args)
