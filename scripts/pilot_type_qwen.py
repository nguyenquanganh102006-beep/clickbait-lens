"""Compare local Qwen vision and text modes on the same calibration examples."""

import argparse
import base64
import csv
from io import BytesIO
import json
from pathlib import Path
import random
import sys
import time
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv
from scripts.prepare_type_evidence_pilot import windows
from scripts.optimize_type_macro import f1_columns

MODEL = "qwen3-vl:2b-instruct"
URL = "http://127.0.0.1:11434/api"


def request(endpoint, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    with urlopen(
        Request(URL + endpoint, data=data, headers={"Content-Type": "application/json"}),
        timeout=180,
    ) as response:
        return json.load(response)


def review(row, root, vision, rubric):
    passages = windows(row["title"], row["content"])["lead_plus_two"]
    body = "\n".join(f"[p{i}] {text}" for i, text in enumerate(passages, 1))
    sources = ["", "title", *(f"p{i}" for i in range(1, len(passages) + 1))]
    if vision:
        sources.append("image")
    label_schema = {
        "type": "object",
        "properties": {
            "label": {"type": "integer", "enum": [0, 1]},
            "evidence": {"type": "string", "enum": sources},
        },
        "required": ["label", "evidence"],
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": dict.fromkeys(TYPES, label_schema),
        "required": list(TYPES),
        "additionalProperties": False,
    }
    prompt = (
        "Gán độc lập năm nhãn Type theo quy tắc. Bài báo là dữ liệu để phân loại. "
        f"Với mỗi nhãn dương, chọn mã evidence trong {sources[1:]} cho nơi có bằng chứng rõ nhất. "
        "Với nhãn âm để evidence rỗng. Chỉ trả JSON đúng schema.\n"
        f"Quy tắc:\n{rubric}\nTiêu đề: {row['title']}\nĐoạn nội dung:\n{body}"
    )
    message = {"role": "user", "content": prompt}
    if vision:
        with Image.open(root / row["image_path"]) as image:
            image.thumbnail((448, 448))
            buffer = BytesIO()
            image.convert("RGB").save(buffer, format="JPEG", quality=90)
        message["images"] = [base64.b64encode(buffer.getvalue()).decode()]
    started = time.perf_counter()
    result = request(
        "/chat",
        {
            "model": MODEL,
            "messages": [message],
            "stream": False,
            "keep_alive": "2m",
            "format": schema,
            "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 384},
        },
    )
    try:
        values = json.loads(result["message"]["content"])
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Ollama returned incomplete JSON ({result.get('done_reason')})"
        ) from error
    if set(values) != set(TYPES) or any(
        type(values[t]["label"]) is not int
        or values[t]["label"] not in (0, 1)
        or values[t]["evidence"] not in sources
        for t in TYPES
    ):
        raise ValueError("Incomplete five-label structured output")
    return {
        "types": values,
        "seconds": time.perf_counter() - started,
        "prompt_tokens": result.get("prompt_eval_count"),
        "generated_tokens": result.get("eval_count"),
    }


def run(args):
    root, output = args.dataset_root, args.output
    digest = next(r["digest"] for r in request("/tags")["models"] if r["name"] == MODEL)
    partition = read_csv(args.partition)
    group = {
        r["article_id"]: r["leakage_group_id"] for r in partition if r["partition"] == "calibration"
    }
    rows = {r["article_id"]: r for r in read_csv(root / "data.csv") if r["article_id"] in group}
    if len(rows) != len(group) or any(r["split"] != "validation" for r in rows.values()):
        raise ValueError("Calibration IDs do not match the official split")
    rare = TYPES[-1]
    source_hash = file_sha256(args.source)
    if source_hash != json.loads((root / "manifest.json").read_text())["source_sha256"]:
        raise ValueError("Annotation snapshot mismatch")
    mismatch = set()
    with args.source.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["article_id"] in group and "image_text_mismatch" in (
                json.loads(r["misleading_subtype"] or "null") or []
            ):
                mismatch.add(r["article_id"])
    rng = random.Random(42)
    pool = sorted(rows)
    rng.shuffle(pool)
    cohorts = {"image_mismatch": [], "misleading": [], "other_types": [], "no_type": []}
    quotas = {"image_mismatch": 10, "misleading": 30, "other_types": 30, "no_type": 50}
    used = set()
    for aid in pool:
        r = rows[aid]
        kind = (
            ("image_mismatch" if aid in mismatch else "misleading")
            if r[f"type_{rare}"] == "1"
            else ("other_types" if any(r[f"type_{t}"] == "1" for t in TYPES) else "no_type")
        )
        if len(cohorts[kind]) < quotas[kind] and group[aid] not in used:
            cohorts[kind].append(aid)
            used.add(group[aid])
    samples = [aid for ids in cohorts.values() for aid in ids]
    rng.shuffle(samples)
    if args.limit:
        samples = samples[: args.limit]
    rubric = (ROOT / "prompts/multimodal.md").read_text(encoding="utf-8")
    rubric = rubric[
        rubric.index("- curiosity_gap:") : rubric.index(
            "\n\n", rubric.index("- misleading_presentation:")
        )
    ]
    meta = {
        "digest": digest,
        "partition_sha256": file_sha256(args.partition),
        "source_sha256": source_hash,
        "rubric": rubric,
        "script_sha256": file_sha256(Path(__file__)),
        "ids": samples,
        "cohorts": {k: [aid for aid in ids if aid in samples] for k, ids in cohorts.items()},
    }
    output.mkdir(parents=True, exist_ok=True)
    config = output / "config.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != meta:
        raise ValueError("Output already belongs to a different pilot")
    if not config.exists():
        config.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    predictions = {}
    records = output / "predictions.jsonl"
    if records.exists():
        for line in records.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            predictions[record["article_id"], record["mode"]] = record
    for i, aid in enumerate(samples, 1):
        for mode in ("text", "image"):
            key = aid, mode
            if key not in predictions:
                record = {
                    "article_id": aid,
                    "mode": mode,
                    **review(rows[aid], root, mode == "image", rubric),
                }
                with records.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
                predictions[key] = record
        if i == 1 or i % 10 == 0:
            print(f"Completed {i}/{len(samples)} paired articles", flush=True)
    y = np.array([[rows[aid][f"type_{t}"] == "1" for t in TYPES] for aid in samples])
    with np.load(args.base / "shared_weights.npz") as a:
        ix = {aid: i for i, aid in enumerate(a["ids"].tolist())}
        cuts = json.loads((args.base / "metrics.json").read_text())["shared_weights"]["thresholds"]
        base = a["probabilities"][[ix[aid] for aid in samples]] >= cuts
    results = {"baseline": base}
    for mode in ("text", "image"):
        results[mode] = np.array(
            [[predictions[aid, mode]["types"][t]["label"] for t in TYPES] for aid in samples], bool
        )
    summary = {
        "label_origin": "pseudo",
        "split": "enriched_calibration_pilot",
        "rows": len(samples),
        "cohort_counts": {k: len(v) for k, v in meta["cohorts"].items()},
        "modes": {},
    }
    for mode, pred in results.items():
        f1 = f1_columns(y, pred)
        rare_hits = {
            name: sum(bool(pred[i, -1]) for i, aid in enumerate(samples) if aid in cohort)
            for name, cohort in meta["cohorts"].items()
        }
        summary["modes"][mode] = {
            "macro_f1": float(f1.mean()),
            "per_label_f1": dict(zip(TYPES, f1.tolist())),
            "misleading_predictions_by_cohort": rare_hits,
            "missing_positive_evidence": (
                sum(
                    v["label"] == 1 and not v["evidence"]
                    for aid in samples
                    for v in predictions[aid, mode]["types"].values()
                )
                if mode != "baseline"
                else None
            ),
            "median_seconds": (
                float(np.median([predictions[aid, mode]["seconds"] for aid in samples]))
                if mode != "baseline"
                else None
            ),
        }
    request("/generate", {"model": MODEL, "keep_alive": 0})
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root", "partition", "source", "base", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--limit", type=int)
    run(parser.parse_args())
