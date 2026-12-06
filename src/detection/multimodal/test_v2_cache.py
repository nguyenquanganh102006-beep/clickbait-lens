"""Offline test of the v2 cache assembly (embedding is faked; no GPU or models)."""

import csv
import json

import numpy as np

from src.detection.multimodal import v2_cache

FEATS = ("img_vit", "title_xlmr", "content_xlmr")


def _write(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def test_reuses_unchanged_and_embeds_new_or_changed(tmp_path, monkeypatch):
    # v1: two articles per split, embedding value = 1..6
    v1 = {"train": ["a1", "a2"], "validation": ["a3", "a4"], "test": ["a5", "a6"]}
    k = 0
    for s, ids in v1.items():
        d = tmp_path / "v1" / s
        d.mkdir(parents=True)
        for n in FEATS:
            np.save(d / f"{n}.npy", np.array([[k + 1] * 4, [k + 2] * 4], "float16"))
        (d / "meta.json").write_text(json.dumps({"article_ids": ids}))
        k += 2
    head = [
        "article_id",
        "title",
        "content",
        "image_sha256",
        "image_path",
        "clickbait_label",
        "source",
    ]
    mk = lambda a, c="c": [a, f"t{a}", c, f"h{a}", f"images/{a}.jpg", "1", "src.vn"]
    _write(tmp_path / "v1.csv", head, [mk(a) for ids in v1.values() for a in ids])
    # v2: a2 changed, a4 and a6 dropped, b1..b3 are new
    _write(
        tmp_path / "v2.csv",
        head,
        [mk("a1"), mk("a2", "CHANGED"), mk("a3"), mk("a5"), mk("b1"), mk("b2"), mk("b3")],
    )
    v2 = {"train": ["a1", "a2", "b1"], "validation": ["a3", "b2"], "test": ["a5", "b3"]}
    (tmp_path / "splits").mkdir()
    for s, ids in v2.items():
        _write(
            tmp_path / "splits" / f"{s}.csv",
            ["article_id", "leakage_group_id", "split"],
            [[a, f"g_{a}", s] for a in ids],
        )

    seen = {}

    def fake_embed(datasets, **kw):
        seen.update({s: [r["article_id"] for r in d.rows] for s, d in datasets.items()})
        return {
            s: {n: np.full((len(d), 4), 100, "float16") for n in FEATS} for s, d in datasets.items()
        }

    monkeypatch.setattr(v2_cache, "embed_rows", fake_embed)
    v2_cache.build_v2_cache(
        tmp_path / "v1",
        tmp_path / "v1.csv",
        tmp_path / "v2.csv",
        tmp_path / "splits",
        tmp_path,
        tmp_path / "out",
        device="cpu",
    )

    assert seen == {"train": ["a2", "b1"], "validation": ["b2"], "test": ["b3"]}
    tr = np.load(tmp_path / "out" / "train" / "img_vit.npy")
    assert tr[0, 0] == 1 and tr[1, 0] == 100 and tr[2, 0] == 100  # a1 reused, a2 and b1 fresh
    meta = json.loads((tmp_path / "out" / "train" / "meta.json").read_text())
    assert meta["article_ids"] == ["a1", "a2", "b1"]
    assert meta["v1_split"] == ["train", "train", None]  # a2 is still a v1 member
    assert meta["groups"] == ["g_a1", "g_a2", "g_b1"]
    te = np.load(tmp_path / "out" / "test" / "title_xlmr.npy")
    assert te[0, 0] == 5 and te[1, 0] == 100  # a5 reused (v1 value 5)


def test_image_file_names(tmp_path):
    rows = [{"image_path": "images/duan_2401_1.jpg"}, {"image_path": "images/nam_ab12_1.jpg"}]
    assert v2_cache._Rows(rows, tmp_path).file_for(0) == tmp_path / "duan_2401_1.jpg"
    strip = v2_cache._Rows(rows, tmp_path, "strip-prefix")
    assert strip.file_for(0) == tmp_path / "2401_1.jpg"
    assert strip.file_for(1) == tmp_path / "ab12_1.jpg"
    for bad in ("/abs/x.jpg", "images/../x.jpg", "other/x.jpg"):
        try:
            v2_cache._Rows([{"image_path": bad}], tmp_path).file_for(0)
        except ValueError:
            continue
        raise AssertionError(f"accepted unsafe path {bad}")


def test_smoke_mode_writes_nothing(tmp_path, monkeypatch):
    head = [
        "article_id",
        "title",
        "content",
        "image_sha256",
        "image_path",
        "clickbait_label",
        "source",
    ]
    rows = [[f"n{i}", "t", "c", "h", f"images/n{i}.jpg", "0", "s"] for i in range(6)]
    _write(tmp_path / "v1.csv", head, [])
    _write(tmp_path / "v2.csv", head, rows)
    (tmp_path / "splits").mkdir()
    for s, ids in {"train": ["n0", "n1", "n2"], "validation": ["n3", "n4"], "test": ["n5"]}.items():
        _write(
            tmp_path / "splits" / f"{s}.csv",
            ["article_id", "leakage_group_id", "split"],
            [[a, "g", s] for a in ids],
        )
    for s in ("train", "validation", "test"):  # empty v1 cache
        d = tmp_path / "v1" / s
        d.mkdir(parents=True)
        for n in FEATS:
            np.save(d / f"{n}.npy", np.zeros((0, 4), "float16"))
        (d / "meta.json").write_text(json.dumps({"article_ids": []}))
    got = {}

    def fake_embed(datasets, **kw):
        got.update({s: len(d) for s, d in datasets.items()})
        got["ckpt"] = kw["ckpt_dir"]
        return {
            s: {n: np.zeros((len(d), 4), "float16") for n in FEATS} for s, d in datasets.items()
        }

    monkeypatch.setattr(v2_cache, "embed_rows", fake_embed)
    v2_cache.build_v2_cache(
        tmp_path / "v1",
        tmp_path / "v1.csv",
        tmp_path / "v2.csv",
        tmp_path / "splits",
        tmp_path,
        tmp_path / "out",
        device="cpu",
        smoke=2,
    )
    assert got == {"train": 2, "validation": 2, "test": 1, "ckpt": None}
    assert not (tmp_path / "out").exists()


def test_smoke_compares_with_v1_cache(tmp_path, monkeypatch, capsys):
    head = [
        "article_id",
        "title",
        "content",
        "image_sha256",
        "image_path",
        "clickbait_label",
        "source",
    ]
    _write(tmp_path / "v1.csv", head, [["a1", "t", "c", "h", "images/a1.jpg", "0", "s"]])
    _write(
        tmp_path / "v2.csv",
        head,
        [
            ["a1", "t", "c", "h", "images/a1.jpg", "0", "s"],
            ["n1", "t", "c", "h", "images/n1.jpg", "0", "s"],
        ],
    )
    (tmp_path / "a1.jpg").write_bytes(b"x")  # image exists -> usable for the check
    (tmp_path / "splits").mkdir()
    for s, ids in {"train": ["a1", "n1"], "validation": [], "test": []}.items():
        _write(
            tmp_path / "splits" / f"{s}.csv",
            ["article_id", "leakage_group_id", "split"],
            [[a, "g", s] for a in ids],
        )
    for s in ("train", "validation", "test"):
        d = tmp_path / "v1" / s
        d.mkdir(parents=True)
        for n in FEATS:
            np.save(d / f"{n}.npy", np.ones((1 if s == "train" else 0, 4), "float16"))
        (d / "meta.json").write_text(json.dumps({"article_ids": ["a1"] if s == "train" else []}))

    def fake_embed(datasets, **kw):
        return {s: {n: np.ones((len(d), 4), "float16") for n in FEATS} for s, d in datasets.items()}

    monkeypatch.setattr(v2_cache, "embed_rows", fake_embed)
    v2_cache.build_v2_cache(
        tmp_path / "v1",
        tmp_path / "v1.csv",
        tmp_path / "v2.csv",
        tmp_path / "splits",
        tmp_path,
        tmp_path / "out",
        device="cpu",
        smoke=1,
    )
    out = capsys.readouterr().out
    assert "cosine with the v1 cache, mean 1.0000" in out and "-> OK" in out
