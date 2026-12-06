"""Serve the local admin dashboard or run the collection and inference worker."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import time

from flask import Flask, Response, abort, jsonify, request, send_from_directory

from demo.crawl import checked_url, crawl
from demo.store import connect, initialize, worker_lock

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = json.loads((ROOT / "demo/sources.json").read_text())
DEFAULT_DB = ROOT / "data/local/clickbait-demo.sqlite3"
DEFAULT_MODELS = ROOT / "data/local/clickbait-demo-models/models.joblib"
DEFAULT_TYPE = ROOT / "results/type-v2-round4/selected-hard-ensemble/frozen.json"
TYPE_FIELDS = ("curiosity_gap", "exaggeration", "emotional_bait", "question_based", "misleading_presentation")
CONSISTENCY_FIELDS = ("consistency_tc", "consistency_ti", "consistency_ic")
CONSISTENCY_LABELS = ("Consistent", "Inconsistent", "Insufficient Evidence")


def object_payload():
    payload = request.get_json()
    if not isinstance(payload, dict):
        abort(400)
    return payload


def filters(values):
    clauses, args = [], []
    if not values.get("source"):
        clauses.append("source IN (SELECT domain FROM sources WHERE cohort != 'retired')")
    for key, field, operand in (
        ("source", "source", "="), ("status", "inference_status", "="),
        ("from", "published", ">="), ("to", "substr(published,1,10)", "<="),
    ):
        if values.get(key):
            clauses.append(f"{field} {operand} ?")
            args.append(values[key])
    if q := values.get("q", "").strip():
        clauses.append("instr(lower(title), lower(?)) > 0")
        args.append(q)
    if values.get("reviewed") in {"0", "1"}:
        clauses.append("reviewed = ?")
        args.append(int(values["reviewed"]))
    for task, path, value in (
        ("detection", "$.label", values["detection"] if values.get("detection") in {"0", "1"} else None),
        ("type", "$." + values.get("type", "") + ".label", 1 if values.get("type") in TYPE_FIELDS else None),
    ):
        if value is not None:
            clauses.append("""(SELECT json_extract(p.output,?) FROM predictions p
                WHERE p.article=articles.id AND p.task=? ORDER BY p.scored_at DESC,p.rowid DESC LIMIT 1)=?""")
            args.extend((path, task, value))
    return (" WHERE " + " AND ".join(clauses) if clauses else ""), args


def prediction_map(db, article):
    return {
        row["task"]: {"model": row["model"], "output": json.loads(row["output"])}
        for row in db.execute(
            """SELECT task, model, output FROM predictions WHERE article=?
               ORDER BY scored_at, rowid""", (article,)
        )
    }


def create_app(database):
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=32_768, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
    initialize(database, REGISTRY)

    @app.get("/")
    def home():
        return send_from_directory(ROOT / "demo", "dashboard.html")

    @app.get("/api/articles")
    def articles():
        where, params = filters(request.args)
        try:
            page = max(1, min(100000, int(request.args.get("page", 1))))
        except ValueError:
            abort(400)
        with connect(database) as db:
            total = db.execute(f"SELECT count(*) FROM articles{where}", params).fetchone()[0]
            rows = db.execute(
                f"""SELECT id,title,url,source,published,inference_status,reviewed
                    FROM articles{where} ORDER BY id DESC LIMIT 25 OFFSET ?""",
                (*params, (page - 1) * 25),
            )
            return jsonify(total=total, items=[dict(row) for row in rows])

    @app.get("/api/label-review")
    def label_review():
        field = request.args.get("field", "consistency_ti")
        if field in CONSISTENCY_FIELDS:
            task, label = "consistency", request.args.get("label", "Inconsistent")
            if label not in CONSISTENCY_LABELS:
                abort(400)
            path = f"$.{field}.label"
        elif field in TYPE_FIELDS:
            task, label, path = "type", 1, f"$.{field}.label"
        elif field == "detection":
            task, label, path = "detection", "1", "$.label"
        else:
            abort(400)
        try:
            page = max(1, min(100000, int(request.args.get("page", 1))))
        except ValueError:
            abort(400)
        where, params = filters(request.args)
        matching = f"""FROM (SELECT * FROM articles{where}) AS a
                     JOIN predictions p ON p.rowid=(
                         SELECT rowid FROM predictions
                         WHERE article=a.id AND task=?
                         ORDER BY scored_at DESC,rowid DESC LIMIT 1
                     )
                     WHERE json_extract(p.output,?)=?"""
        values = (*params, task, path, label)
        with connect(database) as db:
            total = db.execute(f"SELECT count(*) {matching}", values).fetchone()[0]
            rows = db.execute(
                f"""SELECT a.id,a.url,a.title,a.source,a.published,a.image_url,a.image_caption,
                           substr(a.body,1,480) AS excerpt,a.reviewed,p.model,p.scored_at,p.output
                    {matching} ORDER BY p.scored_at DESC,p.rowid DESC LIMIT 25 OFFSET ?""",
                (*values, (page - 1) * 25),
            )
            results = []
            for row in rows:
                item = dict(row)
                item["output"] = json.loads(item["output"])
                results.append(item)
        return jsonify(total=total, items=results)

    @app.get("/api/articles/<int:article>")
    def detail(article):
        with connect(database) as db:
            row = db.execute("SELECT * FROM articles WHERE id=?", (article,)).fetchone()
            if not row:
                abort(404)
            return jsonify({**dict(row), 'predictions': prediction_map(db, article)})

    @app.post("/api/articles/<int:article>/review")
    def review(article):
        payload = object_payload()
        if not isinstance(payload.get("reviewed"), bool) or not isinstance(payload.get("note"), str):
            abort(400)
        with connect(database) as db:
            cur = db.execute("UPDATE articles SET reviewed=?,review_note=? WHERE id=?",
                             (int(payload["reviewed"]), payload["note"][:2000], article))
            if not cur.rowcount:
                abort(404)
        return jsonify(ok=True)

    @app.post("/api/articles/<int:article>/retry")
    def retry(article):
        object_payload()
        with connect(database) as db:
            cur = db.execute(
                """UPDATE articles SET inference_status='pending',inference_error=NULL
                   WHERE id=? AND inference_status='failed'""", (article,))
        return jsonify(queued=bool(cur.rowcount))

    @app.get("/api/sources")
    def sources():
        with connect(database) as db:
            rows = db.execute("""SELECT s.*,count(a.id) AS articles FROM sources s
                               LEFT JOIN articles a ON a.source=s.domain
                               GROUP BY s.domain ORDER BY s.cohort,s.domain""")
            runs = db.execute("SELECT * FROM crawl_runs ORDER BY id DESC LIMIT 20")
            return jsonify(items=[dict(row) for row in rows], runs=[dict(row) for row in runs])

    @app.post("/api/sources/<domain>")
    def set_source(domain):
        value = object_payload().get("enabled")
        if not isinstance(value, bool):
            abort(400)
        with connect(database) as db:
            if not db.execute("UPDATE sources SET enabled=? WHERE domain=?", (int(value), domain)).rowcount:
                abort(404)
        return jsonify(ok=True)

    @app.post("/api/queue")
    def queue():
        payload = object_payload()
        if not isinstance(payload.get("url"), str):
            abort(400)
        with connect(database) as db:
            for row in db.execute("SELECT domain FROM sources WHERE enabled=1").fetchall():
                if url := checked_url(payload["url"].strip(), row["domain"]):
                    db.execute("""INSERT INTO frontier(source,url,kind) VALUES (?,?,'manual')
                                  ON CONFLICT(source,url) DO UPDATE SET kind='manual',status='pending',
                                  next_at=CURRENT_TIMESTAMP WHERE frontier.status IN ('pending','skipped')""",
                               (row["domain"], url))
                    return jsonify(ok=True)
        abort(400, "URL must belong to an enabled source")

    @app.get("/api/stats")
    def stats():
        where, params = filters(request.args)
        with connect(database) as db:
            db.execute("BEGIN")
            rows = db.execute(f"""SELECT a.id,a.source,s.cohort,a.published,
                       p.task,p.output FROM (SELECT * FROM articles{where}) a
                       JOIN sources s ON s.domain=a.source
                       JOIN predictions p ON p.article=a.id AND p.rowid=(
                           SELECT p2.rowid FROM predictions p2 WHERE p2.article=a.id AND p2.task=p.task
                           ORDER BY p2.scored_at DESC,p2.rowid DESC LIMIT 1)""", params).fetchall()
            counts = db.execute(
                f"SELECT inference_status,count(*) AS n,sum(reviewed) AS reviewed FROM articles{where} GROUP BY 1",
                params,
            ).fetchall()
        detection, by_source, by_month = Counter(), defaultdict(Counter), defaultdict(Counter)
        types, relations, unavailable, cross = Counter(), defaultdict(Counter), Counter(), Counter()
        detection_for_article, type_for_article = {}, {}
        cohorts = defaultdict(Counter)
        for row in rows:
            if not row["task"]:
                continue
            output = json.loads(row["output"])
            if row["task"] == "detection":
                label = output["label"]
                detection[label] += 1
                detection_for_article[row["id"]] = label == "1"
                by_source[row["source"]][label] += 1
                cohorts[row["cohort"]][label] += 1
                month = (row["published"] or "Không rõ")[:7]
                by_month[month][label] += 1
            elif row["task"] == "type":
                active = sorted(label for label, item in output.items() if item["label"])
                types.update(active)
                type_for_article[row["id"]] = bool(active)
                types["__scored"] += 1
                cross.update(f"{a}|{b}" for i, a in enumerate(active) for b in active[i + 1:])
            elif row["task"] == "consistency":
                for relation, item in output.items():
                    relations[relation][item["label"]] += 1
                    if item.get("reason") == "image_unavailable":
                        unavailable[relation] += 1
        return jsonify(
            total=sum(row["n"] for row in counts), reviewed=sum(row["reviewed"] or 0 for row in counts),
            states={row["inference_status"]: row["n"] for row in counts},
            detection=detection, types=types, sources=by_source, months=by_month, cohorts=cohorts,
            consistency=relations, missing_images=unavailable, cooccurrence=cross,
            detection_type=dict(
                paired=len(detection_for_article.keys() & type_for_article.keys()),
                discordant=sum(detection_for_article[aid] != type_for_article[aid]
                               for aid in detection_for_article.keys() & type_for_article.keys()),
            ),
        )

    @app.get("/api/export")
    def export():
        where, params = filters(request.args)
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["id", "source", "url", "published", "title", "body", "image_url",
                         "image_caption", "reviewed", "review_note", "predictions"])
        with connect(database) as db:
            for row in db.execute(f"""SELECT id,source,url,published,title,body,image_url,image_caption,reviewed,review_note
                                      FROM articles{where} ORDER BY id""", params):
                safe = ["'" + value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@"))
                        else value for value in row]
                writer.writerow([*safe, json.dumps(prediction_map(db, row["id"]), ensure_ascii=False)])
        return Response("\ufeff" + buffer.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=clickbait-export.csv"})

    return app


def score_pending(database, predictor, limit):
    with connect(database) as db:
        pending = db.execute("""SELECT * FROM articles WHERE inference_status='pending'
                                ORDER BY id LIMIT ?""", (limit,)).fetchall()
    for row in pending:
        try:
            predictions = predictor.predict(row)
            with connect(database) as db:
                db.executemany("""INSERT INTO predictions(article,task,model,output) VALUES (?,?,?,?)
                                  ON CONFLICT(article,task,model) DO UPDATE SET output=excluded.output,
                                  scored_at=CURRENT_TIMESTAMP""",
                               [(row["id"], task, model, json.dumps(output, ensure_ascii=False))
                                for task, (model, output) in predictions.items()])
                db.execute("UPDATE articles SET inference_status='done',inference_error=NULL WHERE id=?",
                           (row["id"],))
        except Exception as exc:
            with connect(database) as db:
                db.execute("UPDATE articles SET inference_status='failed',inference_error=? WHERE id=?",
                           (str(exc)[:500], row["id"]))
            print(f"Article {row['id']}: {exc}", flush=True)


def work(args):
    from demo.inference import Predictor

    modes = ("live", "backfill") if args.mode == "both" else (args.mode,)
    with worker_lock(args.db), ThreadPoolExecutor(max_workers=args.parallel_sources) as pool:
        with connect(args.db) as db:
            db.execute("""UPDATE crawl_runs SET finished_at=CURRENT_TIMESTAMP,
                          error='Worker interrupted before completing this run'
                          WHERE finished_at IS NULL""")
        predictor = Predictor(args.models.resolve(), args.type_receipt.resolve(), args.device)
        full_due = 0
        while True:
            started = time.monotonic()
            if not args.score_only:
                with connect(args.db) as db:
                    if started >= full_due:
                        domains = [row[0] for row in db.execute(
                            "SELECT domain FROM sources WHERE enabled=1"
                        )]
                        current_modes = modes
                        full_due = started + args.interval
                    else:
                        domains = [row[0] for row in db.execute(
                            """SELECT DISTINCT f.source FROM frontier f JOIN sources s ON s.domain=f.source
                               WHERE s.enabled=1 AND f.kind='manual' AND f.status='pending'
                               AND f.next_at<=CURRENT_TIMESTAMP"""
                        )]
                        current_modes = ("manual",)
                if args.source:
                    domains = [domain for domain in domains if domain in args.source]
                for mode in current_modes:
                    limit = (args.history_limit or args.limit) if mode == "backfill" else args.limit
                    jobs = {pool.submit(crawl, args.db, domain, REGISTRY["feeds"].get(domain, []),
                                        mode, limit): domain for domain in domains}
                    for job, domain in jobs.items():
                        try:
                            print(domain, mode, job.result(), flush=True)
                        except Exception as exc:
                            print(domain, mode, str(exc), flush=True)
            score_pending(args.db, predictor, args.inference_limit)
            if args.once:
                break
            time.sleep(5)


def seed_history(database, snapshot, per_month):
    csv.field_size_limit(10_000_000)
    candidates = defaultdict(list)
    with snapshot.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            source = row["source"]
            date = row["published_time"]
            if source in REGISTRY["dataset"] and date.startswith("2026-"):
                if url := checked_url(row["url"], source):
                    candidates[(source, date[:7])].append((date, url))
    records = [
        (source, url)
        for (source, month), values in sorted(candidates.items())
        for _, url in sorted(set(values))[:per_month]
    ]
    with connect(database) as db:
        before = db.total_changes
        db.executemany(
            """INSERT INTO frontier(source,url,kind) VALUES (?,?,'history_seed')
               ON CONFLICT(source,url) DO UPDATE SET kind='history_seed'
               WHERE frontier.status='pending' AND frontier.kind IN ('history','article')""",
            records,
        )
        print(f"Historical article URLs added or prioritized: {db.total_changes - before}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve")
    serve.add_argument("--port", type=int, default=8765)
    historical = commands.add_parser("seed-history")
    historical.add_argument("--snapshot", type=Path, required=True)
    historical.add_argument("--per-source-month", type=int, default=2)
    worker = commands.add_parser("work")
    worker.add_argument("--mode", choices=("live","backfill","both"), default="live")
    worker.add_argument("--source", action="append", choices=REGISTRY["dataset"] + REGISTRY["exploration"])
    worker.add_argument("--limit", type=int, default=4)
    worker.add_argument("--history-limit", type=int)
    worker.add_argument("--parallel-sources", type=int, default=5, choices=range(1, 17))
    worker.add_argument("--inference-limit", type=int, default=150)
    worker.add_argument("--interval", type=int, default=1800)
    worker.add_argument("--once", action="store_true")
    worker.add_argument("--score-only", action="store_true")
    worker.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    worker.add_argument("--type-receipt", type=Path, default=DEFAULT_TYPE)
    worker.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.db = args.db.resolve()
    initialize(args.db, REGISTRY)
    if args.command == "serve":
        create_app(args.db).run(host="127.0.0.1", port=args.port)
    elif args.command == "seed-history":
        if args.per_source_month < 1:
            parser.error("The per-source-month count must be positive")
        seed_history(args.db, args.snapshot, args.per_source_month)
    else:
        if min(args.limit, args.inference_limit, args.interval) < 1:
            parser.error("Worker limits and interval must be positive")
        if args.history_limit is not None and args.history_limit < 1:
            parser.error("Historical crawl limit must be positive")
        work(args)


if __name__ == "__main__":
    main()
