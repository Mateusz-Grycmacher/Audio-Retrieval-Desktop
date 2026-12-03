"""S2: sqlite-vec in the uv-managed Python: loading, vec0 with a metadata column, filtered KNN.

Synthetic data only: random unit vectors, invented session ids.
"""

from __future__ import annotations

import sqlite3
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import sqlite_vec
from _common import save

DIM = 1024
N = 50_000
SESSIONS = 40
K = 50
RUNS = 20


def timed(conn: sqlite3.Connection, sql: str, params: tuple) -> tuple[float, list]:
    t = time.perf_counter()
    rows = conn.execute(sql, params).fetchall()
    return (time.perf_counter() - t) * 1000, rows


def main() -> None:
    report: dict = {"sqlite": sqlite3.sqlite_version, "sqlite_vec": sqlite_vec.__version__}
    rng = np.random.default_rng(0)

    with tempfile.TemporaryDirectory() as tmp:
        conn = sqlite3.connect(Path(tmp) / "spike.db", isolation_level=None)
        report["enable_load_extension"] = hasattr(conn, "enable_load_extension")
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        report["vec_version"] = conn.execute("select vec_version()").fetchone()[0]
        conn.execute("PRAGMA journal_mode=WAL")

        conn.execute(
            f"""CREATE VIRTUAL TABLE chunks_vec USING vec0(
                  chunk_id INTEGER PRIMARY KEY,
                  session_id INTEGER,
                  embedding float[{DIM}] distance_metric=cosine)"""
        )
        vecs = rng.standard_normal((N, DIM), dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        t = time.perf_counter()
        conn.execute("BEGIN")
        conn.executemany(
            "INSERT INTO chunks_vec(chunk_id, session_id, embedding) VALUES (?, ?, ?)",
            ((i + 1, i % SESSIONS, vecs[i].tobytes()) for i in range(N)),
        )
        conn.execute("COMMIT")
        report["insert_50k_s"] = round(time.perf_counter() - t, 2)
        report["db_size_mb"] = round((Path(tmp) / "spike.db").stat().st_size / 2**20, 1)

        q = vecs[123] + 0.05 * rng.standard_normal(DIM, dtype=np.float32)
        q = (q / np.linalg.norm(q)).astype(np.float32).tobytes()
        base = "SELECT chunk_id, distance FROM chunks_vec WHERE embedding MATCH ? AND k = ?"

        def bench(sql: str, params: tuple) -> dict:
            times, rows = [], []
            for _ in range(RUNS):
                ms, rows = timed(conn, sql, params)
                times.append(ms)
            return {
                "median_ms": round(statistics.median(times), 1),
                "rows": len(rows),
                "top1": rows[0][0] if rows else None,
            }

        report["knn_all"] = bench(base, (q, K))

        # Session filter with IN (LLD §4.3 open question); 123 % 40 == 3.
        sel = (3, 7, 11)
        marks = ",".join("?" * len(sel))  # placeholders only; every value is bound
        try:
            r = bench(base + f" AND session_id IN ({marks})", (q, K, *sel))
            sql = (
                "SELECT session_id FROM chunks_vec WHERE embedding MATCH ? AND k = ? "  # noqa: S608 (placeholders only)
                f"AND session_id IN ({marks})"
            )
            sessions = {row[0] for row in conn.execute(sql, (q, K, *sel))}
            r["sessions_ok"] = sessions <= set(sel)
            report["knn_in_filter"] = r
        except sqlite3.Error as exc:
            report["knn_in_filter"] = {"error": repr(exc)}

        report["knn_eq_filter"] = bench(base + " AND session_id = ?", (q, K, 3))

        # Exact brute force in numpy as a correctness reference for the unfiltered top-1.
        sims = vecs @ np.frombuffer(q, dtype=np.float32)
        report["numpy_top1"] = int(np.argmax(sims)) + 1
        conn.close()

    save("sqlite_vec", report)


if __name__ == "__main__":
    main()
