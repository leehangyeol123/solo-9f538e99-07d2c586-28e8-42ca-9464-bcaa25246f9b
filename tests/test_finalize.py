"""Job finalization: exact shard-list admission, conflict rules (409),
external-sort NDJSON product, shuffle recycling, failure rollback and
restart persistence.
"""
from __future__ import annotations

import json
import os
import threading

import pytest
from fastapi.testclient import TestClient

import app.store as store_mod
from app.main import create_app
from app.store import Store
from tests.conftest import set_delays


def _submit(client, job, executor, text, shard_id=None):
    body = {"job_id": job, "executor_id": executor, "text": text}
    if shard_id is not None:
        body["shard_id"] = shard_id
    return client.post("/jobs/shards", json=body)


def _finalize(client, job, expected):
    return client.post(
        "/jobs/finalize", json={"job_id": job, "expected_shard_ids": expected}
    )


def _wc_files(env, executor):
    out = []
    for root, _, files in os.walk(env["dirs"][executor]):
        out.extend(os.path.join(root, f) for f in files)
    return sorted(out)


def _download(client, job):
    r = client.get(f"/jobs/{job}/result")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("application/x-ndjson")
    lines = [json.loads(ln) for ln in r.text.splitlines() if ln.strip()]
    return lines


class _FinalizeThread(threading.Thread):
    def __init__(self, client, job_id, expected):
        super().__init__(daemon=True)
        self.client, self.job_id, self.expected = client, job_id, expected
        self.response = None
        self.exc = None

    def run(self):
        try:
            self.response = _finalize(self.client, self.job_id, self.expected)
        except Exception as exc:  # pragma: no cover - surfaced in assertions
            self.exc = exc


class _DecommissionThread(threading.Thread):
    def __init__(self, client, executor_id, budget):
        super().__init__(daemon=True)
        self.client, self.executor_id, self.budget = client, executor_id, budget
        self.response = None
        self.exc = None

    def run(self):
        try:
            self.response = self.client.post(
                "/executors/decommission",
                json={"executor_id": self.executor_id,
                      "copy_byte_budget": self.budget},
            )
        except Exception as exc:  # pragma: no cover - surfaced in assertions
            self.exc = exc


# ------------------------------------------------------------------ happy path
def test_finalize_happy_path_recycles_shuffle_and_serves_product(env):
    client = env["client"]
    _submit(client, "job", "exec-a", "alpha beta alpha", shard_id=0)
    _submit(client, "job", "exec-b", "beta gamma", shard_id=1)
    _submit(client, "job", "exec-a", "alpha gamma gamma", shard_id=2)

    r = _finalize(client, "job", [0, 1, 2])
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["shards_merged"] == 3
    assert body["download_url"] == "/jobs/job/result"
    assert body["product_bytes"] > 0
    assert body["product_path"].startswith(env["products"])

    # Product: NDJSON, one word per line, Unicode-sorted, totals exact.
    lines = _download(client, "job")
    assert lines == [
        {"word": "alpha", "count": 3},
        {"word": "beta", "count": 2},
        {"word": "gamma", "count": 3},
    ]
    assert [l["word"] for l in lines] == sorted(l["word"] for l in lines)

    # Shuffle files of the job are recycled from both executors.
    assert _wc_files(env, "exec-a") == []
    assert _wc_files(env, "exec-b") == []

    # Manifest no longer tracks the shards; the job is recorded as finalized.
    with open(env["cfg"].manifest_path) as fh:
        manifest = json.load(fh)
    assert "job" not in manifest["shards"]
    assert manifest["finalized_jobs"]["job"]["shard_ids"] == [0, 1, 2]

    # Word-count queries are served from the product now.
    wc = client.get("/jobs/job/word-count")
    assert wc.status_code == 200
    got = wc.json()
    assert got["source"] == "product"
    assert got["word_counts"] == {"alpha": 3, "beta": 2, "gamma": 3}
    assert got["shards_merged"] == 3
    assert got["shard_detail"] == []

    # New shards and re-finalization are rejected after finalization.
    assert _submit(client, "job", "exec-a", "late").status_code == 409
    assert _finalize(client, "job", [0, 1, 2]).status_code == 409


def test_finalize_requires_exact_shard_list_then_allows_resupply(env):
    client = env["client"]
    _submit(client, "job", "exec-a", "a b", shard_id=0)
    _submit(client, "job", "exec-a", "c", shard_id=1)

    # Missing shard 2: refused, and the refusal names the missing shard.
    r = _finalize(client, "job", [0, 1, 2])
    assert r.status_code == 409
    assert "missing=[2]" in r.json()["detail"]

    # Unexpected shard 1 not in the list: refused as well.
    r = _finalize(client, "job", [0])
    assert r.status_code == 409
    assert "unexpected=[1]" in r.json()["detail"]

    # The refused attempts changed nothing: shards still mergeable ...
    wc = client.get("/jobs/job/word-count").json()
    assert wc["source"] == "shards"
    assert wc["word_counts"] == {"a": 1, "b": 1, "c": 1}

    # ... the missing shard can be re-supplied (补传) ...
    assert _submit(client, "job", "exec-b", "a c", shard_id=2).status_code == 201
    # ... and the exact list now finalizes.
    r = _finalize(client, "job", [0, 1, 2])
    assert r.status_code == 200, r.text
    assert client.get("/jobs/job/word-count").json()["word_counts"] == {
        "a": 2, "b": 1, "c": 2,
    }


def test_finalize_unknown_job_and_missing_product(env):
    client = env["client"]
    assert _finalize(client, "nope", []).status_code == 404
    assert client.get("/jobs/nope/result").status_code == 404
    _submit(client, "job", "exec-a", "x", shard_id=0)
    # Not finalized yet: no product to download.
    assert client.get("/jobs/job/result").status_code == 404


def test_product_is_unicode_sorted_ndjson_and_each_shard_read_once(env, monkeypatch):
    client = env["client"]
    _submit(client, "uni", "exec-a", "élan Apple apple 中文 😀", shard_id=0)
    _submit(client, "uni", "exec-b", "apple Äpfel 中文 zebra", shard_id=1)
    _submit(client, "uni", "exec-a", "Élan élan", shard_id=2)

    reads: dict[str, int] = {}
    real_read = store_mod._read_word_count

    def counting_read(path):
        reads[path] = reads.get(path, 0) + 1
        return real_read(path)

    monkeypatch.setattr(store_mod, "_read_word_count", counting_read)
    r = _finalize(client, "uni", [0, 1, 2])
    assert r.status_code == 200, r.text

    # Every shard body was read exactly once during generation.
    assert len(reads) == 3
    assert all(n == 1 for n in reads.values())

    lines = _download(client, "uni")
    words = [l["word"] for l in lines]
    assert words == sorted(words)  # Unicode code-point order
    counts = {l["word"]: l["count"] for l in lines}
    assert counts == {
        "apple": 2, "Apple": 1, "élan": 2, "Élan": 1,
        "中文": 2, "😀": 1, "Äpfel": 1, "zebra": 1,
    }
    # Raw payload really is NDJSON: one JSON object per line.
    raw = client.get("/jobs/uni/result").text
    for ln in raw.splitlines():
        obj = json.loads(ln)
        assert set(obj) == {"word", "count"}


# --------------------------------------------------------------- conflict 409
def test_finalize_conflicts_with_inflight_merge(env):
    client = env["client"]
    for sid in range(3):
        _submit(client, "job", "exec-a", f"w{sid} " * 30, shard_id=sid)
    set_delays(env, merge_delay=0.25)

    from tests.conftest import MergeThread

    merge = MergeThread(client, "job")
    merge.start()
    threading.Event().wait(0.12)  # merge is mid-flight now

    r = _finalize(client, "job", [0, 1, 2])
    assert r.status_code == 409, r.text

    merge.join(timeout=30)
    assert merge.exc is None and merge.response.status_code == 200

    # Once the query finished, finalization proceeds normally.
    assert _finalize(client, "job", [0, 1, 2]).status_code == 200


def test_merge_conflicts_with_inflight_finalize_and_other_jobs_unaffected(env):
    client = env["client"]
    _submit(client, "job", "exec-a", "a a b", shard_id=0)
    _submit(client, "job", "exec-b", "b c", shard_id=1)
    _submit(client, "other", "exec-a", "x y", shard_id=0)
    set_delays(env, finalize_delay=0.3)

    fin = _FinalizeThread(client, "job", [0, 1])
    fin.start()
    threading.Event().wait(0.15)  # finalization is generating now

    # Same-job word-count query conflicts ...
    r = client.get("/jobs/job/word-count")
    assert r.status_code == 409, r.text
    # ... same-job submissions are rejected while finalizing ...
    assert _submit(client, "job", "exec-a", "late", shard_id=2).status_code == 409
    # ... a concurrent finalize of the same job conflicts too ...
    assert _finalize(client, "job", [0, 1]).status_code == 409
    # ... but other jobs submit, query and finalize as usual.
    assert _submit(client, "other", "exec-b", "z", shard_id=1).status_code == 201
    other = client.get("/jobs/other/word-count")
    assert other.status_code == 200 and other.json()["word_counts"] == {
        "x": 1, "y": 1, "z": 1,
    }
    assert _finalize(client, "other", [0, 1]).status_code == 200

    fin.join(timeout=30)
    assert fin.exc is None and fin.response.status_code == 200

    # After finalization the query works again, served from the product.
    wc = client.get("/jobs/job/word-count").json()
    assert wc["source"] == "product"
    assert wc["word_counts"] == {"a": 2, "b": 2, "c": 1}


def test_finalize_conflicts_with_inflight_decommission(env):
    client = env["client"]
    for sid in range(3):
        _submit(client, "job", "exec-a", f"word{sid} " * 20, shard_id=sid)
    set_delays(env, handoff_delay=0.2)

    dec = _DecommissionThread(client, "exec-a", 10**9)
    dec.start()
    threading.Event().wait(0.15)  # handoff is moving shards now

    r = _finalize(client, "job", [0, 1, 2])
    assert r.status_code == 409, r.text

    dec.join(timeout=30)
    assert dec.exc is None
    assert dec.response.status_code == 200 and dec.response.json()["success"] is True

    # After the handoff, finalization reads the shards at their new home.
    assert _finalize(client, "job", [0, 1, 2]).status_code == 200
    lines = _download(client, "job")
    assert {l["word"]: l["count"] for l in lines} == {
        "word0": 20, "word1": 20, "word2": 20,
    }


def test_decommission_conflicts_with_inflight_finalize(env):
    client = env["client"]
    _submit(client, "job", "exec-a", "a b a", shard_id=0)
    _submit(client, "job", "exec-a", "c", shard_id=1)
    set_delays(env, finalize_delay=0.3)

    fin = _FinalizeThread(client, "job", [0, 1])
    fin.start()
    threading.Event().wait(0.15)

    r = client.post(
        "/executors/decommission",
        json={"executor_id": "exec-a", "copy_byte_budget": 10**9},
    )
    assert r.status_code == 409, r.text

    fin.join(timeout=30)
    assert fin.exc is None and fin.response.status_code == 200

    # The executor was never touched; with the job finalized it can leave.
    statuses = {e["executor_id"]: e["state"] for e in client.get("/executors").json()}
    assert statuses["exec-a"] == "ACTIVE"
    r = client.post(
        "/executors/decommission",
        json={"executor_id": "exec-a", "copy_byte_budget": 0},
    )
    assert r.json()["success"] is True


def test_decommission_after_finalize_skips_recycled_shards(env):
    client = env["client"]
    _submit(client, "done", "exec-a", "finalized words here", shard_id=0)
    _submit(client, "done", "exec-a", "more finalized", shard_id=1)
    _submit(client, "live", "exec-a", "still live", shard_id=0)
    assert _finalize(client, "done", [0, 1]).status_code == 200

    r = client.post(
        "/executors/decommission",
        json={"executor_id": "exec-a", "copy_byte_budget": 10**9},
    )
    assert r.status_code == 200 and r.json()["success"] is True
    moved = r.json()["moved_shards"]
    # Only the still-live job's shard is handed over; the finalized job's
    # recycled shards are skipped entirely.
    assert {s["job_id"] for s in moved} == {"live"}
    assert _wc_files(env, "exec-a") == []

    # The finalized job keeps answering from its product.
    wc = client.get("/jobs/done/word-count").json()
    assert wc["source"] == "product"
    assert wc["word_counts"] == {"finalized": 2, "words": 1, "here": 1, "more": 1}
    assert client.get("/jobs/live/word-count").json()["word_counts"] == {
        "still": 1, "live": 1,
    }


# ------------------------------------------------------------- failure modes
def test_failed_generation_preserves_shards_and_allows_retry(env, monkeypatch):
    client = env["client"]
    _submit(client, "job", "exec-a", "a b a", shard_id=0)
    _submit(client, "job", "exec-b", "b c", shard_id=1)
    before = _wc_files(env, "exec-a") + _wc_files(env, "exec-b")

    def boom(counts, path):
        raise OSError("simulated disk-full while writing run")

    monkeypatch.setattr(store_mod, "_write_sorted_run", boom)
    r = _finalize(client, "job", [0, 1])
    assert r.status_code == 500, r.text

    # Original shards and ownership are preserved; queries still work.
    assert _wc_files(env, "exec-a") + _wc_files(env, "exec-b") == before
    wc = client.get("/jobs/job/word-count").json()
    assert wc["source"] == "shards"
    assert wc["word_counts"] == {"a": 2, "b": 2, "c": 1}
    # No product was published.
    assert client.get("/jobs/job/result").status_code == 404
    # The job is not stuck in a finalizing state: 补传 and retry work.
    monkeypatch.undo()
    assert _submit(client, "job", "exec-a", "a c", shard_id=2).status_code == 201
    r = _finalize(client, "job", [0, 1, 2])
    assert r.status_code == 200, r.text
    assert client.get("/jobs/job/word-count").json()["word_counts"] == {
        "a": 3, "b": 2, "c": 2,
    }


def test_failed_publish_preserves_shards_and_allows_retry(env, monkeypatch):
    client = env["client"]
    _submit(client, "job", "exec-a", "x y x", shard_id=0)
    _submit(client, "job", "exec-b", "y z", shard_id=1)
    before = _wc_files(env, "exec-a") + _wc_files(env, "exec-b")

    def boom(src, dst):
        raise OSError("simulated publish failure")

    monkeypatch.setattr(store_mod, "_publish_file", boom)
    r = _finalize(client, "job", [0, 1])
    assert r.status_code == 500, r.text

    assert _wc_files(env, "exec-a") + _wc_files(env, "exec-b") == before
    assert client.get("/jobs/job/word-count").json()["word_counts"] == {
        "x": 2, "y": 2, "z": 1,
    }
    assert client.get("/jobs/job/result").status_code == 404
    # No temp output is left behind in the products directory.
    assert os.listdir(env["products"]) == []

    monkeypatch.undo()
    assert _finalize(client, "job", [0, 1]).status_code == 200
    lines = _download(client, "job")
    assert {l["word"]: l["count"] for l in lines} == {"x": 2, "y": 2, "z": 1}


# ---------------------------------------------------------------- persistence
def test_finalize_persists_across_restart(env):
    client = env["client"]
    _submit(client, "job", "exec-a", "persist me persist", shard_id=0)
    _submit(client, "job", "exec-b", "me too", shard_id=1)
    assert _finalize(client, "job", [0, 1]).status_code == 200

    # Restart the store on the same directories.
    restarted = Store(env["cfg"])
    with TestClient(create_app(restarted)) as c2:
        lines = _download(c2, "job")
        assert {l["word"]: l["count"] for l in lines} == {
            "persist": 2, "me": 2, "too": 1,
        }
        wc = c2.get("/jobs/job/word-count").json()
        assert wc["source"] == "product"
        assert wc["word_counts"] == {"persist": 2, "me": 2, "too": 1}
        assert _submit(c2, "job", "exec-a", "late", shard_id=2).status_code == 409
        assert _finalize(c2, "job", [0, 1]).status_code == 409


def test_crash_before_publish_recovers_to_live_job(env):
    client = env["client"]
    _submit(client, "job", "exec-a", "a b", shard_id=0)
    # Simulate a crash mid-finalization: temp run dir + an uncommitted
    # product directory exist, but the manifest never committed.
    os.makedirs(os.path.join(env["products"], "job.tmp.1.2"), exist_ok=True)
    os.makedirs(os.path.join(env["products"], "job"), exist_ok=True)
    with open(os.path.join(env["products"], "job", "word-counts.ndjson"), "w") as fh:
        fh.write('{"word": "stale", "count": 1}\n')

    restarted = Store(env["cfg"])
    # Uncommitted product output is reclaimed ...
    assert os.listdir(env["products"]) == []
    with TestClient(create_app(restarted)) as c2:
        # ... and the job is fully live again: query, 补传, finalize.
        assert c2.get("/jobs/job/word-count").json()["word_counts"] == {
            "a": 1, "b": 1,
        }
        assert _submit(c2, "job", "exec-a", "c", shard_id=1).status_code == 201
        assert _finalize(c2, "job", [0, 1]).status_code == 200
        lines = _download(c2, "job")
        assert {l["word"]: l["count"] for l in lines} == {
            "a": 1, "b": 1, "c": 1,
        }


def test_crash_after_publish_before_recycle_recovers(env):
    client = env["client"]
    _submit(client, "job", "exec-a", "a a b", shard_id=0)
    assert _finalize(client, "job", [0]).status_code == 200
    # Simulate a crash after the commit but before recycling finished:
    # a stale shuffle file reappears under the executor's job directory.
    stale_dir = os.path.join(env["dirs"]["exec-a"], "job")
    os.makedirs(stale_dir, exist_ok=True)
    with open(os.path.join(stale_dir, "shard-0.wc.json"), "w") as fh:
        json.dump({"a": 2, "b": 1}, fh)

    restarted = Store(env["cfg"])
    # The leftover shuffle directory is reclaimed on startup ...
    assert not os.path.exists(stale_dir)
    with TestClient(create_app(restarted)) as c2:
        # ... and the product keeps serving queries and downloads.
        assert c2.get("/jobs/job/word-count").json()["word_counts"] == {
            "a": 2, "b": 1,
        }
        lines = _download(c2, "job")
        assert {l["word"]: l["count"] for l in lines} == {"a": 2, "b": 1}


def test_finalize_empty_word_shard_produces_valid_product(env):
    client = env["client"]
    _submit(client, "job", "exec-a", "", shard_id=0)  # empty text -> empty counts
    _submit(client, "job", "exec-a", "real words", shard_id=1)
    r = _finalize(client, "job", [0, 1])
    assert r.status_code == 200, r.text
    lines = _download(client, "job")
    assert {l["word"]: l["count"] for l in lines} == {"real": 1, "words": 1}


@pytest.mark.parametrize("rounds", [3])
def test_finalize_is_repeatable_after_reset(env, rounds):
    client = env["client"]
    for i in range(rounds):
        _submit(client, f"job-{i}", "exec-a", "same words", shard_id=0)
        assert _finalize(client, f"job-{i}", [0]).status_code == 200
    client.post("/admin/reset")
    assert os.listdir(env["products"]) == []
    _submit(client, "fresh", "exec-a", "brand new", shard_id=0)
    assert _finalize(client, "fresh", [0]).status_code == 200
    assert client.get("/jobs/fresh/word-count").json()["word_counts"] == {
        "brand": 1, "new": 1,
    }
