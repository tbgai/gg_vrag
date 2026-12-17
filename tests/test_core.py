"""Offline unit tests for the VRAG retrieval/ingest/index layers.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from search_engine import config  # noqa: E402
from search_engine import ingest  # noqa: E402
from search_engine import sparse_index  # noqa: E402


class ConfigAndSparseTests(unittest.TestCase):
    def test_resolve_under_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            root.mkdir()
            inside = root / "a" / "b.txt"
            inside.parent.mkdir()
            inside.write_text("x", encoding="utf-8")
            self.assertEqual(config.resolve_under(root, "a/b.txt"), inside.resolve())
            with self.assertRaises(ValueError):
                config.resolve_under(root, "../outside.txt")
            with self.assertRaises(ValueError):
                config.resolve_under(root, str(Path(td) / "outside.txt"))

    def test_wemm_native_document_and_instruction(self):
        video = {"type": "video", "file_path": "C:/x/clip.mp4"}
        doc = config.wemm_native_document(video, "instr")
        self.assertEqual(doc, {"video": "C:/x/clip.mp4", "use_audio_in_video": True, "instruction": "instr"})
        text = {"type": "table", "content": "a,b"}
        self.assertEqual(config.wemm_native_document(text), {"text": "a,b"})
        audio = {"type": "audio", "file_path": "C:/x/a.wav"}
        self.assertEqual(config.wemm_native_document(audio), {"audio": "C:/x/a.wav"})

    def test_modality_maps_consistent(self):
        for mod, exts in config.MODALITY_EXT.items():
            for ext in exts:
                self.assertEqual(config.EXT_MODALITY[ext], mod)

    def test_bm25_inverted_matches_naive_formula(self):
        docs = ["苹果 香蕉 苹果", "香蕉 橙子", "深度 学习 模型"]
        engine = sparse_index.CharBM25(docs)
        query = "苹果 香蕉"
        scores = engine.scores(query)
        # Naive reference implementation of the same BM25 math.
        q_tokens = sparse_index.tokenize(query)
        from collections import Counter
        q_counts = Counter(q_tokens)
        for i, doc in enumerate(docs):
            tokens = sparse_index.tokenize(doc)
            counts = Counter(tokens)
            dl = len(tokens)
            expected = 0.0
            for term, qtf in q_counts.items():
                tf = counts.get(term, 0)
                if not tf or term not in engine.idf:
                    continue
                idf = engine.idf[term]
                denom = tf + engine.k1 * (1.0 - engine.b + engine.b * dl / engine.avgdl)
                expected += idf * (tf * (engine.k1 + 1.0)) / denom * min(qtf, 2)
            self.assertAlmostEqual(scores[i], expected, places=10)
        top = engine.search("深度学习", top_n=2)
        self.assertEqual(top[0][0], 2)
        self.assertEqual(engine.search("不存在词xyz", top_n=5), [])


class IngestTests(unittest.TestCase):
    def test_subset_ingest_uid_matches_full_ingest(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corpus = root / "uploads"
            (corpus / "text").mkdir(parents=True)
            text_file = corpus / "text" / "note.txt"
            text_file.write_text("这是一段测试文本，用于验证 chunk uid 的稳定性。" * 10, encoding="utf-8")
            out_full = root / "full_index"
            out_sub = root / "sub_index"
            full_chunks = ingest.ingest(corpus, out_full / "chunks.jsonl", asr_model="small")
            sub_chunks = ingest.ingest(
                corpus, out_sub / "chunks.jsonl", asr_model="small", files=[text_file]
            )
            self.assertTrue(full_chunks)
            self.assertEqual([c["uid"] for c in full_chunks], [c["uid"] for c in sub_chunks])
            for chunk in full_chunks:
                self.assertTrue(chunk["source_path"].replace("\\", "/").endswith("uploads/text/note.txt"))
                self.assertTrue(chunk["source_uri"].startswith(("/media/", "file:///")))

    def test_transcribe_cache_skips_second_asr_call(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "audio.wav"
            source.write_bytes(b"fake")
            calls = {"n": 0}

            class FakeASR:
                def cache_key(self, path):
                    return "key1"

                def transcribe(self, path):
                    calls["n"] += 1
                    return [{"start": 0.0, "end": 1.0, "text": "你好"}], ""

            cache_dir = root / ".chunks"
            segs, err = ingest._transcribe_cached(FakeASR(), source, cache_dir)
            self.assertEqual(err, "")
            self.assertEqual(len(segs), 1)
            segs2, err2 = ingest._transcribe_cached(FakeASR(), source, cache_dir)
            self.assertEqual(err2, "")
            self.assertEqual(segs, segs2)
            self.assertEqual(calls["n"], 1)


class FakeEngineMixin:
    def make_engine(self):
        env = {
            "VRAG_RERANK_BACKEND": "none",
            "VRAG_CE_GATE": "0",
            "VRAG_HYBRID": "1",
            "VRAG_HUB_PENALTY": "0.0",
        }
        patches = [mock.patch.dict(os.environ, env, clear=False)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        from search_engine.search_engine import SearchEngine

        engine = SearchEngine("WeMM-Embedding-Omni-3B")
        engine.dimension = 4
        return engine

    def install_index(self, engine, entries, vectors):
        import faiss

        engine.index = faiss.IndexFlatIP(engine.dimension)
        engine.index.add(np.asarray(vectors, dtype="float32"))
        engine.file_data_list = entries
        engine._setup_retrieval()


class SearchEngineTests(unittest.TestCase, FakeEngineMixin):
    def _entry(self, uid, content, source_name="doc.txt"):
        return {
            "uid": uid,
            "type": "text",
            "source_name": source_name,
            "source_path": f"C:/tmp/{source_name}",
            "source_uri": "/media/search_engine/corpus/full/" + source_name,
            "content": content,
            "preview": content[:50],
            "location": {},
        }

    def test_per_request_options_are_isolated(self):
        engine = self.make_engine()
        self.install_index(
            engine,
            [self._entry("u1", "hello world")],
            [[0.5, 0.5, 0.5, 0.5]],
        )
        engine._encode_queries = lambda queries: np.tile(
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype="float32"), (len(queries), 1)
        )

        def run(threshold):
            result = engine.search(
                "hello",
                top_k=1,
                overrides={
                    "hybrid_enabled": False,
                    "hub_penalty": 0.0,
                    "min_score": threshold,
                },
            )[0]
            return threshold, result["status"]

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(run, [0.9, 0.1] * 20))
        for threshold, status in results:
            self.assertEqual(status, "no_match" if threshold == 0.9 else "ok")

    def test_hybrid_toggle_affects_ranking(self):
        engine = self.make_engine()
        entries = [self._entry("u1", "apple apple"), self._entry("u2", "zzz zzz")]
        # u2 is closer in dense space; u1 matches lexically.
        self.install_index(engine, entries, [[0.1, 0.99, 0.0, 0.0], [0.9, 0.4, 0.0, 0.0]])
        engine._encode_queries = lambda queries: np.array([[1.0, 0.0, 0.0, 0.0]], dtype="float32")

        hybrid = engine.search(
            "apple",
            top_k=2,
            overrides={
                "hybrid_enabled": True, "hub_penalty": 0.0, "min_score": 0.0,
                "bm25_min_score": 0.0, "bm25_rel_cut": 0.0,
                "gate_enabled": False,
            },
        )[0]
        dense_only = engine.search(
            "apple",
            top_k=2,
            overrides={
                "hybrid_enabled": False, "hub_penalty": 0.0, "min_score": 0.0,
                "gate_enabled": False,
            },
        )[0]
        self.assertEqual(hybrid["results"][0]["data"]["uid"], "u1")
        self.assertEqual(dense_only["results"][0]["data"]["uid"], "u2")

    def test_build_index_prunes_stale_vectors(self):
        engine = self.make_engine()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jsonl = root / "chunks.jsonl"
            out = root / "idx"
            entries = [self._entry("u1", "aaa"), self._entry("u2", "bbb")]
            jsonl.write_text(
                "\n".join(json.dumps(e, ensure_ascii=False) for e in entries), encoding="utf-8"
            )
            engine._encode_documents = lambda batch, fps, max_frames: np.ones(
                (len(batch), engine.dimension), dtype="float32"
            )
            stats = engine.build_index(jsonl, out, bs=2, force=True)
            self.assertEqual(stats["total"], 2)

            # u2 disappears and a new chunk u3 arrives; u2's vector must be pruned.
            entries2 = [entries[0], self._entry("u3", "ccc")]
            jsonl.write_text(
                "\n".join(json.dumps(e, ensure_ascii=False) for e in entries2), encoding="utf-8"
            )
            stats2 = engine.build_index(jsonl, out, bs=2, force=False)
            self.assertEqual(stats2["total"], 2)
            self.assertEqual(
                [e["uid"] for e in engine.file_data_list], ["u1", "u3"]
            )

    def test_build_index_isolates_bad_item_in_batch(self):
        engine = self.make_engine()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jsonl = root / "chunks.jsonl"
            out = root / "idx"
            entries = [
                self._entry("good1", "aaa"),
                self._entry("bad", "bbb"),
                self._entry("good2", "ccc"),
            ]
            jsonl.write_text(
                "\n".join(json.dumps(e, ensure_ascii=False) for e in entries), encoding="utf-8"
            )

            def encode(batch, fps, max_frames):
                if any(e["uid"] == "bad" for e in batch):
                    raise RuntimeError("corrupt media")
                return np.ones((len(batch), engine.dimension), dtype="float32")

            engine._encode_documents = encode
            stats = engine.build_index(jsonl, out, bs=2, force=True)
            self.assertEqual(stats["indexed"], 2)
            self.assertEqual(stats["failed"], 1)
            self.assertEqual(stats["total"], 2)
            self.assertEqual([e["uid"] for e in engine.file_data_list], ["good1", "good2"])


class CorpusPurgeTests(unittest.TestCase):
    def test_batch_purge_removes_chunks_vectors_media_and_reloads_once(self):
        import faiss
        from search_engine import corpus_api

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            upload_root = root / "uploads"
            (upload_root / "text").mkdir(parents=True)
            target = upload_root / "text" / "a.txt"
            other = upload_root / "text" / "b.txt"
            target.write_text("a", encoding="utf-8")
            other.write_text("b", encoding="utf-8")
            media = root / "media" / "a_clip.wav"
            media.parent.mkdir()
            media.write_bytes(b"x")

            index_dir = root / "index"
            index_dir.mkdir()
            chunks = [
                {"uid": "u1", "source_name": "a.txt", "source_path": target.resolve().as_posix(),
                 "file_path": media.as_posix(), "type": "audio", "location": {}},
                {"uid": "u2", "source_name": "b.txt", "source_path": other.resolve().as_posix(),
                 "file_path": other.as_posix(), "type": "text", "location": {}},
            ]
            (index_dir / "chunks.jsonl").write_text(
                "\n".join(json.dumps(c, ensure_ascii=False) for c in chunks), encoding="utf-8"
            )
            model = "TestModel"
            faiss_file, data_file, meta_file = config.index_file_paths(index_dir, model)
            idx = faiss.IndexFlatIP(4)
            idx.add(np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype="float32"))
            faiss.write_index(idx, str(faiss_file))
            data_file.write_text(
                "\n".join(json.dumps(c, ensure_ascii=False) for c in chunks), encoding="utf-8"
            )
            meta_file.write_text(json.dumps({"num_vectors": 2, "vector_dimension": 4}), encoding="utf-8")

            class Resp:
                status_code = 200

            with mock.patch.object(corpus_api, "INDEX_DIR", index_dir), \
                 mock.patch.object(corpus_api, "INDEX_MODEL", model), \
                 mock.patch.object(corpus_api, "SEARCH_URL", "http://search"), \
                 mock.patch.object(corpus_api.requests, "post", return_value=Resp()) as post:
                stats = corpus_api._purge_files_from_index([target])
                key = corpus_api._target_key(target)
                self.assertEqual(stats[key]["chunks_removed"], 1)
                self.assertEqual(stats[key]["vectors_removed"], 1)
                self.assertEqual(stats[key]["media_removed"], 1)
                self.assertTrue(stats[key]["reloaded"])
                self.assertEqual(post.call_count, 1)
                self.assertEqual(post.call_args[0][0], "http://search/admin/reload")

            rows = [json.loads(l) for l in data_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["uid"], "u2")
            new_idx = faiss.read_index(str(faiss_file))
            self.assertEqual(new_idx.ntotal, 1)
            remaining = [json.loads(l) for l in (index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual([c["uid"] for c in remaining], ["u2"])
            self.assertFalse(media.exists())

    def test_safe_filename_sanitizes(self):
        from search_engine import corpus_api

        self.assertEqual(corpus_api._safe("../../evil.txt"), "evil.txt")
        self.assertEqual(corpus_api._safe('bad<name>"?.txt'), "bad_name___.txt")
        self.assertEqual(corpus_api._safe("..."), "file")

    def test_list_entries_sorted_by_upload_time_desc(self):
        from search_engine import corpus_api

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "text").mkdir()
            for name in ("old.txt", "new.txt", "mid.txt"):
                (root / "text" / name).write_text(name, encoding="utf-8")
            times = {"text/old.txt": 100, "text/new.txt": 300, "text/mid.txt": 200}
            with mock.patch.object(corpus_api, "UPLOAD_ROOT", root),                  mock.patch.object(corpus_api, "PROJECT_ROOT", root),                  mock.patch.object(corpus_api, "_load_upload_times", return_value=times):
                entries = corpus_api._list_entries()
            self.assertEqual(
                [e["name"] for e in entries],
                ["new.txt", "mid.txt", "old.txt"],
            )


class RerankCacheTests(unittest.TestCase):
    def test_store_recreates_cache_dir(self):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        import rerank_service as rr

        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td) / "nested" / ".ce_cache"
            old_dir = rr.CACHE_DIR
            try:
                rr.CACHE_DIR = cache_dir
                rr._store("k1", 0.75)
                self.assertTrue((cache_dir / "k1.json").is_file())
                shutil.rmtree(Path(td) / "nested")
                rr._store("k2", 0.25)
                self.assertTrue((cache_dir / "k2.json").is_file())
                with rr._lock:
                    rr._cache.clear()
                self.assertAlmostEqual(rr._load_cached("k2"), 0.25)
            finally:
                rr.CACHE_DIR = old_dir


if __name__ == "__main__":
    unittest.main()
