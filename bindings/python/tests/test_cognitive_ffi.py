"""End-to-end Python ctypes FFI tests for newly exposed Kiban-Omega cognitive APIs."""

from __future__ import annotations

import array
import math
import struct
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

from kiban_omega import KibanOmega


def _norm(vec: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in vec))
    return [x / n for x in vec] if n > 0 else vec


class TestCognitiveFfiExtensions(unittest.TestCase):
    def test_record_cognitive_feedback_and_static_offset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with KibanOmega(tmp, num_lanes=2) as db:
                agent = 11
                m_a, _ = db.put_memory_cognitive(
                    agent,
                    "Deployment checklist for cluster alpha.",
                    embedding=_norm([0.8, 0.6, 0.0, 0.0]),
                    ts_secs=100.0,
                )
                m_b, _ = db.put_memory_cognitive(
                    agent,
                    "Deployment checklist for cluster beta.",
                    embedding=_norm([0.8, -0.6, 0.0, 0.0]),
                    ts_secs=100.0,
                )

                query_emb = _norm([1.0, 0.0, 0.0, 0.0])

                # Valid feedback slate favoring m_a over m_b is recorded (True).
                recorded = db.record_cognitive_feedback(
                    agent,
                    receipt_id=1001,
                    query_embedding=query_emb,
                    cited_ids=[m_a],
                    ignored_ids=[m_b],
                )
                self.assertTrue(recorded)

                # Empty cited_ids cannot form a feedback receipt and is skipped (False).
                skipped = db.record_cognitive_feedback(
                    agent,
                    receipt_id=1002,
                    query_embedding=query_emb,
                    cited_ids=[],
                    ignored_ids=[m_b],
                )
                self.assertFalse(skipped)

                # Static offset pointing strongly toward m_b's y-component shifts ranking to m_b.
                db.set_cognitive_static_offset(agent, [0.0, -2.0, 0.0, 0.0])
                hits_b = db.search_cognitive(
                    agent,
                    "deployment checklist",
                    query_embedding=query_emb,
                    now_t=105.0,
                    k=2,
                    weights={"semantic": 1.0, "lexical": 0.0, "graph": 0.0, "temporal": 0.0},
                )
                self.assertEqual(len(hits_b), 2)
                self.assertEqual(hits_b[0]["memory_id"], m_b)

                # Clearing static offset restores feedback-adapted preference for m_a.
                db.set_cognitive_static_offset(agent, [])
                hits_a = db.search_cognitive(
                    agent,
                    "deployment checklist",
                    query_embedding=query_emb,
                    now_t=105.0,
                    k=2,
                    weights={"semantic": 1.0, "lexical": 0.0, "graph": 0.0, "temporal": 0.0},
                )
                self.assertEqual(len(hits_a), 2)
                self.assertEqual(hits_a[0]["memory_id"], m_a)

    def test_search_cognitive_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with KibanOmega(tmp) as db:
                put = lambda text, vec, t: db.put_memory_cognitive(  # noqa: E731
                    1, text, embedding=vec, fact_key="home of ana", ts_secs=t, valid_from=t, tx_time=t
                )[0]
                lisbon = put("Ana lives in Lisbon", [1.0, 0.0, 0.0, 0.0], 100.0)
                again = put("Lisbon is where Ana lives", _norm([1.0, 0.1, 0.0, 0.0]), 200.0)
                oslo = put("Ana moved to Oslo", [0.0, 0.0, 1.0, 0.0], 300.0)
            # The versions are linked again when the store is opened.
            with KibanOmega(tmp) as db:
                find = lambda **kw: db.search_cognitive_changes(  # noqa: E731
                    1, "when did Ana move?", [0.5, 0.0, 0.5, 0.0], now_t=400.0, **kw
                )
                moved, reworded = find()
                self.assertEqual((moved["before"], moved["after"]), (again, oslo))
                self.assertEqual(moved["changed_at"], 300.0)
                self.assertGreater(moved["drift"], 1.0)
                self.assertEqual((reworded["before"], reworded["after"]), (lisbon, again))
                self.assertLess(reworded["drift"], 0.2)
                self.assertEqual([c["after"] for c in find(between=(None, 200.0))], [again])
                self.assertEqual([c["after"] for c in find(between=(201.0, None))], [oslo])
                self.assertEqual(len(find(k=1)), 1)
                self.assertEqual(find(k=0), [])
                self.assertEqual(db.search_cognitive_changes(2, "when did Ana move?"), [])

    def test_put_memory_with_context_and_search_cognitive_sessions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with KibanOmega(tmp, num_lanes=2) as db:
                agent = 22
                emb_base = _norm([1.0, 0.0, 0.0, 0.0])

                m_int1, _ = db.put_memory_cognitive_with_context(
                    agent,
                    "Alice reviewed the Orion architecture RFC in eng-core.",
                    embedding=_norm([0.99, 0.14, 0.0, 0.0]),
                    entities=["Alice", "Orion"],
                    ts_secs=1000.0,
                    channel="eng-core",
                    kind="slack_thread",
                    is_external=False,
                    typed_entities={"person": ["Alice"], "project": ["Orion"]},
                    speakers=["u_alice"],
                )
                m_int2, _ = db.put_memory_cognitive_with_context(
                    agent,
                    "Bob approved the Orion rollout schedule in eng-core.",
                    embedding=_norm([0.98, 0.20, 0.0, 0.0]),
                    entities=["Bob", "Orion"],
                    ts_secs=1060.0,
                    channel="eng-core",
                    kind="slack_thread",
                    is_external=False,
                    typed_entities={"person": ["Bob"], "project": ["Orion"]},
                    speakers=["u_bob"],
                )
                m_ext, _ = db.put_memory_cognitive_with_context(
                    agent,
                    "External vendor email about Orion architecture rollout quote.",
                    embedding=emb_base,
                    entities=["Vendor", "Orion"],
                    ts_secs=1120.0,
                    channel="vendor-mail",
                    kind="email",
                    is_external=True,
                    typed_entities={"org": ["Vendor"], "project": ["Orion"]},
                    speakers=["ext_vendor"],
                )

                # With allow_external=False, external sessions are partitioned AFTER internal ones
                # even though m_ext has the exact query embedding.
                internal_first = db.search_cognitive_sessions(
                    agent,
                    "Orion architecture rollout",
                    query_embedding=emb_base,
                    now_t=1200.0,
                    k=3,
                    prefix_k=2,
                    pool_size=20,
                    target_entity_type="person",
                    allow_external=False,
                    gap_secs=3600.0,
                )
                self.assertEqual(len(internal_first), 3)
                self.assertEqual({internal_first[0]["memory_id"], internal_first[1]["memory_id"]}, {m_int1, m_int2})
                self.assertEqual(internal_first[2]["memory_id"], m_ext)

                # With allow_external=True, m_ext is eligible in the top prefix.
                all_hits = db.search_cognitive_sessions(
                    agent,
                    "Orion architecture rollout quote",
                    query_embedding=emb_base,
                    now_t=1200.0,
                    k=3,
                    prefix_k=2,
                    pool_size=20,
                    target_entity_type=None,
                    allow_external=True,
                    gap_secs=3600.0,
                )
                self.assertEqual(all_hits[0]["memory_id"], m_ext)

    def test_search_cognitive_with_abstention_stages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with KibanOmega(tmp, num_lanes=2) as db:
                agent = 33
                review_emb = [1.0, 0.0, 0.0, 0.0]

                db.put_memory_cognitive_with_context(
                    agent,
                    "Code review for storage compaction scheduler and WAL durability guarantees.",
                    embedding=review_emb,
                    entities=["compaction"],
                    ts_secs=1000.0,
                    channel="pr-42",
                    kind="code_review",
                    is_external=False,
                    typed_entities={"system": ["compaction"]},
                    speakers=["alice", "bob"],
                )
                db.put_memory_cognitive_with_context(
                    agent,
                    "Weekly sync attendees alice bob carol discussed storage compaction scheduler.",
                    embedding=review_emb,
                    entities=["compaction"],
                    ts_secs=1050.0,
                    channel="sync-1",
                    kind="meeting_transcript",
                    is_external=False,
                    typed_entities={"system": ["compaction"]},
                    speakers=["alice", "bob", "carol"],
                )

                db.set_cognitive_constraint_schema(
                    agent,
                    predicates=[
                        {
                            "name": "reverted",
                            "query_triggers": ["reverted", "rolled back"],
                            "required_session_groups": [["reverted", "rollback"]],
                        }
                    ],
                    role_directory={"bob": "Engineering Lead", "carol": "QA Specialist"},
                    excluded_role_kinds=["meeting_transcript"],
                    use_default_stopwords=True,
                )

                # 1. Supported in-distribution query -> Answer (0)
                ans = db.search_cognitive_with_abstention(
                    agent,
                    "What did the Engineering Lead say about the compaction scheduler?",
                    query_embedding=review_emb,
                    now_t=2000.0,
                    k=5,
                    cosine_threshold=0.5,
                )
                self.assertEqual(ans["decision"], "answer")
                self.assertEqual(ans["decision_code"], 0)
                self.assertFalse(ans["should_abstain"])
                self.assertGreaterEqual(ans["max_cosine"], 0.99)
                self.assertGreaterEqual(len(ans["hits"]), 1)

                # 2. Role-swapped Stage-2 (OOD-B): QA Specialist only appeared in excluded meeting_transcript
                swapped = db.search_cognitive_with_abstention(
                    agent,
                    "What did the QA Specialist say about the compaction scheduler?",
                    query_embedding=review_emb,
                    now_t=2000.0,
                    k=5,
                    cosine_threshold=0.5,
                )
                self.assertEqual(swapped["decision"], "unsatisfied_constraint")
                self.assertEqual(swapped["decision_code"], 2)
                self.assertTrue(swapped["should_abstain"])
                self.assertGreaterEqual(swapped["max_cosine"], 0.99)

                # 3. Unsatisfied predicate Stage-2 (OOD-B): "reverted" not supported in anchor session
                bad_pred = db.search_cognitive_with_abstention(
                    agent,
                    "Why was the compaction scheduler reverted?",
                    query_embedding=review_emb,
                    now_t=2000.0,
                    k=5,
                    cosine_threshold=0.5,
                )
                self.assertEqual(bad_pred["decision"], "unsatisfied_constraint")
                self.assertEqual(bad_pred["decision_code"], 2)
                self.assertTrue(bad_pred["should_abstain"])
                self.assertGreaterEqual(bad_pred["max_cosine"], 0.99)

                # 4. Cross-workspace Stage-1 (OOD-A): orthogonal embedding -> LowSemanticSimilarity (1)
                ood_a = db.search_cognitive_with_abstention(
                    agent,
                    "What is the weather in Tokyo?",
                    query_embedding=[0.0, 1.0, 0.0, 0.0],
                    now_t=2000.0,
                    k=5,
                    cosine_threshold=0.5,
                )
                self.assertEqual(ood_a["decision"], "low_semantic_similarity")
                self.assertEqual(ood_a["decision_code"], 1)
                self.assertTrue(ood_a["should_abstain"])
                self.assertLess(ood_a["max_cosine"], 0.5)

    def test_put_and_search_cognitive_hyperbolic_abstraction_zoom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with KibanOmega(tmp, num_lanes=2) as db:
                agent = 44
                dir_sec = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                dir_stor = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                dir_sec_leaf = _norm([0.96, 0.0, 0.28, 0.0, 0.0, 0.0, 0.0, 0.0])
                dir_stor_leaf = _norm([0.0, 0.96, 0.0, 0.28, 0.0, 0.0, 0.0, 0.0])

                # Core abstract rules near the hyperboloid origin
                m_core_sec, _ = db.put_memory_cognitive_hyperbolic(
                    agent,
                    "Core Rule: Never expose raw credentials in logs or telemetry.",
                    tangent_embedding=dir_sec,
                    abstraction_radius=0.35,
                    entities=["security", "credentials"],
                    ts_secs=1000.0,
                    fact_key="rule:security:credentials",
                )
                m_core_stor, _ = db.put_memory_cognitive_hyperbolic(
                    agent,
                    "Core Rule: Every WAL write must pass CRC32C and parity verification.",
                    tangent_embedding=dir_stor,
                    abstraction_radius=0.45,
                    entities=["wal", "crc32c"],
                    ts_secs=1005.0,
                    fact_key="rule:storage:wal",
                )

                # Specific leaf episodes near the boundary
                m_leaf_sec, _ = db.put_memory_cognitive_hyperbolic(
                    agent,
                    "Episode #412: Scrubbed leaked API token from staging ingress log.",
                    tangent_embedding=dir_sec_leaf,
                    abstraction_radius=2.8,
                    entities=["security", "ingress"],
                    ts_secs=1100.0,
                )
                m_leaf_stor, _ = db.put_memory_cognitive_hyperbolic(
                    agent,
                    "Episode #419: Recovered torn 512B sector via GF(2^8) parity.",
                    tangent_embedding=dir_stor_leaf,
                    abstraction_radius=2.9,
                    entities=["wal", "parity"],
                    ts_secs=1120.0,
                )

                # 1. Full geodesic nearest-neighbor recall near security leaf
                nn_hits = db.search_cognitive_hyperbolic(
                    agent,
                    query_tangent=dir_sec_leaf,
                    query_radius=2.8,
                    k=4,
                    rerank_candidates=16,
                )
                self.assertEqual(len(nn_hits), 4)
                self.assertEqual(nn_hits[0]["memory_id"], m_leaf_sec)
                self.assertLess(nn_hits[0]["distance"], 1e-2)
                self.assertAlmostEqual(nn_hits[0]["radius"], 2.8, places=2)
                raw = db.get_id(nn_hits[0]["memory_id"])
                self.assertIsNotNone(raw)
                self.assertIn(b"Episode #412", raw)

                # 2. Abstraction zoom to CORE rules [0.0, 1.0]
                core_hits = db.search_cognitive_hyperbolic(
                    agent,
                    query_tangent=dir_sec_leaf,
                    query_radius=2.8,
                    min_radius=0.0,
                    max_radius=1.0,
                    k=10,
                )
                self.assertEqual(len(core_hits), 2)
                self.assertEqual(core_hits[0]["memory_id"], m_core_sec)
                self.assertEqual(core_hits[1]["memory_id"], m_core_stor)
                for h in core_hits:
                    self.assertLessEqual(h["radius"], 1.0)

                # 3. Abstraction zoom to LEAF episodes [2.0, 4.0]
                leaf_hits = db.search_cognitive_hyperbolic(
                    agent,
                    query_tangent=dir_stor,
                    query_radius=0.4,
                    min_radius=2.0,
                    max_radius=4.0,
                    k=10,
                )
                self.assertEqual(len(leaf_hits), 2)
                self.assertEqual(leaf_hits[0]["memory_id"], m_leaf_stor)
                self.assertEqual(leaf_hits[1]["memory_id"], m_leaf_sec)
                for h in leaf_hits:
                    self.assertGreaterEqual(h["radius"], 2.0)
                    self.assertLessEqual(h["radius"], 4.0)

    def test_deep_hyperbolic_memories_survive_delete_and_reopen(self) -> None:
        agent = 45
        # At radius 10 neighbours differ by an angle of about exp(-10).
        point = lambda i: [1.0, i * 5e-5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        with tempfile.TemporaryDirectory() as tmp:
            with KibanOmega(tmp, num_lanes=2) as db:
                ids = [
                    db.put_memory_cognitive_hyperbolic(
                        agent, f"memory {i}", point(i), abstraction_radius=10.0, ts_secs=float(i)
                    )[0]
                    for i in range(600)
                ]
                db.delete_memory(agent, ids[301])
                db.sync_all()
                before = db.search_cognitive_hyperbolic(agent, point(300), query_radius=10.0, k=5)

            with KibanOmega(tmp, num_lanes=2) as db:
                hits = db.search_cognitive_hyperbolic(agent, point(300), query_radius=10.0, k=5)
                self.assertEqual(hits, before)
                self.assertEqual(hits[0]["memory_id"], ids[300])
                self.assertEqual(hits[1]["memory_id"], ids[299])
                self.assertEqual(hits[0]["radius"], 10.0)
                self.assertLess(hits[0]["distance"], 1e-3)
                self.assertGreater(hits[1]["distance"], 0.5)
                self.assertNotIn(ids[301], [h["memory_id"] for h in hits])
                band = dict(query_radius=10.0, k=1000)
                deep = db.search_cognitive_hyperbolic(agent, point(0), min_radius=9.0, **band)
                self.assertEqual(len(deep), 599)
                self.assertEqual(db.search_cognitive_hyperbolic(agent, point(0), max_radius=9.0, **band), [])

    def test_scope_prefers_the_project_of_who_is_asked_about(self) -> None:
        axis = lambda i: [float(i == j) for j in range(8)]
        with tempfile.TemporaryDirectory() as tmp:
            with KibanOmega(tmp, num_lanes=2) as db:
                ids = [
                    db.put_memory_cognitive(
                        7, f"The launch checklist, item {i}", axis(i), [who], ts_secs=1.0, scope=scope
                    )[0]
                    for scope, who in (("atlas", "Alice"), ("Überwald", "Boris"))
                    for i in range(5)
                ]
                db.put_memory_cognitive(7, "Quartz", entities=["Dmitri"], ts_secs=1.0, scope="Überwald")
                db.sync_all()
            for _ in range(2):
                with KibanOmega(tmp, num_lanes=2) as db:
                    question = "What is item 3 of the launch checklist of Dmitri?"
                    hits = db.search_cognitive(7, question, axis(3), now_t=2.0, k=20)
                    self.assertEqual([h["memory_id"] for h in hits[:2]], [ids[8], ids[3]])

    def test_mutable_embedding_storage_pinned_during_native_call(self) -> None:
        from kiban_omega import _as_f32_buf

        for vec in (array.array("f", [1.0]), bytearray(4)):
            _, n, pin = _as_f32_buf(vec)
            self.assertEqual(n, 1)
            with self.assertRaises(BufferError):
                vec.append(0)
            del pin
            vec.append(0)

    def test_short_batch_inputs_rejected_before_write(self) -> None:
        class Short(list):
            def __len__(self):
                return 2

        with tempfile.TemporaryDirectory() as tmp, KibanOmega(tmp) as db:
            for texts, kwargs in [
                (Short(["a"]), {}),
                (["a", "b"], {"importance": Short([1.0])}),
                (["a", "b"], {"embeddings": [Short([1.0]), Short([2.0])]}),
            ]:
                with self.assertRaises(ValueError):
                    db.put_memories_cognitive_batch(1, texts, **kwargs)
            self.assertEqual(db.recent_for_agent(1, 2), [])

    def test_numpy_embeddings(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is optional")
        with tempfile.TemporaryDirectory() as tmp, KibanOmega(tmp) as db:
            tiny = np.eye(2, dtype=np.float32)
            tiny_ids = db.put_memories_cognitive_batch(2, ["a", "b"], embeddings=tiny)
            hit = db.search_cognitive(2, "", query_embedding=tiny[0], k=1)[0]
            self.assertEqual(hit["memory_id"], tiny_ids[0][0])
            matrix = np.eye(4, dtype=np.float32)
            ids = db.put_memories_cognitive_batch(1, ["a", "b"], embeddings=matrix[:2])
            matrix.flags.writeable = False
            unaligned = np.frombuffer(bytearray(17), offset=1, dtype=np.float32)
            unaligned[:] = matrix[0]
            for query in (matrix[0], matrix[:, 0], matrix[0].astype(">f8"), unaligned):
                hits = db.search_cognitive(1, "", query_embedding=query, k=1)
                self.assertEqual(hits[0]["memory_id"], ids[0][0])

    def test_zero_copy_embedding_buffer_protocols(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with KibanOmega(tmp, num_lanes=2) as db:
                agent = 55
                v_list = _norm([1.0, 0.2, 0.0, 0.0])
                v_arr = array.array("f", v_list)
                v_f64 = array.array("d", v_list)
                v_bytes = v_arr.tobytes()
                v_ba = bytearray(v_bytes)
                v_mv_rw = memoryview(v_arr)
                v_mv_ro = memoryview(v_bytes)
                # Sliced writable & readonly views (including unaligned byte slice)
                padded_arr = array.array("f", [9.0] + v_list + [9.0])
                v_mv_slice = memoryview(padded_arr)[1:5]
                padded_bytes = b"\x00\x00\x00\x00" + v_bytes
                v_mv_ro_slice = memoryview(padded_bytes)[4:20]
                unaligned_ba = bytearray(b"\x7f" + v_bytes)
                v_unaligned_mv = memoryview(unaligned_ba)[1:17]
                interleaved = bytearray(2 * len(v_bytes))
                interleaved[::2] = v_bytes

                # Store an orthogonal distractor and our target using different buffer types
                m_other, _ = db.put_memory_cognitive(
                    agent,
                    "Distractor memory",
                    embedding=array.array("f", [0.0, 0.0, 1.0, 0.0]),
                    ts_secs=100.0,
                )
                m_target, _ = db.put_memory_cognitive(
                    agent,
                    "Target memory stored via readonly view",
                    embedding=v_mv_ro,
                    entities=[f"ent{i}" for i in range(20)],  # > 16 entities exercises heap spill
                    ts_secs=100.0,
                )

                only_sem = {"semantic": 1.0, "lexical": 0.0, "graph": 0.0, "temporal": 0.0}
                variants = [
                    v_list,
                    tuple(v_list),
                    v_arr,
                    v_f64,
                    v_bytes,
                    v_ba,
                    v_mv_rw,
                    v_mv_ro,
                    v_mv_slice,
                    v_mv_ro_slice,
                    v_unaligned_mv,
                    memoryview(interleaved)[::2],
                ]
                baseline_score = None
                for q in variants:
                    hits = db.search_cognitive(
                        agent, "", query_embedding=q, now_t=100.0, k=2, weights=only_sem
                    )
                    self.assertEqual(len(hits), 2)
                    self.assertEqual(hits[0]["memory_id"], m_target)
                    self.assertEqual(hits[1]["memory_id"], m_other)
                    if baseline_score is None:
                        baseline_score = hits[0]["score"]
                    else:
                        self.assertAlmostEqual(hits[0]["score"], baseline_score, places=5)

                # Invalid byte length not divisible by 4 raises ValueError
                with self.assertRaises(ValueError):
                    db.search_cognitive(agent, "", query_embedding=b"\x01\x02\x03", now_t=100.0)

                # set_embeddings accepts 2D numpy-style matrix and flat buffer with embedding_dim
                mat = array.array("f", [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0])
                changed = db.set_embeddings(
                    agent, [m_other, m_target], memoryview(mat).cast("B").cast("f", (2, 4)).toreadonly()
                )
                self.assertEqual(changed, 2)
                hits = db.search_cognitive(
                    agent,
                    "",
                    query_embedding=array.array("f", [0.0, 0.0, 0.0, 1.0]),
                    now_t=100.0,
                    k=2,
                    weights=only_sem,
                )
                self.assertEqual(hits[0]["memory_id"], m_other)

                # Replace via flat 1D array with explicit embedding_dim
                changed2 = db.set_embeddings(
                    agent, [m_other, m_target], mat, embedding_dim=4
                )
                self.assertEqual(changed2, 2)

    def test_put_memories_cognitive_batch_and_large_k_and_threads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with KibanOmega(tmp, num_lanes=4) as db:
                agent = 66
                # Empty batch is a clean no-op
                self.assertEqual(db.put_memories_cognitive_batch(agent, []), [])

                n = 80  # > 64 default thread-local hit buffer capacity
                dim = 8
                texts = [f"Batch memory #{i} about subsystem_{i % 7}" for i in range(n)]
                vecs = [
                    _norm([1.0 if j == (i % dim) else 0.05 for j in range(dim)])
                    for i in range(n)
                ]
                flat = array.array("f")
                for v in vecs:
                    flat.extend(v)
                entities_list = [[f"sub_{i % 7}", "batch"] for i in range(n)]
                fact_keys = ["city:alice" if i in (0, 1) else None for i in range(n)]
                ts_list = [1000.0 + i for i in range(n)]

                res = db.put_memories_cognitive_batch(
                    agent,
                    texts,
                    embeddings=flat,
                    embedding_dim=dim,
                    entities_list=entities_list,
                    decay_lambda=0.0,
                    importance=1.5,
                    ts_secs=ts_list,
                    fact_keys=fact_keys,
                )
                self.assertEqual(len(res), n)
                ids = [mid for mid, _ in res]
                # Fact key superseding worked within the batch
                self.assertTrue(db.is_superseded(agent, ids[0]))
                self.assertFalse(db.is_superseded(agent, ids[1]))

                # Large k (> 64) grows thread-local hit buffer cleanly
                hits = db.search_cognitive(
                    agent, "subsystem", query_embedding=array.array("f", vecs[3]), now_t=1200.0, k=n
                )
                self.assertEqual(len(hits), n)
                self.assertEqual(db.search_cognitive(agent, "subsystem", k=0), [])

                # Batch with list[list[float]] on a second agent
                res2 = db.put_memories_cognitive_batch(
                    agent + 1,
                    texts[:10],
                    embeddings=vecs[:10],
                    ts_secs=2000.0,
                )
                self.assertEqual(len(res2), 10)
                self.assertEqual(db.get_id(res2[0][0]), texts[0].encode("utf-8"))

                # Multi-threaded search + put exercises thread-local scratch isolation
                q_arr = array.array("f", vecs[2])

                def worker(tid: int) -> int:
                    total = 0
                    for j in range(25):
                        h = db.search_cognitive(
                            agent, f"subsystem_{tid % 7}", query_embedding=q_arr, now_t=1200.0, k=10
                        )
                        total += len(h)
                    return total

                with ThreadPoolExecutor(max_workers=4) as pool:
                    totals = list(pool.map(worker, range(4)))
                self.assertTrue(all(t == 250 for t in totals), totals)

                # Input validation errors
                with self.assertRaises(ValueError):
                    db.put_memories_cognitive_batch(agent, ["a", "b"], embeddings=flat)  # missing embedding_dim
                with self.assertRaises(ValueError):
                    db.put_memories_cognitive_batch(agent, ["a", "b"], entities_list=[["x"]])

            # Persistence check after reopen
            with KibanOmega(tmp, num_lanes=4) as db2:
                self.assertEqual(db2.get_id(ids[0]), texts[0].encode("utf-8"))
                self.assertEqual(db2.get_id(ids[-1]), texts[-1].encode("utf-8"))
                self.assertTrue(db2.is_superseded(agent, ids[0]))


if __name__ == "__main__":
    unittest.main()
