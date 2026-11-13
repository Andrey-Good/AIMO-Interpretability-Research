import base64
import importlib.util
import io
import json
import os
import pathlib
import tempfile
import threading
import time
import unittest
import uuid


SOURCE = pathlib.Path(__file__).parents[1] / "molab_work_dispatch.py"
spec = importlib.util.spec_from_file_location("work_dispatch", SOURCE)
work = importlib.util.module_from_spec(spec)
spec.loader.exec_module(work)
bootstrap_spec = importlib.util.spec_from_file_location("work_bootstrap", SOURCE.with_name("molab_work_bootstrap.py"))
bootstrap = importlib.util.module_from_spec(bootstrap_spec)
bootstrap_spec.loader.exec_module(bootstrap)


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = pathlib.Path(self.tmp.name)
        self.bundle = b"# approved validation-only fixture\n"
        (self.root / "bundle.py").write_bytes(self.bundle)
        self.key = os.urandom(32)
        self.entry = dict(key_hex=self.key.hex(), assignment_id=str(uuid.uuid4()), gpu_uuid="GPU-test", root="/tmp/own-root", stage="validation", state="ready", bundle_path=str(self.root / "bundle.py"), bundle_bytes=len(self.bundle), bundle_sha256=work.sha(self.bundle))
        self.halt = False
        self.delivery = work.WorkDelivery(dict(store=str(self.root / "claims"), workers={"2": self.entry}), lambda: self.halt)
        self.client = str(uuid.uuid4())

    def request(self, **changes):
        value = dict(worker_id="2", assignment_id=self.entry["assignment_id"], gpu_uuid="GPU-test", client_id=self.client, issued_unix=time.time())
        value.update(changes)
        binding = work.context("2", self.entry)
        wire = work.seal(self.key, binding, "request", json.dumps(value).encode())
        return wire, work.sha(wire), work.auth(self.key, binding, work.sha(wire))

    def call(self, **changes):
        code, body = self.delivery.handle("2", *self.request(**changes))
        return code, json.loads(work.open_wire(self.key, work.context("2", self.entry), "reply", body)) if body else None

    def test_exact_bundle_and_durable_claim(self):
        code, value = self.call()
        self.assertEqual(code, 200)
        self.assertEqual(base64.b64decode(value["bundle_b64"]), self.bundle)
        self.assertEqual(json.loads((self.root / "claims/2.claim.json").read_bytes())["client_id"], self.client)

    def test_repeated_same_client_gets_same_assignment(self):
        self.assertEqual(self.call()[1], self.call()[1])

    def test_next_admitted_stage_keeps_original_client_and_claim(self):
        self.call()
        original_claim = (self.root / "claims/2.claim.json").read_bytes()
        next_bundle = b"# reviewed production preparation fixture\n"
        (self.root / "production.py").write_bytes(next_bundle)
        self.entry["artifacts"] = {"production_install": dict(stage="production_install", bundle_path=str(self.root / "production.py"), bundle_sha256=work.sha(next_bundle), bundle_bytes=len(next_bundle))}
        code, value = self.call(artifact="production_install")
        self.assertEqual((code, value["stage"], value["artifact"]), (200, "production_install", "production_install"))
        self.assertEqual(base64.b64decode(value["bundle_b64"]), next_bundle)
        self.assertEqual((self.root / "claims/2.claim.json").read_bytes(), original_claim)
        self.assertEqual(self.call(artifact="production_install")[1], value)

    def test_stage_not_explicitly_admitted_does_not_claim(self):
        self.assertEqual(self.call(artifact="collect_launch")[1]["status"], "artifact_not_admitted")
        self.assertFalse((self.root / "claims/2.claim.json").exists())
        self.assertEqual(self.call(artifact="../../bad"), (403, None))

    def test_empty_ack_stage_requires_admission_and_has_immutable_delivery(self):
        self.assertEqual(self.call(artifact="empty_ack")[1]["status"], "artifact_not_admitted")
        self.assertFalse((self.root / "claims/2.claim.json").exists())
        self.call()
        original_claim = (self.root / "claims/2.claim.json").read_bytes()
        bundle = b"# reviewed empty ACK fixture\n"
        path = self.root / "empty-ack.py"
        path.write_bytes(bundle)
        offer = dict(stage="empty_ack", bundle_path=str(path), bundle_sha256=work.sha(bundle), bundle_bytes=len(bundle))
        self.entry["artifacts"] = {"empty_ack": offer}
        code, value = self.call(artifact="empty_ack")
        self.assertEqual((code, value["artifact"]), (200, "empty_ack"))
        self.assertEqual(base64.b64decode(value["bundle_b64"]), bundle)
        self.assertEqual((self.root / "claims/2.claim.json").read_bytes(), original_claim)
        changed = bundle + b"# changed\n"
        path.write_bytes(changed)
        offer.update(bundle_sha256=work.sha(changed), bundle_bytes=len(changed))
        self.assertEqual(self.call(artifact="empty_ack")[1]["status"], "immutable_artifact_conflict")

    def test_delivered_artifact_cannot_be_changed_in_place(self):
        self.call()
        changed = b"# changed pinned bytes\n"
        (self.root / "bundle.py").write_bytes(changed)
        self.entry.update(bundle_sha256=work.sha(changed), bundle_bytes=len(changed))
        code, value = self.call()
        self.assertEqual((code, value["status"]), (409, "immutable_artifact_conflict"))

    def test_new_client_cannot_steal_assignment(self):
        self.call()
        code, value = self.call(client_id=str(uuid.uuid4()))
        self.assertEqual((code, value["status"]), (409, "client_conflict"))

    def test_wrong_gpu_assignment_time_and_identity_rejected(self):
        for changes in ({"gpu_uuid": "other"}, {"assignment_id": str(uuid.uuid4())}, {"issued_unix": time.time()-121}, {"worker_id": "4"}, {"client_id": "../../bad"}):
            with self.subTest(changes=changes):
                self.assertEqual(self.call(**changes), (403, None))
        self.assertFalse((self.root / "claims/2.claim.json").exists())

    def test_wire_tamper_and_wrong_auth_rejected(self):
        wire, digest, tag = self.request()
        self.assertEqual(self.delivery.handle("2", wire[:-1] + bytes([wire[-1] ^ 1]), digest, tag), (403, None))
        self.assertEqual(self.delivery.handle("2", wire, digest, "0"*64), (403, None))
        self.assertEqual(self.delivery.handle("4", wire, digest, tag), (403, None))

    def test_cipher_bound_to_assignment_gpu_and_direction(self):
        wire, _, _ = self.request()
        for binding, direction in ((work.context("4", self.entry), "request"), (work.context("2", dict(self.entry, gpu_uuid="other")), "request"), (work.context("2", dict(self.entry, assignment_id=str(uuid.uuid4()))), "request"), (work.context("2", self.entry), "reply")):
            with self.assertRaises(Exception):
                work.open_wire(self.key, binding, direction, wire)

    def test_native_and_server_wire_interoperate(self):
        binding = work.context("2", self.entry)
        request = bootstrap.wire(self.key, binding, "request", b"request fixture")
        self.assertEqual(work.open_wire(self.key, binding, "request", request), b"request fixture")
        reply = work.seal(self.key, binding, "reply", b"reply fixture")
        self.assertEqual(bootstrap.wire(self.key, binding, "reply", reply, decrypt=True), b"reply fixture")

    def test_native_refuses_http_redirect(self):
        with self.assertRaisesRegex(RuntimeError, "REDIRECT_FORBIDDEN"):
            bootstrap.NoRedirect().redirect_request(None, None, 302, "redirect", {}, "https://other.example")

    def test_halt_blocks_delivery_without_claim(self):
        self.halt = True
        code, value = self.call()
        self.assertEqual((code, value["status"]), (503, "halted"))
        self.assertFalse((self.root / "claims/2.claim.json").exists())

    def test_finished_and_unverified_have_no_work(self):
        for state in ("finished", "unverified"):
            self.entry["state"] = state
            code, value = self.call()
            self.assertEqual((code, value["status"]), (200, "no_work"))
            self.assertNotIn("bundle_b64", value)

    def test_modified_and_truncated_bundle_not_delivered(self):
        for data in (b"X" * len(self.bundle), self.bundle[:-1]):
            (self.root / "bundle.py").write_bytes(data)
            self.assertEqual(self.call()[1]["status"], "bundle_mismatch")

    def test_concurrent_different_clients_only_one_claim(self):
        barrier = threading.Barrier(2)
        results = []
        def run(client):
            barrier.wait()
            results.append(self.call(client_id=client)[0])
        threads = [threading.Thread(target=run, args=(str(uuid.uuid4()),)) for _ in range(2)]
        for t in threads: t.start()
        for t in threads: t.join()
        self.assertCountEqual(results, [200, 409])

    def handler(self, payload):
        body, digest, tag = payload
        class Connection:
            def settimeout(self, seconds): pass
        class Handler:
            path = "/v1/work/2"
            connection = Connection()
            headers = {"Content-Length": str(len(body)), "X-Work-SHA256": digest, "X-Work-Auth": tag}
            rfile = io.BytesIO(body)
            wfile = io.BytesIO()
            def send_response(self, code): self.code = code
            def send_header(self, *args): pass
            def end_headers(self): pass
            def send_error(self, code): self.code = code
        return Handler()

    def test_http_route_never_uses_packet_publisher(self):
        handler = self.handler(self.request())
        self.assertTrue(work.http_work(handler, self.delivery))
        self.assertEqual(handler.code, 200)
        packet = self.handler(self.request())
        packet.path = "/v1/packet/original-epoch"
        self.assertFalse(work.http_work(packet, self.delivery))
        self.assertFalse(hasattr(packet, "code"))

    def test_slow_download_reserves_only_one_work_slot(self):
        handler = self.handler(self.request())
        self.assertTrue(self.delivery.download_slot.acquire(False))
        try:
            work.http_work(handler, self.delivery)
            self.assertEqual(handler.code, 202)
        finally:
            self.delivery.download_slot.release()
        work.http_work(self.handler(self.request()), self.delivery)
        self.assertTrue(self.delivery.download_slot.acquire(False))
        self.delivery.download_slot.release()

    def test_bad_header_and_short_body_fail_without_claim(self):
        handler = self.handler(self.request())
        handler.headers["X-Work-Auth"] = "wrong"
        work.http_work(handler, self.delivery)
        self.assertEqual(handler.code, 403)
        handler = self.handler(self.request())
        handler.rfile = io.BytesIO(b"short")
        work.http_work(handler, self.delivery)
        self.assertEqual(handler.code, 503)
        self.assertFalse((self.root / "claims/2.claim.json").exists())


if __name__ == "__main__":
    unittest.main()
