import json

from ragbot.audit import GENESIS, AuditLog, verify


def test_chain_appends_and_verifies(tmp_path):
    log = AuditLog(tmp_path)
    r1 = log.append({"event": "a"})
    r2 = log.append({"event": "b"})
    assert r1["prev_hash"] == GENESIS
    assert r2["prev_hash"] == r1["record_hash"]
    assert verify(log.path) == (True, 2, "2 records, chain intact")


def test_resume_continues_chain(tmp_path):
    AuditLog(tmp_path).append({"event": "a"})
    r = AuditLog(tmp_path).append({"event": "b"})
    assert r["seq"] == 2
    assert verify(tmp_path / "audit-default.jsonl")[0]


def test_tampering_detected(tmp_path):
    log = AuditLog(tmp_path)
    for i in range(3):
        log.append({"event": "q", "answer": f"answer {i}"})
    lines = log.path.read_text().splitlines()
    rec = json.loads(lines[1])
    rec["answer"] = "edited"
    lines[1] = json.dumps(rec)
    log.path.write_text("\n".join(lines) + "\n")
    ok, _, msg = verify(log.path)
    assert not ok and "line 2" in msg


def test_deleted_record_detected(tmp_path):
    log = AuditLog(tmp_path)
    for i in range(3):
        log.append({"event": "q", "n": i})
    lines = log.path.read_text().splitlines()
    log.path.write_text("\n".join([lines[0], lines[2]]) + "\n")
    assert not verify(log.path)[0]


class FakeS3:
    def __init__(self, fail=False):
        self.puts, self.fail = [], fail

    def put_object(self, **kw):
        if self.fail:
            raise RuntimeError("s3 down")
        self.puts.append(kw)


def test_s3_copy_written_first(tmp_path):
    s3 = FakeS3()
    AuditLog(tmp_path, s3_bucket="b", s3_client=s3).append({"event": "a"})
    assert s3.puts[0]["Bucket"] == "b" and s3.puts[0]["ChecksumAlgorithm"] == "SHA256"

    failing = AuditLog(tmp_path / "x", s3_bucket="b", s3_client=FakeS3(fail=True))
    try:
        failing.append({"event": "a"})
    except RuntimeError:
        pass
    assert not failing.path.exists()  # local chain not advanced past an unpersisted record
