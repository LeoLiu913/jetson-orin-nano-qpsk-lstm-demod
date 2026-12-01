from __future__ import annotations

import hashlib
import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from import_orin_evidence import expected_digest, safe_members
from run_and_pack_orin_evidence import verify_manifest


class EvidenceToolTest(unittest.TestCase):
    def test_manifest_detects_modified_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = root / "payload.txt"
            payload.write_text("original\n", encoding="ascii")
            digest = hashlib.sha256(payload.read_bytes()).hexdigest()
            (root / "MANIFEST.sha256").write_text(
                f"{digest}  payload.txt\n", encoding="ascii"
            )
            self.assertTrue(verify_manifest(root)["ok"])
            payload.write_text("modified\n", encoding="ascii")
            report = verify_manifest(root)
            self.assertFalse(report["ok"])
            self.assertEqual(report["hash_mismatches"], ["payload.txt"])

    def test_checksum_sidecar_must_name_archive(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "evidence.tar.gz"
            archive.write_bytes(b"archive")
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            checksum = root / "evidence.tar.gz.sha256"
            checksum.write_text(
                f"{digest}  evidence.tar.gz\n", encoding="ascii"
            )
            self.assertEqual(expected_digest(checksum, archive), digest)
            checksum.write_text(f"{digest}  wrong.tar.gz\n", encoding="ascii")
            with self.assertRaises(ValueError):
                expected_digest(checksum, archive)

    def test_archive_path_traversal_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "bad.tar.gz"
            with tarfile.open(archive, "w:gz") as handle:
                member = tarfile.TarInfo("../escape.txt")
                payload = b"escape"
                member.size = len(payload)
                handle.addfile(member, io.BytesIO(payload))
            with tarfile.open(archive, "r:gz") as handle:
                with self.assertRaises(ValueError):
                    list(safe_members(handle, root / "out"))


if __name__ == "__main__":
    unittest.main()
