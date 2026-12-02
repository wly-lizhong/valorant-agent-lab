"""Download only selected JSON/H5 members; never execute the author's game runner.

Upstream weights stay in ignored runs/. No pickle/optimizer archives are loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

SOURCE_COMMIT = "a663f4ea7b20aebde884fbfa9d189fa8ba841454"
ARCHIVE_SIZE = 383525527
ARCHIVE_SHA256 = "0ffb33aead66b205775112cd7b5346319d4dc8f2532f945ca4ddd4f2d988b0f1"
ARCHIVE = "https://huggingface.co/datasets/TeaPearce/CounterStrike_Deathmatch/resolve/main/trained_models.zip"
MODEL = "ak47_sub_55k_drop_d4_dmexpert_28"
PINNED_MEMBERS = {
    MODEL+".json": "e6a3934039d3e583a59a60f69ee0650822d5dd9a0ae892d51ab3f8c769c2481a",
    MODEL+".h5": "6e89fa40c6c8ab3e7ef89373f1226d4622717e5476b5bef89ce9fcfa6ea46298",
    MODEL+"_stateful.json": "c7f1f4a13ca7a8cc86d84059684a412b79100c6dfc8c44d94046757cbaa8ea32",
    MODEL+"_stateful.h5": "1545d8a42754ce558744224bdce5e8532a8b78df83f3d4ad2c5c63dcc2dd2718",
}


def fetch(url, headers=None):
    request = urllib.request.Request(url, headers={"User-Agent": "valorant-agent-lab-research", **(headers or {})})
    with urllib.request.urlopen(request, timeout=45) as response:
        return response.read(), dict(response.headers), response.status


class RangeArchive(io.RawIOBase):
    """Strict bounded HTTP ranges: reject a server silently returning the full ZIP."""
    def __init__(self, url=ARCHIVE, size=ARCHIVE_SIZE):
        self.url, self.size, self.position = url, size, 0
        self.bytes_received = 0

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = (offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset)
        if not 0 <= self.position <= self.size:
            raise ValueError("Archive seek outside advertised size")
        return self.position

    def tell(self):
        return self.position

    def read(self, count=-1):
        count = self.size - self.position if count < 0 else min(count, self.size - self.position)
        chunks = []
        while count:
            amount = min(count, 4 * 1024 * 1024)
            start, end = self.position, self.position + amount - 1
            # Unique range URL avoids intermediate caches ignoring the Range header.
            data, headers, status = fetch(self.url + f"?download=true&range={start}-{end}",
                                          {"Range": f"bytes={start}-{end}"})
            content_range = next((v for k, v in headers.items() if k.lower() == "content-range"), "")
            if status != 206 or content_range != f"bytes {start}-{end}/{self.size}" or len(data) != amount:
                raise ValueError(f"Server ignored/mismatched requested range: {status} {content_range}")
            chunks.append(data)
            count -= amount
            self.position += amount
            self.bytes_received += amount
        return b"".join(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    identity = {"source_commit": SOURCE_COMMIT, "advertised_archive_sha256": ARCHIVE_SHA256,
                "full_archive_hash_verified": False, "archive_bytes": ARCHIVE_SIZE, "files": {}}
    for name in ("config.py", "dm_train_model.py", "dm_run_agent.py", "screen_input.py", "dm_infer_actions.py", "README.md"):
        target = args.output / name
        if not target.exists():
            data, _, _ = fetch(f"https://raw.githubusercontent.com/TeaPearce/Counter-Strike_Behavioural_Cloning/{SOURCE_COMMIT}/{name}")
            target.write_bytes(data)
        identity["files"][name] = hashlib.sha256(target.read_bytes()).hexdigest()
    archive = RangeArchive()
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        (args.output / "archive-members.json").write_text(json.dumps(names, indent=2), encoding="utf-8")
        for stem in (MODEL, MODEL + "_stateful"):
            for ext in (".json", ".h5"):
                matches = [n for n in names if Path(n).name == stem + ext]
                if len(matches) != 1:
                    raise ValueError(f"Expected one exact member {stem + ext}: {matches}")
                name = matches[0]
                target = args.output / (stem + ext)
                if not target.exists():
                    data = z.read(name)  # Also verifies each selected member's ZIP CRC.
                    target.write_bytes(data)
                identity["files"][target.name] = hashlib.sha256(target.read_bytes()).hexdigest()
                if identity["files"][target.name] != PINNED_MEMBERS[target.name]:
                    raise ValueError("Source weight changed; preserve evidence and do not train: " + target.name)
                print(json.dumps({"file": target.name, "bytes": target.stat().st_size}), flush=True)
    identity["range_bytes_received"] = archive.bytes_received
    (args.output / "source-identity.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
