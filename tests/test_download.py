"""The downloader against a local server that drops connections."""

import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from recsys.data.download import fetch

BODY = bytes(range(256)) * 400


@pytest.fixture
def server():
    ranges = []

    class Flaky(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/file":
                self.send_error(404)
                return
            start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
            ranges.append(start)
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(BODY) - start))
            self.end_headers()
            self.wfile.write(BODY[start : start + 40_000])  # then hang up early

        def log_message(self, *args):
            pass

    s = HTTPServer(("127.0.0.1", 0), Flaky)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}", ranges
    s.shutdown()


def test_resumes_until_complete(server, tmp_path):
    url, ranges = server
    fetch(tmp_path / "f.bin", f"{url}/file", wait=0)
    assert (tmp_path / "f.bin").read_bytes() == BODY
    assert ranges == [0, 40_000, 80_000]
    assert not (tmp_path / "f.bin.part").exists()


def test_never_leaves_an_incomplete_file(server, tmp_path):
    with pytest.raises(OSError, match="incomplete"):
        fetch(tmp_path / "f.bin", f"{server[0]}/file", attempts=2, wait=0)
    assert not (tmp_path / "f.bin").exists()


def test_missing_file_fails_at_once(server, tmp_path):
    with pytest.raises(OSError, match="404"):
        fetch(tmp_path / "f.bin", f"{server[0]}/nope", wait=0)
