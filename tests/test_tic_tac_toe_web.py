from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from tasks.tic_tac_toe.web import server


@contextmanager
def live_server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


def test_catalog_payload_schema_and_stats() -> None:
    payload = server.catalog_payload()
    assert payload["stats"]["total"] == 2406
    assert payload["meta"]["default_filter"] == {
        "bucket_id": "black_n4",
        "tactic": "win_now",
    }
    assert len(payload["states"]) == 2406
    first = payload["states"][0]
    assert set(first) == {
        "state_id",
        "side_to_move",
        "bucket_id",
        "occupied_count",
        "black_count",
        "white_count",
        "empty_count",
        "board",
        "optimal_cell",
        "optimal_cell_name",
        "minimax_outcome",
        "tactic",
        "symmetry_orbit_id",
        "instruction",
    }
    assert len(first["board"]) == 9


def test_http_catalog_static_content_and_read_only_boundaries() -> None:
    with live_server() as base:
        with urlopen(f"{base}/api/catalog") as response:
            assert response.headers.get_content_type() == "application/json"
            payload = json.load(response)
            assert payload["stats"]["by_bucket"]["black_n6"]["total"] == 716

        with urlopen(f"{base}/") as response:
            assert response.headers.get_content_type() == "text/html"
            html = response.read().decode()
            assert "井字棋唯一最优状态浏览器" in html
            assert "three@0.160.0" in html

        with pytest.raises(HTTPError) as traversal:
            urlopen(f"{base}/%2e%2e/catalog.py")
        assert traversal.value.code == 403

        with pytest.raises(HTTPError) as missing:
            urlopen(f"{base}/missing")
        assert missing.value.code == 404

        request = Request(
            f"{base}/api/catalog",
            data=b"{}",
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(HTTPError) as read_only:
            urlopen(request)
        assert read_only.value.code == 405
