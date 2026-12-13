"""Integration tests for the Starlette web server and recognition API endpoints."""

import json
import socket
import threading
import time
import urllib.request

import pytest
import uvicorn

from server import web_app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def live_server_url():
    port = _find_free_port()
    config = uvicorn.Config(web_app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=1) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.1)

    yield url

    server.should_exit = True
    thread.join(timeout=3)


def test_index_and_static_assets(live_server_url):
    with urllib.request.urlopen(f"{live_server_url}/", timeout=5) as resp:
        html = resp.read().decode("utf-8")
        assert resp.status == 200
        assert "Document Scan" in html

    with urllib.request.urlopen(f"{live_server_url}/assets/styles.css", timeout=5) as resp:
        assert resp.status == 200
    with urllib.request.urlopen(f"{live_server_url}/assets/app.js", timeout=5) as resp:
        assert resp.status == 200


def test_health_and_reports_endpoints(live_server_url):
    with urllib.request.urlopen(f"{live_server_url}/api/health", timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        assert data["status"] == "ok"
        assert "pid" in data
        assert "trocr_available" in data["models"]
        assert len(data["samples"]) == 3

    with urllib.request.urlopen(f"{live_server_url}/api/reports", timeout=5) as resp:
        rep = json.loads(resp.read().decode("utf-8"))
        assert "metrics" in rep and "figures" in rep


def test_scan_sample_and_synthetic_endpoints(live_server_url):
    boundary = "----Project7Boundary"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="mode"\r\n\r\nstructured\r\n'
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="sample_key"\r\n\r\nsample_clean\r\n'
        f"--{boundary}--\r\n"
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{live_server_url}/api/scan",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        assert set(res["stages"].keys()) == {"original", "grayscale", "denoised", "binarized", "segmented"}
        assert res["clean_scan"].startswith("data:image/png;base64,")
        assert res["doc_type"] in ("brainware_form", "fiducial_form")
        assert res["meta"]["aligned"] is True
        assert len(res["fields"]) == 9
        roll_fld = next(f for f in res["fields"] if f["name"] == "Roll_Number")
        assert roll_fld["text"] == "23010346688"

    syn_payload = json.dumps(
        {
            "field_values": {
                "Name_of_the_Candidate": "SHOMBHUNATH KARAN",
                "Registration_Number": "23013001548",
                "Roll_Number": "23010346688",
                "Programme": "Bachelor of Computer Applications (Honours)",
                "Semester": "7th",
                "Gender": "Male",
                "Course_Code": "BCA77207 (Pr)",
                "Course_Name": "Image Processing",
            },
            "tilt_deg": 2.0,
            "shadow_strength": 0.2,
            "noise_sigma": 4.0,
        }
    ).encode("utf-8")
    syn_req = urllib.request.Request(
        f"{live_server_url}/api/scan-synthetic",
        data=syn_payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(syn_req, timeout=15) as resp:
        syn_res = json.loads(resp.read().decode("utf-8"))
        assert syn_res["meta"]["aligned"] is True
        assert len(syn_res["fields"]) == 8


def test_bulk_batch_scan_endpoint(live_server_url):
    from pathlib import Path

    img1 = Path("data/sample_forms/sample_clean.png").read_bytes()
    img2 = Path("data/sample_forms/sample_tilted_shadow.png").read_bytes()

    boundary = b"----Project7BatchBoundary"
    parts = []
    parts.append(
        b"--" + boundary + b'\r\nContent-Disposition: form-data; name="mode"\r\n\r\nstructured\r\n'
    )
    for fname, raw in [(b"clean.png", img1), (b"tilted.png", img2)]:
        parts.append(
            b"--" + boundary
            + b'\r\nContent-Disposition: form-data; name="files"; filename="' + fname + b'"\r\n'
            + b"Content-Type: image/png\r\n\r\n"
            + raw
            + b"\r\n"
        )
    parts.append(b"--" + boundary + b"--\r\n")
    body = b"".join(parts)

    req = urllib.request.Request(
        f"{live_server_url}/api/scan-batch",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary.decode('ascii')}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        batch_res = json.loads(resp.read().decode("utf-8"))
        assert len(batch_res["items"]) == 2
        assert batch_res["items"][0]["filename"] == "clean.png"
        assert batch_res["items"][1]["filename"] == "tilted.png"
        assert batch_res["errors"] == []

