"""The contract every image serves, around a stand-in detector (no model, no network)."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import textwrap
import threading
import time
from unittest.mock import ANY

import cv2
import numpy as np
import pytest
from argus_cortex.gpu_wire import ResidentActionReply, ResidentBusyReply, ResidentHealth
from argus_cortex.moderation.nudenet import NudeNetInfo
from argus_cortex.service import ServiceHealth
from fastapi import HTTPException
from fastapi.testclient import TestClient

import argus_retina
from argus_retina import sidecar
from argus_retina.sidecar import NotReady, Resident, UnreadableImage, create_app, decode_bgr, form_images


def png(gray: bool = False) -> bytes:
    img = np.zeros((8, 6) if gray else (8, 6, 3), np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def fake_loader(calls: list[int]):
    def load():
        def detect_all(images: list[bytes]) -> list[list[dict]]:
            calls.append(len(images))
            out = []
            for n, data in enumerate(images):
                h, w = decode_bgr(data).shape[:2]
                out.append([{"class": "FACE_FEMALE", "score": 0.5 + n / 10, "box": [0, 0, w, h]}])
            return out

        return detect_all

    return load


def client(loader, info=None) -> tuple[TestClient, Resident]:
    r = Resident("NudeNet", loader, info or {"model": "640m.onnx", "resolution": 640})
    return TestClient(create_app(r, load=False)), r


def test_infer_answers_each_image_in_field_order():
    calls: list[int] = []
    c, r = client(fake_loader(calls))
    r.load()
    files = [("f1", ("a.png", png(), "image/png")), ("f2", ("b.png", png(gray=True), "image/png"))]
    body = c.post("/infer", files=files).json()
    assert body["success"] is True and calls == [2]
    assert [p[0]["score"] for p in body["prediction"]] == [0.5, 0.6]
    assert body["prediction"][1][0]["box"] == [0, 0, 6, 8]  # a grayscale frame decodes as three channels


def test_infer_refuses_no_images_and_unreadable_ones():
    c, r = client(fake_loader([]))
    r.load()
    assert c.post("/infer", data={"x": "1"}).status_code == 400
    bad = c.post("/infer", files=[("f1", ("a.png", b"not an image", "image/png"))])
    assert bad.status_code == 422


@pytest.mark.parametrize("data", [b"", png()[:40]], ids=["empty", "truncated"])
def test_an_empty_or_broken_part_is_unreadable_not_a_cv2_error(data):
    with pytest.raises(UnreadableImage):
        decode_bgr(data)


def test_an_empty_part_is_a_422():
    c, r = client(fake_loader([]))
    r.load()
    assert c.post("/infer", files=[("f1", ("a.png", b"", "image/png"))]).status_code == 422


class _Part:
    """Yields *size* bytes in whatever chunks ``read`` is given, and records an unbounded read."""

    def __init__(self, size: int):
        self.size = size
        self.given = 0
        self.unbounded = False

    async def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            self.unbounded = True
            self.given = self.size
            return b"x" * self.size
        if self.given >= self.size:
            return b""
        take = min(n, self.size - self.given)
        self.given += take
        return b"x" * take


class _Form:
    def __init__(self, parts: list[_Part]):
        self._parts = parts

    def multi_items(self):
        return [(f"f{i}", part) for i, part in enumerate(self._parts, start=1)]


async def test_form_images_returns_a_small_part():
    assert await form_images(_Form([_Part(4)])) == [b"xxxx"]


async def test_form_images_stops_reading_a_part_past_thirty_two_mebibytes():
    # Today's form_images calls read() with no size, so this part is buffered whole and accepted.
    part = _Part(40 * 1024 * 1024)
    with pytest.raises(HTTPException) as exc:
        await form_images(_Form([part]))
    assert exc.value.status_code == 413
    assert part.unbounded is False
    assert part.given < 40 * 1024 * 1024


async def test_form_images_refuses_a_thirty_third_file_part():
    parts = [_Part(1) for _ in range(33)]
    with pytest.raises(HTTPException) as exc:
        await form_images(_Form(parts))
    assert exc.value.status_code == 413
    assert "32" in str(exc.value.detail)


def test_a_body_over_the_cap_is_413_before_it_is_parsed(monkeypatch):
    # A text field is never a file part, so form_images' caps don't see it: only the body cap does.
    monkeypatch.setattr(sidecar, "MAX_BODY_BYTES", 4096)
    calls: list[int] = []
    c, r = client(fake_loader(calls))
    r.load()
    files = [("f1", ("a.png", png(), "image/png"))]
    assert c.post("/infer", files=files, data={"x": "a" * 8192}).status_code == 413
    assert calls == []
    assert c.post("/infer", files=files).status_code == 200


def test_opencv_refuses_images_over_the_pixel_budget_before_decoding():
    # OpenCV reads the limit when cv2 is imported, so this runs in a fresh interpreter, importing the sidecar first
    # as every image module does.
    assert os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] == str(sidecar.MAX_PIXELS)
    code = textwrap.dedent(
        """
        from argus_retina.sidecar import UnreadableImage, decode_bgr
        import cv2, numpy as np
        ok, buf = cv2.imencode(".png", np.zeros((40, 40, 3), np.uint8))
        assert decode_bgr(cv2.imencode(".png", np.zeros((20, 20, 3), np.uint8))[1].tobytes()).shape == (20, 20, 3)
        try:
            decode_bgr(buf.tobytes())
        except UnreadableImage as exc:
            print(exc)  # OpenCV's header check, not decode_bgr's fallback ("image over ...")
        """
    )
    env = {**os.environ, "ARGUS_RETINA_MAX_PIXELS": "1000"}
    env.pop("OPENCV_IO_MAX_IMAGE_PIXELS", None)
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "unreadable image (or over 1000 pixels)"


@pytest.mark.parametrize("value", ["0", "-5", str(2**64)])
def test_a_pixel_budget_opencv_cannot_parse_fails_with_a_clear_error(value):
    # OpenCV aborts the whole process (std::stoull) on a negative or overflowing limit; refuse it before cv2 sees it.
    env = {**os.environ, "ARGUS_RETINA_MAX_PIXELS": value}
    code = "import argus_retina.sidecar"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert out.returncode == 1 and "ARGUS_RETINA_MAX_PIXELS must be a positive pixel count" in out.stderr


def test_a_decoded_image_over_the_budget_is_unreadable(monkeypatch):
    # The fallback when cv2 was imported before the sidecar (as here) and so never saw the limit.
    monkeypatch.setattr(sidecar, "MAX_PIXELS", 47)
    with pytest.raises(UnreadableImage, match="over 47 pixels"):
        decode_bgr(png())  # 8 x 6 = 48


@pytest.mark.parametrize("exc", [RuntimeError, ValueError])
def test_a_detector_failure_is_a_500(exc):
    # A ValueError inside the model is the server's fault too: only an unreadable image is a 422.
    def load():
        def detect_all(images):
            raise exc("onnx exploded")

        return detect_all

    c, r = client(load)
    r.load()
    r_ = c.post("/infer", files=[("f1", ("a.png", png(), "image/png"))])
    assert r_.status_code == 500 and "onnx" not in r_.text  # the detail stays in the log


def test_health_is_cortex_resident_health_and_names_the_model(monkeypatch):
    monkeypatch.setenv("ARGUS_RETINA_COMMIT", "abc123")
    c, r = client(fake_loader([]))
    before = c.get("/health").json()
    assert before["model_state"] == "unloaded" and before["idle_s"] is None
    assert c.post("/infer", files=[("f1", ("a.png", png(), "image/png"))]).status_code == 503

    r.load()
    body = c.get("/health").json()
    h = ResidentHealth.model_validate(body)
    assert h.model_state == "cpu" and h.busy is False and h.idle_s is not None
    assert body["commit"] == "abc123" and body["version"] == argus_retina.__version__  # AGPL section 13
    # what argus_cortex's NudeNetClient.info() reads from it
    assert NudeNetInfo(model=body["model"], resolution=body["resolution"]).detector == "640m"


def test_health_is_also_cortex_service_health_and_keeps_every_field_it_had(monkeypatch):
    monkeypatch.setenv("ARGUS_RETINA_COMMIT", "abc123")
    monkeypatch.setenv("ARGUS_PEER", "nudenet")  # compose repeats the container's argus.peer label
    c, r = client(fake_loader([]))
    r.load()
    resp = c.get("/health")
    body = resp.json()
    h = ServiceHealth.model_validate(body)
    assert (h.service, h.version, h.status) == ("argus-retina", argus_retina.__version__, "ok")
    assert (h.build, h.peer, h.wire) == ("abc123", "nudenet", {"resident_version": "1.0"})
    assert h.checks["model"].ok and h.checks["model"].required
    # Everything Resident.health() answered before is still there, unchanged.
    assert {k: body[k] for k in r.health() if k != "idle_s"} == {k: v for k, v in r.health().items() if k != "idle_s"}
    assert set(r.health()) == {
        "resident_version", "model_state", "busy", "idle_s", "queued", "detector", "device", "model", "resolution",
        "version", "commit",
    }  # fmt: skip
    assert resp.headers["cache-control"] == "no-store"


def test_health_answers_200_while_the_model_loads_and_says_degraded():
    # argus-iris's resident adapter and NudeNetClient.info() read the body while the model loads: never a 503.
    c, r = client(fake_loader([]))
    r.state = "loading"
    resp = c.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert (body["status"], body["model_state"]) == ("degraded", "loading")
    assert body["checks"]["model"] == {"ok": False, "detail": "loading", "latency_ms": ANY, "required": True}
    # The check is not cached: status follows the model at once.
    r.state = "unloaded"
    r.load()
    assert c.get("/health").json()["status"] == "ok"
    # ?checks=0 runs none (cortex's cheap probe); model_state still says what the model is doing.
    r.state = "loading"
    shallow = c.get("/health?checks=0")
    assert shallow.status_code == 200 and shallow.json()["checks"] == {} and shallow.json()["model_state"] == "loading"


def test_an_unloaded_gpu_model_is_ok_and_a_failed_one_degraded():
    r = Resident("SingGuard", lambda: object(), {"model": "stand-in"}, device="gpu")
    c = TestClient(create_app(r, load=False, infer=False))
    body = c.get("/health").json()  # unloaded: the next request loads it
    assert (body["status"], body["model_state"]) == ("ok", "unloaded")
    r.state, r.error = "error", "OutOfMemoryError: CUDA out of memory"
    resp = c.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert (body["status"], body["checks"]["model"]["detail"]) == ("degraded", "error")
    assert "out of memory" in body["error"] and ResidentHealth.model_validate(body).model_state == "error"


def test_a_model_that_fails_to_load_says_so():
    def load():
        raise FileNotFoundError("NudeNet model not found: /models/640m.onnx")

    c, r = client(load)
    r.load()
    body = c.get("/health").json()
    assert ResidentHealth.model_validate(body).model_state == "error"
    assert "not found" in body["error"]
    assert c.post("/infer", files=[("f1", ("a.png", png(), "image/png"))]).status_code == 503


def test_busy_while_detecting_and_one_at_a_time():
    started, release = threading.Event(), threading.Event()
    running, entered, overlap, results = [], [], [], []

    def load():
        def detect_all(images):
            running.append(1)
            entered.append(images)
            overlap.append(len(running))  # read in the test thread: a worker's assert would not fail the test
            started.set()
            release.wait(5)
            running.pop()
            return [[] for _ in images]

        return detect_all

    _, r = client(load)
    r.load()

    def detect(images):
        results.append(r.detect(images))

    t = threading.Thread(target=detect, args=([b"x"],))
    t.start()
    assert started.wait(5)
    h = r.health()
    assert h["busy"] is True and h["idle_s"] is None
    t2 = threading.Thread(target=detect, args=([b"y"],))
    t2.start()
    deadline = time.monotonic() + 5
    while r._busy < 2 and time.monotonic() < deadline:  # t2 was accepted and waits for the first call
        time.sleep(0.001)
    time.sleep(0.05)
    assert r._busy == 2 and t2.is_alive() and entered == [[b"x"]]  # waiting, not detecting
    release.set()
    t.join(5)
    t2.join(5)
    assert not t.is_alive() and not t2.is_alive()
    assert entered == [[b"x"], [b"y"]] and max(overlap) == 1 and running == [] and len(results) == 2
    assert r.health()["busy"] is False


def test_the_app_loads_its_model_at_startup():
    loaded = threading.Event()

    def load():
        loaded.set()
        return lambda images: [[] for _ in images]

    r = Resident("NudeNet", load, {"model": "640m.onnx"})
    with TestClient(create_app(r)):
        assert loaded.wait(5)


@pytest.mark.parametrize(
    "module",
    [
        "argus_retina.nudenet",
        "argus_retina.erax",
        "argus_retina.watermark",
        "argus_retina.ocr",
        "argus_retina.synthetic",
        "argus_retina.c2pa",
        "argus_retina.faces",
    ],
)
def test_the_image_modules_import_without_their_detector(module, monkeypatch, tmp_path):
    # nudenet / ultralytics / insightface are only in their images: importing the module must not need them
    import importlib

    mod = importlib.import_module(module)
    assert mod.resident.state == "unloaded"
    if module.endswith(".ocr"):
        monkeypatch.setattr(mod, "DET", tmp_path / "missing.onnx")
    elif module.endswith(".faces"):
        monkeypatch.setattr(mod, "ROOT", tmp_path)
        monkeypatch.setattr(mod, "MIVOLO", tmp_path / "missing.onnx")
    elif module.endswith(".c2pa"):
        try:
            mod.load()
        except ImportError:
            return  # the reader is not installed here; importing the module did not need it
        return
    else:
        monkeypatch.setattr(mod, "MODEL", tmp_path / "missing.onnx")
    with pytest.raises(FileNotFoundError):
        mod.load()


# --- GPU residents: the admin routes ---------------------------------------------------------------------------------


def gpu_client(loader=None, *, released=None):
    r = Resident(
        "Guard",
        loader or (lambda: lambda images: [[] for _ in images]),
        {"model": "m"},
        device="gpu",
        release=(lambda: released.append(1)) if released is not None else None,
        memory=lambda: {"free_vram_mb": 1000.0, "total_mb": 8000.0},
    )
    return TestClient(create_app(r, load=False)), r


def test_a_cpu_image_has_no_admin_routes():
    c, r = client(fake_loader([]))
    r.load()
    assert c.post("/admin/unload").status_code == 404


def test_wake_does_not_retry_a_failed_cpu_load():
    loads: list[int] = []

    def load():
        loads.append(1)
        raise RuntimeError("no model")

    r = Resident("NudeNet", load, {})
    r.load()
    assert r.state == "error" and loads == [1]
    with pytest.raises(NotReady, match="error"):
        r.wake()
    assert loads == [1] and r.state == "error"


def test_unloading_a_cpu_resident_leaves_it_servable():
    # CPU images never unload. Doing it anyway used to drop the model and leave every request 503, because only a
    # GPU resident loads again.
    c, r = client(fake_loader([]))
    r.load()
    assert r.unload() is False
    assert r.state == "cpu" and r._model is not None and r.ready
    assert c.post("/infer", files=[("f1", ("a.png", png(), "image/png"))]).status_code == 200


def test_a_gpu_resident_reports_gpu_and_its_memory():
    c, r = gpu_client()
    r.load()
    h = ResidentHealth.model_validate(c.get("/health").json())
    assert h.model_state == "gpu" and h.on_gpu and h.gpu is not None and h.gpu.total_mb == 8000
    assert c.get("/health").json()["device"] == "gpu"


def test_unload_frees_the_model_and_wake_loads_it_again():
    loads, released = [], []

    def load():
        loads.append(1)
        return lambda images: [[] for _ in images]

    c, r = gpu_client(load, released=released)
    r.load()
    reply = ResidentActionReply.model_validate(c.post("/admin/unload").json())
    assert reply.model_state == "unloaded" and reply.unloaded is True and released == [1]
    again = ResidentActionReply.model_validate(c.post("/admin/unload").json())
    assert again.unloaded is False and released == [1]
    woke = ResidentActionReply.model_validate(c.post("/admin/wake").json())
    assert woke.model_state == "gpu" and woke.unloaded is None and loads == [1, 1]
    assert c.post("/admin/wake").status_code == 200 and loads == [1, 1]  # already loaded: nothing to do


def test_evict_refuses_and_leaves_the_model_loaded():
    # Cortex's evict keeps the model warm on a CPU stage. There is none here, so an evict that unloaded would tell the
    # broker the model is still warm when it is gone.
    released = []
    c, r = gpu_client(released=released)
    r.load()
    resp = c.post("/admin/evict")
    assert resp.status_code == 501 and "/admin/unload" in resp.json()["detail"]
    assert r.state == "gpu" and released == []


def test_a_release_failure_still_leaves_the_model_unloaded(caplog):
    # release runs after the model is dropped (gc, empty_cache). It used to run before the state flipped, so a CUDA
    # error left no model but state "gpu": ready, and every later request 503 until restart.
    def boom():
        raise RuntimeError("empty_cache failed")

    loads = []

    def load():
        loads.append(1)
        return lambda images: [[] for _ in images]

    r = Resident("Guard", load, {"model": "m"}, device="gpu", release=boom)
    r.load()
    with caplog.at_level("ERROR"):
        assert r.unload() is True
    assert r._model is None and r.state == "unloaded" and r.ready
    assert "empty_cache failed" in caplog.text
    assert r.detect([b"x"]) == [[]]
    assert loads == [1, 1] and r.state == "gpu"


def test_an_unloaded_gpu_model_loads_on_the_next_request():
    loads = []

    def load():
        loads.append(1)
        return lambda images: [[{"class": "x", "score": 1.0, "box": [0, 0, 1, 1]}] for _ in images]

    c, r = gpu_client(load)
    r.load()
    r.unload()
    assert c.post("/infer", files=[("f1", ("a.png", png(), "image/png"))]).status_code == 200
    assert loads == [1, 1] and r.state == "gpu"


def test_unload_while_an_infer_holds_the_admission_gate_is_a_409():
    """A call that holds the admission gate has not yet incremented ``_busy``. Unload must still refuse."""
    c, r = gpu_client()
    r.load()
    held, done = threading.Event(), threading.Event()

    def hold() -> None:
        async def inner() -> None:
            await r.admission.acquire()
            try:
                held.set()
                await asyncio.to_thread(done.wait)
            finally:
                r.admission.release()

        asyncio.run(inner())

    t = threading.Thread(target=hold, daemon=True)
    t.start()
    try:
        assert held.wait(5)
        resp = c.post("/admin/unload")
        assert resp.status_code == 409
        busy = ResidentBusyReply.model_validate(resp.json())
        assert busy.active >= 1 and r.state == "gpu"
    finally:
        done.set()
        t.join(5)
    assert c.post("/admin/unload").status_code == 200


def test_unload_while_busy_is_a_409_and_does_nothing():
    started, release = threading.Event(), threading.Event()

    def load():
        def detect_all(images):
            started.set()
            release.wait(5)
            return [[] for _ in images]

        return detect_all

    c, r = gpu_client(load)
    r.load()
    t = threading.Thread(target=r.detect, args=([b"x"],))
    t.start()
    assert started.wait(5)
    try:
        resp = c.post("/admin/unload")
        assert resp.status_code == 409
        busy = ResidentBusyReply.model_validate(resp.json())
        assert busy.active == 1 and r.state == "gpu"
    finally:
        release.set()
        t.join(5)
    assert c.post("/admin/unload").status_code == 200


def test_admin_routes_while_loading_or_failed_are_503():
    gate = threading.Event()

    def slow_load():
        gate.wait(5)
        raise RuntimeError("CUDA out of memory")

    c, r = gpu_client(slow_load)
    t = r.start()
    try:
        while r.state != "loading":
            pass
        assert c.post("/admin/unload").status_code == 503
        assert c.post("/admin/wake").status_code == 503
    finally:
        gate.set()
        t.join(5)
    assert r.state == "error"
    resp = c.post("/admin/wake")  # tries again, and says why it failed
    assert resp.status_code == 503 and "out of memory" in resp.json()["detail"]


def test_admin_routes_are_closed_without_a_token_unless_opened(monkeypatch):
    c, r = gpu_client()
    r.load()
    monkeypatch.delenv("ARGUS_ADMIN_INSECURE")
    for path in ("/admin/unload", "/admin/evict", "/admin/wake"):
        resp = c.post(path)
        assert resp.status_code == 503 and "ARGUS_ADMIN_TOKEN" in resp.json()["detail"]
    assert r.state == "gpu"  # nothing was unloaded
    monkeypatch.setenv("ARGUS_ADMIN_INSECURE", "0")
    assert c.post("/admin/unload").status_code == 503
    monkeypatch.setenv("ARGUS_ADMIN_INSECURE", "1")  # read per request: no restart
    assert c.post("/admin/unload").status_code == 200


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("ARGUS_ADMIN_INSECURE", "true"),  # only exactly 1
        ("UVICORN_HOST", "0.0.0.0"),
        ("UVICORN_HOST", None),  # the images: --host on the command line, so the listen address is taken to be open
        ("ARGUS_PUBLISHED_BIND", "0.0.0.0"),
        ("ARGUS_PUBLISHED_BIND", None),
    ],
)
def test_the_admin_opt_out_counts_on_loopback_only(monkeypatch, caplog, name, value):
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    c, r = gpu_client()
    r.load()
    for path in ("/admin/unload", "/admin/evict", "/admin/wake"):
        assert c.post(path).status_code == 503, path
    assert not sidecar.warn_if_admin_open(r.log) and "ARGUS_ADMIN_INSECURE" not in caplog.text


@pytest.mark.parametrize("argv_host", [["--host", "0.0.0.0"], ["--host=0.0.0.0"]])
def test_the_admin_opt_out_follows_uvicorns_host_flag_not_uvicorn_host(monkeypatch, caplog, argv_host):
    """The images pass ``--host 0.0.0.0``. ``UVICORN_HOST=127.0.0.1`` must not open ``/admin/*`` on that bind."""
    monkeypatch.setattr(sys, "argv", ["uvicorn", "argus_retina.singguard:app", *argv_host, "--port", "8080"])
    c, r = gpu_client()
    r.load()
    for path in ("/admin/unload", "/admin/evict", "/admin/wake"):
        assert c.post(path).status_code == 503, path
    assert not sidecar.warn_if_admin_open(r.log) and "ARGUS_ADMIN_INSECURE" not in caplog.text


@pytest.mark.parametrize(
    "argv_host",
    [
        ["--host", "127.0.0.1", "--host", "0.0.0.0"],
        ["--host=127.0.0.1", "--host=0.0.0.0"],
        ["--host", "127.0.0.1", "--host=0.0.0.0"],
    ],
)
def test_the_admin_opt_out_follows_the_last_host_flag(monkeypatch, caplog, argv_host):
    """uvicorn keeps the last ``--host``. An earlier loopback value must not open ``/admin/*`` on the later bind."""
    monkeypatch.setattr(sys, "argv", ["uvicorn", "argus_retina.singguard:app", *argv_host, "--port", "8080"])
    c, r = gpu_client()
    r.load()
    for path in ("/admin/unload", "/admin/evict", "/admin/wake"):
        assert c.post(path).status_code == 503, path
    assert not sidecar.warn_if_admin_open(r.log) and "ARGUS_ADMIN_INSECURE" not in caplog.text


@pytest.mark.parametrize("argv_host", [["--host"], ["--host", "--port", "8080"], ["--host="]])
def test_an_empty_or_valueless_host_flag_keeps_the_admin_opt_out_closed(monkeypatch, caplog, argv_host):
    """A ``--host`` with no usable value must not fall through to loopback ``UVICORN_HOST``."""
    monkeypatch.setattr(sys, "argv", ["uvicorn", "argus_retina.singguard:app", *argv_host])
    c, r = gpu_client()
    r.load()
    for path in ("/admin/unload", "/admin/evict", "/admin/wake"):
        assert c.post(path).status_code == 503, path
    assert not sidecar.warn_if_admin_open(r.log) and "ARGUS_ADMIN_INSECURE" not in caplog.text


@pytest.mark.parametrize("token", ["", "   "])
def test_a_blank_admin_token_is_no_token(monkeypatch, token):
    monkeypatch.delenv("ARGUS_ADMIN_INSECURE")
    monkeypatch.setenv("ARGUS_ADMIN_TOKEN", token)  # what compose's ${ARGUS_ADMIN_TOKEN:-} passes when unset
    c, r = gpu_client()
    r.load()
    assert c.post("/admin/unload", headers={"Authorization": "Bearer "}).status_code == 503


def test_admin_insecure_does_not_waive_a_token_that_is_set(monkeypatch):
    c, r = gpu_client()
    r.load()
    monkeypatch.setenv("ARGUS_ADMIN_TOKEN", "s3cret")
    assert c.post("/admin/unload").status_code == 401  # ARGUS_ADMIN_INSECURE=1 is set (the fixture)
    assert c.post("/admin/unload", headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_admin_routes_need_the_token_when_one_is_set(monkeypatch):
    c, r = gpu_client()
    r.load()
    monkeypatch.delenv("ARGUS_ADMIN_INSECURE")
    monkeypatch.setenv("ARGUS_ADMIN_TOKEN", "s3cret")
    assert c.post("/admin/unload").status_code == 401
    assert c.post("/admin/unload", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert c.post("/admin/unload", headers={"Authorization": "Bearer s3cret"}).status_code == 200


@pytest.mark.parametrize(
    ("body", "healthy"),
    [
        ({"model_state": "gpu"}, True),
        ({"model_state": "cpu"}, True),
        ({"model_state": "unloaded", "device": "gpu"}, True),  # argus-iris freed it; the next request loads it
        ({"model_state": "unloaded", "device": "cpu"}, False),
        ({"model_state": "loading"}, False),
        ({"model_state": "error"}, False),
        ([], False),
    ],
)
def test_the_healthcheck(body, healthy, monkeypatch):
    import io
    import json

    from argus_retina import healthcheck

    monkeypatch.setattr(healthcheck.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(body).encode()))
    assert healthcheck.main() == (0 if healthy else 1)


# --- GPU leases --------------------------------------------------------------------------------------------------------


class Leases:
    """Records each lease and what was running under it."""

    def __init__(self, refuse: Exception | None = None):
        self.held: list[str] = []
        self.active = 0
        self.refuse = refuse

    def __call__(self):
        from contextlib import contextmanager

        @contextmanager
        def lease():
            if self.refuse is not None:
                raise self.refuse
            self.active += 1
            assert self.active == 1  # never two at once: the lease is taken inside the resident's lock
            try:
                yield
            finally:
                self.active -= 1

        return lease()


def leased_client(leases, loads):
    """A GPU resident under *leases*. *loads* and ``leases.held`` record whether a lease was held at each load and
    each detect."""

    def detect_all(images):
        leases.held.append(leases.active)
        return [[] for _ in images]

    def load():
        loads.append(leases.active)
        return detect_all

    r = Resident("Guard", load, {"model": "m"}, device="gpu", lease=leases)
    return TestClient(create_app(r, load=False)), r


def test_the_startup_load_and_each_request_hold_a_lease_and_wake_does_not():
    leases, loads = Leases(), []
    c, r = leased_client(leases, loads)
    r.load_leased()
    assert loads == [1] and r.state == "gpu"
    files = [("f1", ("a.png", png(), "image/png"))]
    assert c.post("/infer", files=files).status_code == 200 and leases.held == [1]
    r.unload()
    assert c.post("/infer", files=files).status_code == 200  # reloads under the request's lease
    assert loads == [1, 1] and leases.held == [1, 1]
    r.unload()
    assert c.post("/admin/wake").status_code == 200 and loads == [1, 1, 0]  # argus-iris made room: no lease


def test_concurrent_requests_take_one_lease_at_a_time():
    leases, loads = Leases(), []
    _, r = leased_client(leases, loads)
    r.load_leased()
    threads = [threading.Thread(target=r.detect, args=([b"x"],)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert leases.held == [1, 1, 1, 1]  # Leases asserts none overlapped


def test_a_refused_lease_is_a_503_and_leaves_the_model_unloaded():
    leases, loads = Leases(refuse=TimeoutError("broker queue full")), []
    c, r = leased_client(leases, loads)
    r.load_leased()
    assert r.state == "unloaded" and "broker queue full" in r.error and loads == [] and r.ready
    leases.refuse = None
    assert c.post("/admin/wake").status_code == 200  # iris's wake still loads it
    leases.refuse = TimeoutError("broker queue full")
    resp = c.post("/infer", files=[("f1", ("a.png", png(), "image/png"))])
    assert resp.status_code == 503 and "no GPU lease" in resp.json()["detail"]
    assert r.health()["busy"] is False


def test_a_refused_lease_during_a_request_keeps_the_reason():
    # load_leased records a refused lease. A request's lease used to raise NotReady without touching self.error, so
    # /health never said why an on-demand load was being refused.
    leases, loads = Leases(), []
    _, r = leased_client(leases, loads)
    r.load_leased()
    r.unload()
    leases.refuse = TimeoutError("broker queue full")
    with pytest.raises(NotReady, match="broker queue full"):
        r.detect([b"x"])
    assert r.state == "unloaded" and r._model is None and loads == [1]
    assert "broker queue full" in r.error and "broker queue full" in r.health()["error"]
    leases.refuse = None
    assert r.detect([b"x"]) == [[]] and loads == [1, 1] and r.state == "gpu" and r.error == ""

    leases.refuse = TimeoutError("broker queue full")
    with pytest.raises(NotReady, match="broker queue full"):
        r.detect([b"x"])
    assert r.state == "gpu" and r._model is not None and "broker queue full" in r.health()["error"]
    leases.refuse = None
    assert r.detect([b"x"]) == [[]] and r.state == "gpu" and r.error == ""


def test_a_refused_startup_lease_loads_on_the_next_request():
    leases, loads = Leases(refuse=TimeoutError("broker queue full")), []
    c, r = leased_client(leases, loads)
    r.load_leased()
    leases.refuse = None  # argus-iris made room
    assert c.post("/infer", files=[("f1", ("a.png", png(), "image/png"))]).status_code == 200
    assert loads == [1] and r.state == "gpu" and r.error == ""


def test_a_refused_startup_lease_never_marks_a_model_a_request_loaded_as_unloaded():
    """The startup lease is refused after a request had its own lease and loaded the model: /health keeps reporting
    the loaded model (audit pack-argus-retina-57fd785950)."""
    loads: list[int] = []
    r = Resident("Guard", lambda: loads.append(1) or (lambda images: [[] for _ in images]), {}, device="gpu")

    def lease():
        r.load()  # a request's load wins the race while the startup thread waits for its lease
        raise TimeoutError("broker queue full")

    r._lease = lease
    r.load_leased()
    assert loads == [1] and r._model is not None
    assert r.state == "gpu" and r.error == "" and r.health()["model_state"] == "gpu"


def test_a_gpu_load_that_failed_on_demand_tries_again_on_the_next_request():
    calls = []

    def load():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory")
        return lambda images: [[] for _ in images]

    r = Resident("Guard", load, {}, device="gpu")
    r.load()
    assert r.state == "error"
    assert r.detect([b"x"]) == [[]] and r.state == "gpu" and len(calls) == 2


def test_an_error_inside_a_lease_is_not_a_lease_error():
    def load():
        def detect_all(images):
            raise RuntimeError("model blew up")

        return detect_all

    r = Resident("Guard", load, {}, device="gpu", lease=Leases())
    r.load()
    with pytest.raises(RuntimeError, match="model blew up"):
        r.detect([b"x"])


def test_infer_on_a_gpu_resident_that_failed_to_load_tries_again():
    calls = []

    def load():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory")
        return lambda images: [[] for _ in images]

    r = Resident("Guard", load, {}, device="gpu")
    c = TestClient(create_app(r, load=False))
    r.load()
    assert r.state == "error"
    assert c.post("/infer", files=[("f1", ("a.png", png(), "image/png"))]).status_code == 200
    assert r.state == "gpu" and len(calls) == 2


def test_infer_on_a_cpu_resident_that_failed_to_load_stays_a_503():
    r = Resident("NudeNet", lambda: (_ for _ in ()).throw(RuntimeError("weights missing")), {})
    c = TestClient(create_app(r, load=False))
    r.load()
    assert c.post("/infer", files=[("f1", ("a.png", png(), "image/png"))]).status_code == 503


# ── argus-iris registration (argus-cortex 0.15) ─────────────────────────────────────────────────────────────────────


@pytest.fixture
def broker(monkeypatch):
    """An in-memory broker the GPU coordinator talks to; the requests it saw."""
    httpx = pytest.importorskip("httpx")
    from argus_cortex import gpu

    seen: list = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200 if request.method == "POST" else 204, json={})

    def coordinator():
        built = gpu.coordinator_from_env()
        if built.name == "broker":
            built._async_transport = httpx.MockTransport(handler)
        return built

    for name in ("ARGUS_GPU_COORDINATOR", "ARGUS_GPU_TENANT", "ARGUS_GPU_BROKER_URL"):
        monkeypatch.delenv(name, raising=False)
    manifest = os.path.join(os.path.dirname(__file__), "..", "images", "singguard", "gpu-tenant.yaml")
    monkeypatch.setenv("ARGUS_GPU_TENANT_MANIFEST", manifest)
    return seen, coordinator


def _gpu_app(coordinator) -> TestClient:
    r = Resident("SingGuard", lambda: object(), {"model": "stand-in"}, device="gpu")
    return TestClient(create_app(r, load=False, infer=False, coordinator=coordinator))


def test_a_gpu_image_registers_at_startup_and_signs_off(broker, monkeypatch):
    seen, coordinator = broker
    monkeypatch.setenv("ARGUS_GPU_BROKER_URL", "https://broker.invalid:8120")  # cortex: no token over plain http
    monkeypatch.setenv("ARGUS_GPU_BROKER_TOKEN", "caller-secret")
    monkeypatch.setenv("ARGUS_ADMIN_TOKEN", "admin-secret")
    with _gpu_app(coordinator):
        end = time.monotonic() + 5
        while not seen and time.monotonic() < end:
            time.sleep(0.01)
        assert seen, "no registration at startup"
        post = seen[0]
        assert (post.method, post.url.path) == ("POST", "/tenants")
        assert post.headers["authorization"] == "Bearer caller-secret"
        assert post.headers["x-argus-admin-token"] == "admin-secret"  # the resident has admin_auth
        assert b'"argus-retina-singguard"' in post.content
    assert (seen[-1].method, seen[-1].url.path) == ("DELETE", "/tenants/argus-retina-singguard")


def test_without_a_broker_url_nothing_registers(broker):
    seen, coordinator = broker
    with _gpu_app(coordinator) as c:
        assert c.get("/health").status_code == 200
        time.sleep(0.05)
    assert seen == []


def test_a_coordinator_that_cannot_be_built_does_not_stop_the_server():
    def broken():
        raise ValueError("ARGUS_GPU_COORDINATOR='nonsense'")

    with _gpu_app(broken) as c:
        assert c.get("/health").status_code == 200


# --- X-Argus-Priority: waiting calls are served by class, in arrival order within one --------------------------------


def _held_resident():
    """A loaded resident whose first call blocks until released, recording the order calls run in."""
    order: list[bytes] = []
    started, release = threading.Event(), threading.Event()

    def load():
        def detect_all(images):
            order.append(images[0])
            if images[0] == b"first":
                started.set()
                release.wait(5)
            return [[] for _ in images]

        return detect_all

    _, r = client(load)
    r.load()
    return r, order, started, release


def _queue(r: Resident, label: bytes, priority: str) -> threading.Thread:
    """Start a call and wait until it is queued behind the running one."""
    before = sum(r._lock.waiting().values())
    t = threading.Thread(target=r.detect, args=([label], priority))
    t.start()
    deadline = time.monotonic() + 5
    while sum(r._lock.waiting().values()) == before and time.monotonic() < deadline:
        time.sleep(0.001)
    return t


def test_an_interactive_call_overtakes_queued_batch_calls_and_each_class_keeps_arrival_order():
    r, order, started, release = _held_resident()
    first = threading.Thread(target=r.detect, args=([b"first"], "batch"))
    first.start()
    assert started.wait(5)
    waiting = [
        _queue(r, b"b1", "batch"),
        _queue(r, b"b2", "batch"),
        _queue(r, b"bg", "background"),
        _queue(r, b"i1", "interactive"),
        _queue(r, b"i2", "interactive"),
        _queue(r, b"rt", "realtime"),
    ]
    assert r.health()["queued"] == {"realtime": 1, "interactive": 2, "batch": 2, "background": 1}
    assert order == [b"first"]  # the running call is never pre-empted
    release.set()
    for t in [first, *waiting]:
        t.join(5)
        assert not t.is_alive()
    assert order == [b"first", b"rt", b"i1", b"i2", b"b1", b"b2", b"bg"]
    assert r.health()["queued"] == {"realtime": 0, "interactive": 0, "batch": 0, "background": 0}


def test_a_resident_refuses_an_unknown_priority_class():
    _, r = client(fake_loader([]))
    r.load()
    with pytest.raises(ValueError):
        r.detect([png()], "urgent")


def test_a_waiter_that_gives_up_leaves_the_queue_and_the_next_one_runs():
    lock = sidecar.PriorityLock()
    assert lock.acquire("batch")
    assert lock.acquire("interactive", blocking=False) is False  # held: unload and wake see Busy
    got: list[str] = []

    def wait(priority: str) -> None:
        lock.acquire(priority)
        got.append(priority)
        lock.release()

    t = threading.Thread(target=wait, args=("batch",))
    t.start()
    while lock.waiting()["batch"] == 0:
        time.sleep(0.001)
    assert lock.acquire("realtime", blocking=False) is False  # someone waits: no barging in
    lock.release()
    t.join(5)
    assert got == ["batch"] and lock.waiting()["batch"] == 0
    with pytest.raises(RuntimeError):
        lock.release()


@pytest.mark.parametrize(("header", "expected"), [(None, "interactive"), ("", "interactive"), (" Batch ", "batch")])
def test_infer_reads_the_priority_header(header, expected, monkeypatch):
    c, r = client(fake_loader([]))
    r.load()
    seen: list[str] = []
    real = r.detect
    monkeypatch.setattr(r, "detect", lambda images, priority: seen.append(priority) or real(images, priority))
    headers = {} if header is None else {sidecar.PRIORITY_HEADER: header}
    resp = c.post("/infer", files=[("f1", ("a.png", png(), "image/png"))], headers=headers)
    assert resp.status_code == 200 and seen == [expected]


def test_infer_refuses_an_unknown_priority_with_a_400():
    calls: list[int] = []
    c, r = client(fake_loader(calls))
    r.load()
    resp = c.post("/infer", files=[("f1", ("a.png", png(), "image/png"))], headers={sidecar.PRIORITY_HEADER: "urgent"})
    assert resp.status_code == 400 and "interactive" in resp.json()["detail"] and calls == []


@pytest.mark.parametrize("port", ["", "0", "65536", "80/x", "1@evil", "８０"])
def test_the_healthcheck_takes_only_a_port_number_from_the_environment(port, monkeypatch):
    from argus_retina import healthcheck

    opened: list[object] = []  # recorded, not raised: a broad except in main() could swallow a raise

    def urlopen(*a, **k):
        opened.append(a)
        raise OSError("unreachable")

    monkeypatch.setenv("PORT", port)
    monkeypatch.setattr(healthcheck.urllib.request, "urlopen", urlopen)
    assert healthcheck.main() == 1
    assert opened == []  # "８０" too: fullwidth digits pass str.isdigit and int(), but not str.isascii


# --- /infer takes its place in line before a worker thread -----------------------------------------------------------


def test_the_async_gate_serves_by_class_then_arrival_and_drops_a_cancelled_waiter():
    async def scenario() -> list[str]:
        gate, got = sidecar.AsyncPriorityGate(), []
        await gate.acquire("batch")

        async def wait(label: str, priority: str) -> None:
            await gate.acquire(priority)
            got.append(label)
            gate.release()

        tasks = [asyncio.create_task(wait(label, p)) for label, p in [("b1", "batch"), ("i1", "interactive")]]
        cancelled = asyncio.create_task(wait("gone", "realtime"))
        tasks.append(asyncio.create_task(wait("b2", "batch")))
        await asyncio.sleep(0)
        assert gate.waiting() == {"realtime": 1, "interactive": 1, "batch": 2, "background": 0}
        cancelled.cancel()
        await asyncio.sleep(0)
        assert gate.waiting()["realtime"] == 0
        gate.release()
        await asyncio.gather(*tasks)
        with pytest.raises(RuntimeError):
            gate.release()
        return got

    assert asyncio.run(scenario()) == ["i1", "b1", "b2"]


def test_an_interactive_infer_overtakes_batch_calls_that_outnumber_the_worker_threads():
    """Queued /infer calls used to wait for the lock inside a worker thread, handed out first come, first served: with
    every thread taken by a waiting batch call, an interactive one waited behind them (release review of v0.4.0)."""
    order: list[bytes] = []
    release = threading.Event()

    def load():
        def detect_all(images):
            order.append(images[0])
            if images[0] == b"first":
                release.wait(5)
            return [[] for _ in images]

        return detect_all

    r = Resident("NudeNet", load, {"model": "m"})
    r.load()
    app = create_app(r, load=False)

    async def scenario() -> None:
        import anyio.to_thread
        import httpx

        anyio.to_thread.current_default_thread_limiter().total_tokens = 2  # this loop's threadpool: two threads
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://retina") as c:

            def post(label: bytes, priority: str):
                files = [("f1", ("a.png", label, "image/png"))]
                return asyncio.create_task(c.post("/infer", files=files, headers={sidecar.PRIORITY_HEADER: priority}))

            async def until(cond) -> None:
                for _ in range(500):
                    if cond():
                        return
                    await asyncio.sleep(0.01)
                raise AssertionError("timed out")

            calls = [post(b"first", "batch")]
            await until(lambda: order == [b"first"])
            calls += [post(b"b%d" % i, "batch") for i in range(4)]
            await until(lambda: r.health()["queued"]["batch"] == 4)
            calls.append(post(b"interactive", "interactive"))
            await until(lambda: r.health()["queued"]["interactive"] == 1)
            release.set()
            assert all(resp.status_code == 200 for resp in await asyncio.gather(*calls))

    asyncio.run(scenario())
    assert order == [b"first", b"interactive", b"b0", b"b1", b"b2", b"b3"]


def test_a_refused_startup_lease_keeps_the_reason_a_request_s_load_failed():
    r = Resident("Guard", lambda: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")), {}, device="gpu")

    def lease():
        r.load()  # a request's own load fails while the startup thread waits for its lease
        raise TimeoutError("broker queue full")

    r._lease = lease
    r.load_leased()
    assert r.state == "error" and "CUDA out of memory" in r.error


def test_a_waiter_cancelled_after_a_release_skipped_its_turn_still_raises_cancelled_error():
    """A cancel cancels the waiter's turn at once; a release() before the waiter resumes pops that turn and skips it.
    The waiter's cleanup then removed an entry no longer in the heap: ValueError in place of CancelledError."""

    async def scenario() -> None:
        gate = sidecar.AsyncPriorityGate()
        await gate.acquire()
        waiter = asyncio.create_task(gate.acquire())
        await asyncio.sleep(0)
        assert gate.waiting()["interactive"] == 1
        waiter.cancel()
        gate.release()  # before the waiter runs again
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert gate.waiting()["interactive"] == 0
        await asyncio.wait_for(gate.acquire(), 1)  # the gate was freed, not left held
        gate.release()

    asyncio.run(scenario())


def test_a_refused_lease_keeps_the_reason_a_load_failed():
    leases = Leases()
    r = Resident(
        "Guard", lambda: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")), {}, device="gpu", lease=leases
    )
    r.load_leased()
    assert r.state == "error" and "CUDA out of memory" in r.error
    leases.refuse = TimeoutError("broker queue full")
    with pytest.raises(NotReady, match="broker queue full"):
        r.detect([b"x"])
    assert r.state == "error" and "CUDA out of memory" in r.error  # the refusal is not why the model is missing
    assert "CUDA out of memory" in r.health()["error"]


def test_unloading_a_model_that_failed_to_load_keeps_the_failure():
    c, r = gpu_client(lambda: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")))
    r.load()
    assert r.state == "error"
    body = c.post("/admin/unload").json()
    assert body["unloaded"] is False and body["model_state"] == "error"
    assert "CUDA out of memory" in r.error and not r.ready
    assert c.get("/health").json()["status"] == "degraded"


def test_an_open_admin_switch_is_logged_at_startup(caplog, monkeypatch):
    _, r = gpu_client()  # the fixture sets ARGUS_ADMIN_INSECURE=1 with no token
    with caplog.at_level("WARNING"), TestClient(create_app(r, load=False)):
        pass
    assert "ARGUS_ADMIN_INSECURE" in caplog.text
    caplog.clear()
    monkeypatch.setenv("ARGUS_ADMIN_TOKEN", "s3cret")  # a token is required anyway: nothing is open
    with caplog.at_level("WARNING"), TestClient(create_app(r, load=False)):
        pass
    assert "ARGUS_ADMIN_INSECURE" not in caplog.text
    monkeypatch.delenv("ARGUS_ADMIN_TOKEN")
    cpu = Resident("NudeNet", lambda: lambda images: [[] for _ in images], {})
    with caplog.at_level("WARNING"), TestClient(create_app(cpu, load=False)):
        pass
    assert "ARGUS_ADMIN_INSECURE" not in caplog.text  # a CPU image serves no admin routes
