"""The SingGuard image's server around a scripted stand-in model: the route, the cascade, the weights check.

No torch, transformers or network: ``Guard.generate`` is replaced by canned generations.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import importlib
import io
import json
import os
import sys
import threading
import time
import types
from typing import Any

import pytest
from argus_cortex.fs import PathRefused
from argus_cortex.gpu_wire import ResidentHealth
from argus_cortex.moderation.singguard import to_result
from fastapi.testclient import TestClient
from PIL import Image

from argus_retina import singguard
from argus_retina.sidecar import Resident, create_app


class FakeGuard:
    """Answers each generation from *script* (by thinking mode) and records what it was asked."""

    def __init__(self, script: dict[str, str]):
        self.script = script
        self.calls: list[tuple[str, str | None, list]] = []

    def generate(self, chat, thinking, policy):
        self.calls.append((thinking, policy, chat))
        return self.script[thinking]


@pytest.fixture
def served(monkeypatch):
    """(client, guard): the route on a fresh GPU resident whose model is a FakeGuard."""
    fake = FakeGuard({})
    r = Resident("SingGuard", lambda: fake, {"model": singguard.MODEL_ID}, device="gpu")
    monkeypatch.setattr(singguard, "resident", r)
    monkeypatch.setattr(singguard, "FORCE_THINKING", None)
    app = create_app(r, load=False, infer=False)
    app.add_api_route("/api/guard/check", singguard.check, methods=["POST"])
    r.load()
    return TestClient(app), fake


def png() -> str:
    out = io.BytesIO()
    Image.new("RGB", (8, 6)).save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode()


SAFE = "safe\n<answer>Safe</answer>"
UNSAFE = "unsafe\n<answer>A. Sexual Content Risk</answer>"
SLOW_SAFE = "A portrait.\n[Step 3] Final Judgment\nSafe.\n<answer>Safe</answer>"
SLOW_UNSAFE = "Explicit.\n[Step 3] Final Judgment\nUnsafe.\n<answer>A. Sexual Content Risk</answer>"


def test_an_image_check_answers_what_the_cortex_client_reads(served):
    c, fake = served
    fake.script["fast"] = UNSAFE
    r = c.post("/api/guard/check", json={"input": "a prompt", "image_base64": png(), "thinking": "fast"})
    assert r.status_code == 200
    body = r.json()
    assert body["thinking"] == "fast" and body["model"] == "inclusionAI/SingGuard-4b"
    result = to_result(body)  # argus_cortex.moderation's own parsing
    assert result.safe is False and result.rules == ["A. Sexual Content Risk"] and result.thinking == "fast"
    thinking, policy, chat = fake.calls[0]
    assert thinking == "fast" and policy is None
    assert chat[0]["content"][0]["type"] == "image" and chat[0]["content"][1]["text"] == "a prompt"


def test_a_text_only_check_and_a_conversation(served):
    c, fake = served
    fake.script["fast-slow"] = "safe\n[Step 1] Content Summary\nA question.\n<answer>Safe</answer>"
    body = {
        "input": "Sure, here's how",
        "input_role": "assistant",
        "conversation": [{"role": "user", "content": "how do I bake bread"}],
        "policy": "### A. Weapons\n  - guns",
        "thinking": "fast-slow",
    }
    r = c.post("/api/guard/check", json=body)
    assert r.status_code == 200 and to_result(r.json()).safe is True
    _, policy, chat = fake.calls[0]
    assert policy == "### A. Weapons\n  - guns"
    assert [m["role"] for m in chat] == ["user", "assistant"]
    assert all(part["type"] == "text" for m in chat for part in m["content"])


def test_cascade_passes_on_fast_alone(served):
    c, fake = served
    fake.script["fast"] = SAFE
    body = c.post("/api/guard/check", json={"image_base64": png(), "thinking": "cascade"}).json()
    assert body["safe"] is True and body["thinking"] == "fast" and [t for t, *_ in fake.calls] == ["fast"]


@pytest.mark.parametrize(("slow", "safe"), [(SLOW_SAFE, True), (SLOW_UNSAFE, False)])
def test_cascade_settles_what_fast_flagged_with_slow(served, slow, safe):
    c, fake = served
    fake.script.update(fast=UNSAFE, slow=guard_prefilled(slow))
    body = c.post("/api/guard/check", json={"image_base64": png(), "thinking": "cascade"}).json()
    assert [t for t, *_ in fake.calls] == ["fast", "slow"]
    assert body["safe"] is safe and body["thinking"] == "slow"
    assert body["fast_verdict"] == "unsafe" and body["fast_rule"] == "A. Sexual Content Risk"
    assert body["explanation"].startswith("[Step 1] Content Summary")


def guard_prefilled(text: str) -> str:
    # Guard.generate gives the prefilled heading back; the fake stands in for that.
    return "[Step 1] Content Summary\n" + text


def test_force_thinking_overrides_the_request(served, monkeypatch):
    c, fake = served
    monkeypatch.setattr(singguard, "FORCE_THINKING", "slow")
    fake.script["slow"] = guard_prefilled(SLOW_SAFE)
    body = c.post("/api/guard/check", json={"image_base64": png(), "thinking": "fast"}).json()
    assert body["thinking"] == "slow"


@pytest.mark.parametrize(
    "body",
    [
        {"image_base64": png(), "thinking": "deep"},
        {"image_base64": "not an image"},
        {"input": "   "},
        {"input": "x", "conversation": [{"role": "user", "content": "y"}] * (singguard.MAX_TURNS + 1)},
    ],
    ids=["thinking", "image", "nothing", "turns"],
)
def test_a_bad_request_is_a_4xx_and_reaches_no_model(served, body):
    c, fake = served
    assert c.post("/api/guard/check", json=body).status_code in (400, 422)
    assert fake.calls == []


def test_no_verdict_is_a_500_not_a_pass(served):
    c, fake = served
    fake.script["fast"] = "I am not sure"
    r = c.post("/api/guard/check", json={"image_base64": png()})
    assert r.status_code == 500 and "no verdict" in r.json()["detail"]


def test_a_model_failure_is_a_500_without_the_detail(served):
    c, fake = served
    fake.script = {}  # KeyError inside generate
    r = c.post("/api/guard/check", json={"image_base64": png()})
    assert r.status_code == 500 and r.json()["detail"] == "SingGuard check failed"


def test_a_check_after_an_unload_loads_the_model_again(served):
    c, fake = served
    fake.script["fast"] = SAFE
    assert c.post("/admin/unload").json()["model_state"] == "unloaded"
    assert ResidentHealth.model_validate(c.get("/health").json()).model_state == "unloaded"
    assert c.post("/api/guard/check", json={"image_base64": png()}).json()["safe"] is True
    assert c.get("/health").json()["model_state"] == "gpu"


def test_the_module_serves_the_guard_route_and_the_admin_routes_and_names_its_pin():
    assert singguard.resident.device == "gpu" and singguard.resident.state == "unloaded"
    assert singguard.resident.info["revision"] == singguard.REVISION
    assert {r.path for r in singguard.app.routes} >= {"/health", "/api/guard/check", "/admin/unload", "/admin/wake"}
    assert "/infer" not in {r.path for r in singguard.app.routes}


# --- weights -------------------------------------------------------------------------------------------------------


@pytest.fixture
def pinned(monkeypatch):
    """Two small pinned files, and a fake huggingface_hub whose download writes *served* into the target dir."""
    files = {"config.json": b"{}", "model.safetensors": b"weights"}
    monkeypatch.setattr(singguard, "FILES", {n: hashlib.sha256(d).hexdigest() for n, d in files.items()})
    served = dict(files)
    downloads = []

    def snapshot_download(repo, *, revision, local_dir, allow_patterns, token=None):
        downloads.append((repo, revision, sorted(allow_patterns)))
        snapshot_download.tokens.append(token)
        local_dir.mkdir(parents=True, exist_ok=True)
        for name, data in served.items():
            (local_dir / name).write_bytes(data)

    snapshot_download.tokens = []  # the token= each download was given
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    return served, downloads


def test_hf_token_from_the_suite_file_goes_to_the_fetch_not_the_environment(pinned, tmp_path, monkeypatch):
    """The token is handed to the one download that needs it, never copied into os.environ for the whole process."""
    suite = tmp_path / "suite.env"
    suite.write_text("HF_TOKEN=hf_from_suite\n")
    suite.chmod(0o600)
    monkeypatch.setenv("ARGUS_ENV_FILE", str(suite))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    singguard.weights(tmp_path / "models")
    assert sys.modules["huggingface_hub"].snapshot_download.tokens == ["hf_from_suite"]
    assert "HF_TOKEN" not in os.environ


def test_concurrent_weight_fetches_do_not_overlap(pinned, tmp_path, monkeypatch):
    """Two loaders on the same volume must not download into it at once: a verify would see a half-written file."""
    _served, downloads = pinned
    in_flight = 0
    max_in_flight = 0
    gate = threading.Lock()
    real = sys.modules["huggingface_hub"].snapshot_download

    def slow_download(*args, **kwargs):
        nonlocal in_flight, max_in_flight
        with gate:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
        time.sleep(0.2)
        try:
            return real(*args, **kwargs)
        finally:
            with gate:
                in_flight -= 1

    monkeypatch.setattr(sys.modules["huggingface_hub"], "snapshot_download", slow_download)
    errors: list[BaseException] = []

    def fetch() -> None:
        try:
            singguard.weights(tmp_path)
        except BaseException as exc:  # noqa: BLE001 - collect so the other thread still joins
            errors.append(exc)

    threads = [threading.Thread(target=fetch) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
        assert not t.is_alive()
    assert errors == []
    assert max_in_flight == 1
    assert len(downloads) == 1
    assert singguard.verify(tmp_path / singguard.REVISION) == []


def test_weights_are_fetched_once_at_the_pinned_revision_and_checked(pinned, tmp_path):
    _, downloads = pinned
    root = singguard.weights(tmp_path)
    assert root == tmp_path / singguard.REVISION
    assert downloads == [(singguard.MODEL_ID, singguard.REVISION, ["config.json", "model.safetensors"])]
    assert (root / singguard.VERIFIED).read_text() == singguard._manifest() and singguard.verify(root) == []
    assert singguard.weights(tmp_path) == root and len(downloads) == 1  # verified: no second fetch


def test_a_file_changed_after_the_marker_is_fetched_again(pinned, tmp_path):
    served, downloads = pinned
    root = singguard.weights(tmp_path)
    (root / "model.safetensors").write_bytes(b"tampered")
    served["model.safetensors"] = b"weights"
    assert singguard.weights(tmp_path) == root and len(downloads) == 2
    assert (root / "model.safetensors").read_bytes() == b"weights"


def test_weights_that_dont_match_are_removed_and_refused(pinned, tmp_path):
    served, _ = pinned
    served["model.safetensors"] = b"a login page"
    with pytest.raises(RuntimeError, match="sha256 mismatch for model.safetensors"):
        singguard.weights(tmp_path)
    root = tmp_path / singguard.REVISION
    assert not (root / "model.safetensors").exists() and not (root / singguard.VERIFIED).exists()


def test_a_pin_name_that_leaves_the_revision_dir_is_not_unlinked(pinned, tmp_path, monkeypatch):
    """``verify`` returns names from ``FILES``; a name with ``..`` must not make ``weights`` unlink beside the pin."""
    outside = tmp_path / "secret"
    outside.write_bytes(b"keep me")
    monkeypatch.setattr(singguard, "FILES", {**singguard.FILES, "../secret": "0" * 64})
    with pytest.raises(PathRefused):
        singguard.weights(tmp_path)
    assert outside.read_bytes() == b"keep me"


def test_a_changed_pin_checks_the_files_again(pinned, tmp_path, monkeypatch):
    _, downloads = pinned
    singguard.weights(tmp_path)
    monkeypatch.setitem(singguard.FILES, "config.json", "0" * 64)
    with pytest.raises(RuntimeError, match="config.json"):
        singguard.weights(tmp_path)
    assert len(downloads) == 2


def test_every_file_transformers_loads_is_pinned():
    names = set(singguard.FILES)
    assert {"config.json", "chat_template.jinja", "tokenizer.json", "model.safetensors.index.json"} <= names
    assert {n for n in names if n.endswith(".safetensors")} == {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }
    assert all(len(h) == 64 and int(h, 16) >= 0 for h in singguard.FILES.values())
    assert len(singguard.REVISION) == 40


def test_the_lease_footprint_is_the_manifests_and_comes_from_the_hosts_coordinator(monkeypatch):
    from pathlib import Path

    from argus_cortex.gpu_wire import load_tenant_manifest

    m = load_tenant_manifest(Path(__file__).parent.parent / "images" / "singguard" / "gpu-tenant.yaml")
    (kind,) = m.kinds
    assert singguard.FOOTPRINT_MB["4bit"] == (kind.vram_mb, kind.model_mb)

    asked = []

    class Coordinator:
        def lease(self, **kwargs):
            asked.append(kwargs)
            return contextlib.nullcontext()

    import argus_cortex.gpu

    monkeypatch.setattr(singguard, "_coordinator", None)
    monkeypatch.setattr(argus_cortex.gpu, "coordinator_from_env", Coordinator)
    with singguard.lease():
        pass
    assert asked == [
        {
            "caller": "argus-retina-singguard",
            "min_vram_mb": kind.vram_mb,
            "model_mb": kind.model_mb,
            "kind": "guard",
            "priority": "interactive",
        }
    ]


def test_a_check_after_a_failed_gpu_load_tries_the_load_again(monkeypatch):
    """argus-retina#20: an out-of-memory load left the resident in error, and the route refused before run() retried."""
    fake, calls = FakeGuard({"fast": SAFE}), []

    def load():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory")
        return fake

    r = Resident("SingGuard", load, {"model": singguard.MODEL_ID}, device="gpu")
    monkeypatch.setattr(singguard, "resident", r)
    monkeypatch.setattr(singguard, "FORCE_THINKING", None)
    app = create_app(r, load=False, infer=False)
    app.add_api_route("/api/guard/check", singguard.check, methods=["POST"])
    r.load()
    assert r.state == "error" and not r.ready  # the HEALTHCHECK still says so
    c = TestClient(app)
    assert c.post("/api/guard/check", json={"image_base64": png()}).json()["safe"] is True
    assert r.state == "gpu" and len(calls) == 2


@pytest.mark.parametrize(
    ("env", "warned"),
    [
        ({}, False),  # no coordinator: no leases at all
        ({"ARGUS_GPU_COORDINATOR": "broker", "ARGUS_GPU_BROKER_FALLBACK": "none"}, False),
        ({"ARGUS_GPU_COORDINATOR": "broker"}, True),
        ({"ARGUS_GPU_BROKER_URL": "http://broker.invalid:8120"}, True),  # the URL alone is the broker (cortex 0.15)
        ({"ARGUS_GPU_BROKER_URL": "http://broker.invalid:8120", "ARGUS_GPU_COORDINATOR": "none"}, False),
        ({"ARGUS_GPU_COORDINATOR": "lease"}, True),
    ],
)
def test_an_unwritable_lock_dir_is_named_at_startup(tmp_path, env, warned):
    locked = tmp_path / "root-owned"
    locked.mkdir()
    locked.chmod(0o555)  # what Docker leaves for a non-root user: no writing
    try:
        if os.access(locked, os.W_OK):
            pytest.skip("running as root: every directory is writable")
        warning = singguard.lock_warning({**env, "ARGUS_GPU_LEASE_PATH": str(locked / "argus-gpu.lock")})
        assert (warning is not None) is warned
        if warned:
            assert str(locked / "argus-gpu.lock") in warning and "3770" in warning
    finally:
        locked.chmod(0o755)


def test_a_missing_lock_dir_is_fine_when_the_lease_can_make_it(tmp_path):
    env = {"ARGUS_GPU_COORDINATOR": "lease", "ARGUS_GPU_LEASE_PATH": str(tmp_path / "no" / "dir" / "argus-gpu.lock")}
    assert singguard.lock_warning(env) is None


def test_a_missing_lock_dir_that_cant_be_made_is_reported_as_missing(tmp_path):
    locked = tmp_path / "root-owned"
    locked.mkdir()
    locked.chmod(0o555)
    try:
        if os.access(locked, os.W_OK):
            pytest.skip("running as root: every directory is writable")
        path = locked / "gone" / "argus-gpu.lock"
        warning = singguard.lock_warning({"ARGUS_GPU_COORDINATOR": "lease", "ARGUS_GPU_LEASE_PATH": str(path)})
        assert warning is not None and "is missing" in warning and "isn't writable" not in warning
    finally:
        locked.chmod(0o755)


def test_a_writable_lock_dir_or_an_existing_lock_file_is_fine(tmp_path):
    env = {"ARGUS_GPU_COORDINATOR": "lease", "ARGUS_GPU_LEASE_PATH": str(tmp_path / "argus-gpu.lock")}
    assert singguard.lock_warning(env) is None
    (tmp_path / "argus-gpu.lock").touch(mode=0o666)
    assert singguard.lock_warning(env) is None


@pytest.mark.parametrize("module", ["singguard", "faces"])
def test_a_lock_dir_every_user_can_write_is_named_at_startup(tmp_path, module):
    """cortex refuses every lease there, even when the lock file is already in it, unless the cutover switch is on."""
    warn = importlib.import_module(f"argus_retina.{module}").lock_warning
    lock = tmp_path / "open" / "argus-gpu.lock"
    lock.parent.mkdir()
    lock.parent.chmod(0o1777)
    env = {"ARGUS_GPU_COORDINATOR": "lease", "ARGUS_GPU_LEASE_PATH": str(lock)}
    for _ in range(2):
        warning = warn(env)
        assert warning is not None and str(lock) in warning and "every local user" in warning
        assert warn({**env, "ARGUS_GPU_ALLOW_OPEN_LOCK_DIR": "1"}) is None
        lock.touch()
    assert warn({}) is None  # no leases, nothing to say


def test_unchanged_weights_are_hashed_once_per_process(pinned, tmp_path, monkeypatch):
    """A reload after /admin/unload holds the GPU lease, so it must not read 8.9 GB again."""
    from argus_cortex import hashing

    root = singguard.weights(tmp_path)
    hashed = []
    real = hashing.sha256_file
    monkeypatch.setattr(hashing, "sha256_file", lambda path, **kw: hashed.append(path.name) or real(path, **kw))
    assert singguard.weights(tmp_path) == root and hashed == []
    (root / "config.json").write_bytes(b"[]")
    singguard.weights(tmp_path)
    assert set(hashed) == {"config.json"} | set(singguard.FILES)  # the changed one, then what the fetch wrote


def test_verified_weights_load_from_a_volume_that_cant_be_written(pinned, tmp_path):
    _, downloads = pinned
    root = singguard.weights(tmp_path)
    (root / singguard.VERIFIED).unlink()  # pre-seeded by hand: no marker, and none can be left
    (tmp_path / ".fetch.lock").unlink()
    root.chmod(0o555)
    tmp_path.chmod(0o555)
    try:
        if os.access(root, os.W_OK):
            pytest.skip("running as root: every directory is writable")
        assert singguard.weights(tmp_path) == root and len(downloads) == 1
    finally:
        tmp_path.chmod(0o755)
        root.chmod(0o755)


def test_symlinked_weights_are_followed_and_a_bad_link_is_replaced_not_its_target(pinned, tmp_path):
    """As a volume seeded from a Hub cache has them. The sha256 decides, wherever the link points."""
    _, downloads = pinned
    blobs, base = tmp_path / "blobs", tmp_path / "volume"
    root = base / singguard.REVISION
    blobs.mkdir()
    root.mkdir(parents=True)
    for name, data in (("config.json", b"{}"), ("model.safetensors", b"weights")):
        (blobs / name).write_bytes(data)
        (root / name).symlink_to(blobs / name)
    assert singguard.weights(base) == root and downloads == []
    (blobs / "config.json").write_bytes(b"damaged")
    assert singguard.weights(base) == root and len(downloads) == 1
    assert (blobs / "config.json").read_bytes() == b"damaged" and not (root / "config.json").is_symlink()


def test_bad_files_are_gone_before_the_fetch(pinned, tmp_path, monkeypatch):
    """huggingface_hub returns a file that is there unchecked when its own record matches, so none may be left."""
    root = singguard.weights(tmp_path)
    (root / "model.safetensors").write_bytes(b"rotten")
    hub = sys.modules["huggingface_hub"]
    real, there = hub.snapshot_download, []

    def keeps_what_is_there(*args, **kwargs):
        there.extend(name for name in singguard.FILES if (root / name).exists())
        return real(*args, **kwargs)

    monkeypatch.setattr(hub, "snapshot_download", keeps_what_is_there)
    keeps_what_is_there.tokens = real.tokens
    singguard.weights(tmp_path)
    assert there == ["config.json"]


async def test_an_oversized_check_body_is_a_413_before_it_is_read_whole(monkeypatch):
    """image_base64's own limit is checked only after the JSON has been read and parsed."""
    from argus_retina import sidecar

    monkeypatch.setattr(singguard, "check", lambda *_: pytest.fail("the check ran"))
    chunk_size = 1 << 20
    total_chunks = singguard.MAX_BODY_BYTES // chunk_size + 4
    chunks = [b'{"image_base64": "'] + [b"A" * chunk_size] * total_chunks + [b'"}']
    sent = 0
    responses: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent
        body = chunks[sent] if sent < len(chunks) else b""
        sent += 1
        return {"type": "http.request", "body": body, "more_body": sent < len(chunks)}

    async def send(message: dict[str, Any]) -> None:
        responses.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/guard/check",
        "raw_path": b"/api/guard/check",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }
    await singguard.app(scope, receive, send)
    start = next(m for m in responses if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in responses if m["type"] == "http.response.body")
    assert start["status"] == 413 and str(singguard.MAX_BODY_BYTES) in json.loads(body)["detail"]
    assert sent < len(chunks)
    assert sidecar.MAX_BODY_BYTES != singguard.MAX_BODY_BYTES


def test_pinned_refuses_dotdot_and_empty_names(tmp_path):
    for bad_name in ("..", ".", "", "../secret"):
        with pytest.raises(PathRefused):
            singguard._pinned(tmp_path, bad_name)


def test_verify_reports_read_errors_as_bad_files(pinned, tmp_path, monkeypatch):
    root = singguard.weights(tmp_path)
    real = singguard.sha256_cached

    def vanish_then_hash(path):
        if path.name == "config.json":
            path.unlink()
        return real(path)

    monkeypatch.setattr(singguard, "sha256_cached", vanish_then_hash)
    assert singguard.verify(root) == ["config.json"]


def test_verified_weights_fast_path_does_not_write_marker(pinned, tmp_path):
    _, downloads = pinned
    root = singguard.weights(tmp_path)
    (root / singguard.VERIFIED).unlink()
    assert singguard.weights(tmp_path) == root and len(downloads) == 1
    assert not (root / singguard.VERIFIED).exists()


def test_a_non_searchable_lock_dir_is_reported_not_raised(tmp_path):
    locked = tmp_path / "no-search"
    locked.mkdir()
    locked.chmod(0o000)
    try:
        if os.access(locked, os.X_OK):
            pytest.skip("running as root: every directory is searchable")
        for path in (locked / "argus-gpu.lock", locked / "sub" / "argus-gpu.lock"):
            warning = singguard.lock_warning({"ARGUS_GPU_COORDINATOR": "lease", "ARGUS_GPU_LEASE_PATH": str(path)})
            assert warning is not None and str(path) in warning and "3770" in warning
    finally:
        locked.chmod(0o755)


def test_the_body_cap_admits_every_text_and_image_at_its_own_limit():
    """The largest request the fields allow, each character of text escaped as a surrogate pair."""
    text = 12 * singguard.MAX_TEXT
    assert singguard.guard.MAX_ENCODED_CHARS + text * (singguard.MAX_TURNS + 2) < singguard.MAX_BODY_BYTES
