"""What each image declares: its tenant manifest, the YOLO detections, and the Dockerfiles' pins."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from argus_cortex.gpu_wire import load_tenant_manifest

from argus_retina import declared
from argus_retina.yolo import boxes

ROOT = Path(__file__).parent.parent
IMAGES = ["nudenet", "erax", "watermark", "ocr", "synthetic", "c2pa"]
ALL_IMAGES = [*IMAGES, "singguard", "faces"]
NUDENET_640M_SHA256 = "04fe3d77980780c1f8297dc6d7f942fd5b3abe6942a188f742a85241e4f634eb"


@pytest.mark.parametrize("image", IMAGES)
def test_each_image_has_a_valid_cpu_only_tenant_manifest(image):
    m = load_tenant_manifest(ROOT / "images" / image / "gpu-tenant.yaml")
    assert m.tenant == f"argus-retina-{image}" and m.repo == "smk762/argus-retina"
    assert holds_no_vram(m)  # CPU images hold no VRAM


def holds_no_vram(manifest) -> bool:
    """Whether a manifest declares work, and none of it holds VRAM. One with no kinds declares nothing to check."""
    return bool(manifest.kinds) and manifest.residents == () and all(k.vram_mb == 0 for k in manifest.kinds)


def test_a_manifest_with_no_kinds_is_not_a_cpu_only_one():
    assert not holds_no_vram(SimpleNamespace(residents=(), kinds=()))
    assert holds_no_vram(SimpleNamespace(residents=(), kinds=(SimpleNamespace(vram_mb=0),)))


def instructions(dockerfile: str) -> list[str]:
    """The final stage's instructions, one per line.

    Comment and empty lines are dropped first, as Docker does (inside a continuation too), then continuations are
    joined, so a commented-out line never counts. Only the last ``FROM`` stage is the runtime image: a ``USER`` or ``CMD`` in an earlier stage is not.
    """
    text = "\n".join(ln for ln in dockerfile.splitlines() if ln.strip() and not ln.lstrip().startswith("#"))
    text = re.sub(r"\\[ \t]*\n", " ", text)
    stage: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if re.match(r"FROM\b", line, re.IGNORECASE):
            stage = [line]
        else:
            stage.append(line)
    return stage


def has(dockerfile: str, pattern: str) -> bool:
    """Whether a whole instruction matches *pattern* (anchored at both ends; the keyword in any case)."""
    return any(re.fullmatch(pattern, line, re.IGNORECASE) for line in instructions(dockerfile))


def last_is(dockerfile: str, keyword: str, pattern: str) -> bool:
    """Whether the last *keyword* instruction matches *pattern* as a whole: for USER and CMD, the one that runs."""
    found = [ln for ln in instructions(dockerfile) if re.match(rf"{keyword}\b", ln, re.IGNORECASE)]
    return bool(found) and re.fullmatch(pattern, found[-1], re.IGNORECASE) is not None


def test_only_the_last_user_and_cmd_count():
    text = 'FROM x\nUSER retina\nCMD ["a:app"]\nUSER root\nCMD ["b:app"]\n'
    assert not last_is(text, "USER", r"USER\s+retina") and last_is(text, "USER", r"USER\s+root")
    assert not last_is(text, "CMD", r'CMD\s+\["a:app"\]') and last_is(text, "CMD", r'CMD\s+\["b:app"\]')
    assert not last_is("FROM x\n", "USER", r"USER\s+retina")


def test_a_blank_line_inside_a_continuation_does_not_end_the_instruction():
    assert instructions("FROM x\nRUN a \\\n\n    && b\n")[1:] == ["RUN a      && b"]


def env_sets(dockerfile: str, name: str, value: str) -> bool:
    """Whether an ENV instruction sets *name* to exactly *value* (``NAME=value``, the form these images use)."""
    return has(dockerfile, rf"ENV\s+(.*\s)?{name}={re.escape(value)}(\s.*)?")


def dockerignore_entries() -> list[str]:
    lines = (ln.strip() for ln in (ROOT / ".dockerignore").read_text().splitlines())
    return [ln for ln in lines if ln and not ln.startswith("#")]


def test_the_dockerfile_checks_ignore_comments_and_match_whole_instructions():
    text = "FROM x\n# USER retina\n#VOLUME /models/insightface\nUSER retina-root\nENV A=1 \\\n    HOME=/tmp/x\n"
    assert not has(text, r"USER\s+retina") and not has(text, r"VOLUME\s+/models/insightface")
    # A Dockerfile's text is compared; no file under /tmp is opened.
    # nosemgrep: predictable-tmp
    assert not env_sets(text, "HOME", "/tmp") and env_sets(text, "HOME", "/tmp/x") and env_sets(text, "A", "1")
    assert not env_sets("ENV CUDA_VISIBLE_DEVICES=0", "CUDA_VISIBLE_DEVICES", "")
    assert env_sets("ENV A=1 \\\n    CUDA_VISIBLE_DEVICES= \\\n    B=2", "CUDA_VISIBLE_DEVICES", "")


def test_user_cmd_and_env_come_from_the_final_stage_only():
    text = (
        "FROM build\n"
        "USER retina\n"
        "ENV CUDA_VISIBLE_DEVICES=\n"
        'CMD ["python", "-m", "uvicorn", "argus_retina.ocr:app"]\n'
        "FROM runtime\n"
        "USER root\n"
    )
    assert not has(text, r"USER\s+retina")
    assert not env_sets(text, "CUDA_VISIBLE_DEVICES", "")
    assert not has(text, r'CMD\s+\[.*"argus_retina\.ocr:app".*\]')


@pytest.mark.parametrize("image", IMAGES)
def test_each_dockerfile_runs_its_module_on_the_cpu(image):
    text = (ROOT / "images" / image / "Dockerfile").read_text()
    assert last_is(text, "CMD", rf"CMD\s+\[.*\"argus_retina\.{image}:app\".*\]")
    assert env_sets(text, "CUDA_VISIBLE_DEVICES", "")
    assert env_sets(text, "ARGUS_RETINA_COMMIT", "${COMMIT}")  # /health names the source (AGPL section 13)
    assert last_is(text, "USER", r"USER\s+retina")


def assignment(text: str, pattern: str) -> str | None:
    """The first capturing group of a non-comment line that is exactly *pattern*, or None.

    A comment, or a longer token that merely starts with the pin, is not the assignment.
    """
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = re.fullmatch(pattern, stripped)
        if match:
            return match.group(1)
    return None


MAKE_ASSIGN = r"\s*(?::{1,3}=|\?=|=)\s*"


def test_the_makefile_pin_is_read_whatever_its_assignment_operator():
    for line in ("X:=ab", "X := ab", "X ?= ab", "X = ab", "X  ::=  ab"):
        assert assignment(line, rf"X{MAKE_ASSIGN}(ab)") == "ab", line
    assert assignment("X += ab", rf"X{MAKE_ASSIGN}(ab)") is None


def test_nudenet_weights_are_pinned_the_same_in_the_dockerfile_and_makefile():
    docker = (ROOT / "images" / "nudenet" / "Dockerfile").read_text()
    make = (ROOT / "Makefile").read_text()
    pin = r"([0-9a-f]{64})"
    assert assignment(docker, rf"ARG NUDENET_640M_SHA256={pin}") == NUDENET_640M_SHA256
    assert assignment(make, rf"NUDENET_640M_SHA256{MAKE_ASSIGN}{pin}") == NUDENET_640M_SHA256


def test_a_pin_in_a_comment_or_a_longer_token_is_not_that_assignment():
    digest = NUDENET_640M_SHA256
    commented = f"# ARG NUDENET_640M_SHA256={digest}\nARG NUDENET_640M_SHA256={'ab' * 32}\n"
    assert assignment(commented, r"ARG NUDENET_640M_SHA256=([0-9a-f]{64})") == "ab" * 32
    prefixed = f"ARG NUDENET_640M_SHA256={digest}ff\n"
    assert assignment(prefixed, r"ARG NUDENET_640M_SHA256=([0-9a-f]{64})") is None
    # What the old substring check accepted, and this one does not.
    assert f"NUDENET_640M_SHA256={digest}" in commented and f"NUDENET_640M_SHA256={digest}" in prefixed


def test_erax_weights_are_pinned_to_a_hub_commit_and_checksum():
    text = (ROOT / "images" / "erax" / "Dockerfile").read_text()
    assert re.search(r"EraX-NSFW-V1\.0/resolve/[0-9a-f]{40}/erax_nsfw_yolo11s\.pt", text)
    assert re.search(r"ERAX_SHA256=[0-9a-f]{64}", text)


_WEIGHT_FETCH = re.compile(
    r"curl|wget|weights|\.(pt|pth|safetensors|onnx|bin|ckpt)\b|hf_hub_download|huggingface|/resolve/"
    r"|urlretrieve|urlopen|git\s+(clone|lfs)|^ADD\s.*https?://",
    re.IGNORECASE | re.MULTILINE,
)


def fetched_weights(dockerfile: str) -> list[str]:
    """The instructions that look like they fetch or copy in weights.

    Comment lines are dropped first, as Docker does (a comment ending in a backslash continues nothing), then
    continuations are joined, so every line of a multi-line RUN is seen whatever its indentation; every instruction is
    checked, in any case, except ENV and LABEL, which only name the mount point.
    """
    text = "\n".join(ln for ln in dockerfile.splitlines() if not ln.lstrip().startswith("#"))
    text = re.sub(r"\\[ \t]*\n", " ", text)
    hits = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.split(maxsplit=1)[0].upper() in ("ENV", "LABEL"):
            continue
        if _WEIGHT_FETCH.search(line):
            hits.append(line)
    return hits


@pytest.mark.parametrize(
    "step",
    [
        "RUN pip install x \\\n      python -c 'from huggingface_hub import hf_hub_download; hf_hub_download(\"a\")'",
        "RUN true \\\n        curl -L https://example.com/w -o /models/w",
        "RUN true \\\n\t&& wget https://example.com/w",
        "run curl -L https://example.com/w -o /models/w",
        "add https://example.com/yolo11x.pt /models/watermark.pt",
        "  RUN wget https://example.com/w",
        "COPY images/watermark/weights/ /models/",
        "# fetch the model \\\nRUN curl -L https://example.com/w -o /models/w",
        "ADD https://example.com/model.safetensors /models/",
        'RUN python -c \'import urllib.request as u; u.urlretrieve("https://example.com/m", "/models/m")\'',
    ],
)
def test_the_weights_guard_sees_every_layout_of_a_download(step):
    assert fetched_weights(f"FROM python:3.13-slim\n{step}\nENV WATERMARK_MODEL=/models/watermark.pt\n")


def test_an_add_of_a_remote_weight_is_flagged_on_a_later_line():
    # `^` without MULTILINE matches only the start of the whole text, so this ADD would be missed.
    text = "FROM python:3.12-slim\nADD https://example.com/model.pt /models/model.pt\n"
    assert _WEIGHT_FETCH.search(text)
    assert fetched_weights(text) == ["ADD https://example.com/model.pt /models/model.pt"]


def test_the_watermark_image_bakes_in_no_weights():
    # fancyfeast's YOLO11x has no stated licence: it is mounted at runtime, never redistributed (argus-cortex#88)
    text = (ROOT / "images" / "watermark" / "Dockerfile").read_text()
    assert fetched_weights(text) == []
    assert declared.WATERMARK_MODEL.default == "/models/watermark.pt"  # where compose mounts it
    assert "images/watermark/weights" in dockerignore_entries()


@pytest.mark.parametrize("module", ["nudenet", "erax", "watermark"])
def test_agpl_imports_are_marked_as_served_over_http_from_an_agpl_repo(module):
    # The suite rule agpl-import flags in-process nudenet/ultralytics. Here that is the point: each image serves its
    # detector over HTTP, and the whole repo is AGPL (cortex#88), so callers stay MIT. Keep the licence and markers.
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert 'license = "AGPL-3.0-only"' in pyproject  # copier update resets it to MIT: reject that hunk
    lines = (ROOT / "src" / "argus_retina" / f"{module}.py").read_text().splitlines()
    imports = [ln for ln in lines if re.match(r"\s*(from|import) (nudenet|ultralytics)\b", ln)]
    assert imports and all("# nosemgrep: agpl-import - " in ln for ln in imports)


def pypi_mentions(workflow: str) -> list[str]:
    """The lines of a workflow, its comments dropped, that publish to PyPI (an action, an index URL or a command)."""
    text = yaml.safe_dump(yaml.safe_load(workflow), width=10**6)
    return [
        ln.strip()
        for ln in text.splitlines()
        if re.search(r"pypi|\b(uv|hatch|flit|poetry) publish|\btwine\b", ln, re.I)
    ]


def test_nothing_copier_update_brings_back_is_here():
    """The template is MIT, releases to PyPI and has one root Dockerfile: CLAUDE.md says to reject those hunks."""
    licence = (ROOT / "LICENSE").read_text()
    assert licence.split("\n", 1)[0].strip() == "GNU AFFERO GENERAL PUBLIC LICENSE" and "MIT License" not in licence
    assert not (ROOT / "Dockerfile").exists()
    workflows = [p for p in (ROOT / ".github" / "workflows").iterdir() if p.suffix in (".yml", ".yaml")]
    assert workflows
    assert {p.name: found for p in workflows if (found := pypi_mentions(p.read_text()))} == {}


@pytest.mark.parametrize(
    "step", ["uses: pypa/gh-action-pypi-publish@release/v1", "run: uv publish", "run: twine upload dist/*"]
)
def test_a_pypi_publish_step_is_seen_and_a_comment_is_not(step):
    assert pypi_mentions(f"jobs: {{a: {{steps: [{{{step}}}]}}}}")
    assert not pypi_mentions("# Nothing goes to PyPI\njobs: {a: {steps: [{run: make}]}}")


def test_the_watermark_weights_for_a_local_mount_are_pinned_to_a_space_commit_and_checksum():
    make = (ROOT / "Makefile").read_text()
    assert re.search(r"joycaption-watermark-detection/resolve/[0-9a-f]{40}/yolo11x-train28-best\.pt", make)
    assert re.search(r"WATERMARK_SHA256 := [0-9a-f]{64}", make)


def test_synthetic_weights_are_pinned_to_the_same_hub_commit_and_checksum_as_the_module():
    from argus_retina.synthetic import REVISION, SHA256

    text = (ROOT / "images" / "synthetic" / "Dockerfile").read_text()
    assert f"commfor-model-384/resolve/{REVISION}/model.safetensors" in text
    assert f"SYNTHETIC_SHA256={SHA256}" in text
    assert "sha256sum -c -" in text


def test_the_c2pa_image_bakes_in_no_weights_and_pins_the_reader():
    text = (ROOT / "images" / "c2pa" / "Dockerfile").read_text()
    assert fetched_weights(text) == []
    pin = "c2pa-python==0.39.0"
    assert pin in (ROOT / "images" / "c2pa" / "requirements.txt").read_text()
    assert pin in (ROOT / "pyproject.toml").read_text()


def test_ocr_models_are_pinned_to_a_release_and_checksums():
    text = (ROOT / "images" / "ocr" / "Dockerfile").read_text()
    assert "RapidOCR/resolve/v3.10.0/onnx" in text
    for name in ("DET", "REC", "CLS"):
        assert re.search(rf"OCR_{name}_SHA256=[0-9a-f]{{64}}", text)
    assert "sha256sum -c -" in text


class _T:
    """A tensor stand-in: indexable, with tolist()."""

    def __init__(self, v):
        self.v = v

    def __getitem__(self, i):
        return _T(self.v[i]) if isinstance(self.v[i], list) else self.v[i]

    def tolist(self):
        return self.v


def test_yolo_detections_are_nudenet_shaped():
    box = SimpleNamespace(xyxy=_T([[10.6, 20.2, 50.9, 80.0]]), cls=_T([2]), conf=_T([0.875]))
    results = [
        SimpleNamespace(names={2: "nipple"}, boxes=[box]),
        SimpleNamespace(names={}, boxes=None),
    ]
    assert boxes(results) == [{"class": "nipple", "score": 0.875, "box": [10, 20, 40, 59]}]


def test_singguard_is_a_gpu_tenant_with_an_unload_and_wake_resident():
    m = load_tenant_manifest(ROOT / "images" / "singguard" / "gpu-tenant.yaml")
    assert m.tenant == "argus-retina-singguard" and m.repo == "smk762/argus-retina"
    (kind,) = m.kinds
    (res,) = m.residents
    assert kind.kind == "guard" and kind.vram_mb > 0 and kind.model_mb == res.vram_mb
    assert res.adapter == "argus-http" and res.admin_auth
    assert (res.health_path, res.unload_path, res.warm_path) == ("/health", "/admin/unload", "/admin/wake")
    assert res.evict_path is None  # no CPU stage: argus-iris unloads instead
    # The broker places a registered resident by its container (compose.yaml's service), never a host it names.
    assert (res.container, res.base_url) == ("singguard", None)


def test_faces_is_an_evictable_gpu_tenant_at_the_measured_footprint():
    m = load_tenant_manifest(ROOT / "images" / "faces" / "gpu-tenant.yaml")
    assert m.tenant == "argus-retina-faces" and m.repo == "smk762/argus-retina"
    (kind,) = m.kinds
    (res,) = m.residents
    assert kind.kind == "faces" and kind.vram_mb == 1600 and kind.model_mb == res.vram_mb == 1000
    assert res.pinned is False and res.idle_kill_s == 600
    assert res.adapter == "argus-http" and res.admin_auth
    assert (res.health_path, res.unload_path, res.warm_path) == ("/health", "/admin/unload", "/admin/wake")
    assert res.evict_path is None  # no CPU stage, and the CUDA arena only goes when the container stops
    assert (res.container, res.base_url) == ("faces", None)


def gpu_app(image: str):
    """The GPU image's app, by a literal import each: nothing is imported by a name built at runtime."""
    if image == "singguard":
        from argus_retina.singguard import app
    elif image == "faces":
        from argus_retina.faces import app
    else:
        raise AssertionError(f"not a GPU image: {image}")
    return app


@pytest.mark.parametrize("image", ["singguard", "faces"])
def test_a_gpu_manifest_names_only_routes_its_server_serves(image):
    """argus-iris calls these paths: one the app doesn't serve with that method is a 404 or 405 on every call.

    The method is the contract's (cortex's ``ResidentSpec``: health is read, the admin paths are POSTed), not whatever
    the route happens to accept.
    """
    served = {
        (route.path, method) for route in gpu_app(image).routes for method in getattr(route, "methods", None) or ()
    }
    (res,) = load_tenant_manifest(ROOT / "images" / image / "gpu-tenant.yaml").residents
    declared = {
        (res.health_path, "GET"),
        (res.unload_path, "POST"),
        (res.warm_path, "POST"),
        (res.evict_path, "POST"),
    }
    declared = {(path, method) for path, method in declared if path is not None}
    assert declared and declared <= served, declared - served


def active_requirements(text: str) -> list[str]:
    """requirements.txt's requirement lines: no comments, blank lines or trailing ``# ...``."""
    lines = (re.split(r"\s+#", line, maxsplit=1)[0].strip() for line in text.splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def test_active_requirements_skip_comments():
    text = "# argus-cortex[remote,gpu,yaml]==0.18.0\n\nfastapi==0.1  # pinned\nhttpx==0.2\t# pinned too\n"
    assert active_requirements(text) == ["fastapi==0.1", "httpx==0.2"]  # pip: any whitespace before # starts one


@pytest.mark.parametrize("image", ["singguard", "faces"])
def test_a_gpu_image_ships_its_manifest_where_cortex_finds_it(image):
    """argus-cortex (from 0.15) reads /app/gpu-tenant.yaml with no ARGUS_GPU_TENANT_MANIFEST, and registers at startup."""
    manifest = ROOT / "images" / image / "gpu-tenant.yaml"
    assert manifest.is_file() and load_tenant_manifest(manifest).residents  # the file the COPY ships, and it parses
    text = (ROOT / "images" / image / "Dockerfile").read_text()
    assert has(text, rf"COPY\s+images/{image}/gpu-tenant\.yaml\s+/app/gpu-tenant\.yaml")
    requirements = active_requirements((ROOT / "images" / image / "requirements.txt").read_text())
    assert [r for r in requirements if r.startswith("argus-cortex[remote,gpu,yaml]==0.23.")], requirements


def test_the_faces_image_bakes_in_no_weights_and_is_built_for_the_gpu():
    # buffalo_l is not redistributable; MiVOLO's ONNX is mounted from curator's converter. What runs on the card is
    # only seen in the image: this checks what the Dockerfile declares (no CUDA_VISIBLE_DEVICES, ORT's CUDA build).
    text = (ROOT / "images" / "faces" / "Dockerfile").read_text()
    steps = "\n".join(instructions(text))
    assert fetched_weights(text) == []
    assert last_is(text, "CMD", r'CMD\s+\[.*"argus_retina\.faces:app".*\]') and has(
        text, r"VOLUME\s+/models/insightface"
    )
    assert env_sets(text, "ARGUS_RETINA_COMMIT", "${COMMIT}") and last_is(text, "USER", r"USER\s+retina")
    assert not re.search(r"\bCUDA_VISIBLE_DEVICES\b", steps)
    assert re.search(r"pip install .*\bonnxruntime-gpu==1\.20\.2\b", steps)
    # ORT 1.20 links CUDA 12 and cuDNN 9 without installing them: the image ships NVIDIA's wheels and their lib/ dirs
    reqs = (ROOT / "images" / "faces" / "requirements.txt").read_text()
    for lib in ("cuda_runtime", "cuda_nvrtc", "cublas", "cufft", "curand", "cudnn"):
        assert re.search(rf"nvidia-{lib.replace('_', '-')}-cu12==[\d.]+", reqs)
        assert f"site-packages/nvidia/{lib}/lib" in steps
    assert "images/faces/weights" in dockerignore_entries()


def test_the_singguard_image_bakes_in_no_weights_and_runs_its_module():
    # 8.9 GB: fetched at runtime into a volume and checked against singguard.FILES (argus-retina#9)
    text = (ROOT / "images" / "singguard" / "Dockerfile").read_text()
    assert fetched_weights(text) == []
    steps = "\n".join(instructions(text))
    assert last_is(text, "CMD", r'CMD\s+\[.*"argus_retina\.singguard:app".*\]') and has(
        text, r"VOLUME\s+/models/singguard"
    )
    assert env_sets(text, "ARGUS_RETINA_COMMIT", "${COMMIT}") and last_is(text, "USER", r"USER\s+retina")
    assert not re.search(r"\bCUDA_VISIBLE_DEVICES\b", steps)  # a GPU image: the card stays visible
    # A Dockerfile's ENV is read; no file under /tmp is opened.
    # nosemgrep: predictable-tmp
    assert env_sets(text, "HOME", "/tmp")  # the user has no home, and Triton writes its cache there
    assert re.search(r"torch==[\d.]+ torchvision==[\d.]+ --index-url https://download\.pytorch\.org/whl/cu\d+", steps)


def test_every_image_is_built_by_ci_released_and_in_the_makefile():
    images = {p.name for p in (ROOT / "images").iterdir() if (p / "Dockerfile").is_file()}
    for workflow in ("ci.yml", "release.yml"):
        text = (ROOT / ".github" / "workflows" / workflow).read_text()
        (matrix,) = re.findall(r"image: \[(.*)\]", text)
        assert {name.strip() for name in matrix.split(",")} == images, workflow
    (listed,) = re.findall(r"^IMAGES \?= (.*)$", (ROOT / "Makefile").read_text(), re.MULTILINE)
    assert set(listed.split()) == images


def _compose() -> dict:
    return yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]


def test_every_compose_service_carries_the_discovery_labels():
    """argus-iris builds the suite's directory from these (argus_cortex.service): one peer per image."""
    from argus_cortex.peers import PEER_NAME_PATTERN
    from argus_cortex.service import HEALTH_LABEL, PEER_LABEL, PORT_LABEL, SERVICE_LABEL

    services = _compose()
    assert set(services) == set(ALL_IMAGES)
    for name, svc in services.items():
        assert svc["labels"] == {
            PEER_LABEL: name,
            SERVICE_LABEL: "argus-retina",
            HEALTH_LABEL: "/health",
            PORT_LABEL: "8080",
        }, name
        assert re.fullmatch(PEER_NAME_PATTERN, name)
        # A process can't read its own labels: /health's ``peer`` comes from ARGUS_PEER.
        assert f"ARGUS_PEER={name}" in svc["environment"], name
        assert all(port.endswith(":8080") for port in svc["ports"]), name


def test_every_image_installs_cortex_for_the_health_route():
    """sidecar imports argus_cortex.service at module level, so the server extra every image installs carries it."""
    import tomllib

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert "argus-cortex>=0.23.0,<0.24" in project["optional-dependencies"]["server"]
    for image in ALL_IMAGES:
        assert '".[server]"' in (ROOT / "images" / image / "Dockerfile").read_text(), image


def test_the_gpu_images_mount_the_suite_file_directory_readable_by_its_group():
    """argus-cortex ADR-0009: the directory (so a replaced file arrives; #59 for a host without it), read-only, gid 8120."""
    from argus_cortex.settings import SUITE_GID

    services = _compose()
    for name in ("singguard", "faces"):
        svc = services[name]
        # ARGUS_SUITE_DIR: a rootless or Docker Desktop host without /etc/argus points it at a directory that exists
        assert "${ARGUS_SUITE_DIR:-/etc/argus}:/etc/argus:ro" in svc["volumes"], name
        assert str(SUITE_GID) in [str(g) for g in svc["group_add"]], name
        assert not any("suite.env" in str(v) for v in svc["volumes"]), name  # never the file itself


ADMIN_SWITCH = "ARGUS_ADMIN_INSECURE"


def _admin_switch_sources(svc: dict, root: Path = ROOT) -> list[str]:
    """Every way compose would hand ``ARGUS_ADMIN_INSECURE`` to this service: ``environment`` (list or mapping) and
    each ``env_file`` (a string, a list, or the long form with ``path``), read relative to the compose file.

    An env_file that isn't there to read (``.env`` is gitignored, and so absent in CI) counts too: whatever a host
    put in it would reach the container.
    """
    env = svc.get("environment") or []
    entries = [f"{k}={v}" for k, v in env.items()] if isinstance(env, dict) else [str(e) for e in env]
    found = [f"environment: {e}" for e in entries if ADMIN_SWITCH in e]
    files = svc.get("env_file") or []
    for entry in [files] if isinstance(files, (str, dict)) else files:
        path = str(entry["path"] if isinstance(entry, dict) else entry)
        if not (root / path).is_file():
            found.append(f"env_file: {path} can't be read here, so it may carry the switch")
        elif re.search(rf"^\s*(?:export\s+)?{ADMIN_SWITCH}\b", (root / path).read_text(), re.MULTILINE):
            found.append(f"env_file: {path}")
    return found


def test_faces_stays_on_loopback_when_the_other_detectors_are_published():
    """POST /faces returns embeddings. RETINA_BIND must not publish it; FACES_BIND defaults to loopback."""
    services = _compose()
    faces_ports = services["faces"]["ports"]
    assert faces_ports == ["${FACES_BIND:-127.0.0.1}:${FACES_PORT:-8135}:8080"]
    for name, svc in services.items():
        if name == "faces":
            continue
        assert any(port.startswith("${RETINA_BIND:-127.0.0.1}:") for port in svc["ports"]), name
        assert not any("FACES_BIND" in port for port in svc["ports"]), name


def test_compose_never_passes_the_insecure_admin_switch_through():
    """ARGUS_ADMIN_INSECURE opens /admin/* with no token: a stray value in .env must not reach a container."""
    for name, svc in _compose().items():
        assert _admin_switch_sources(svc) == [], name


def test_the_admin_switch_check_reads_env_files_and_both_environment_forms(tmp_path):
    (tmp_path / "dev.env").write_text("# local\nexport ARGUS_ADMIN_INSECURE=1\n")
    (tmp_path / "clean.env").write_text("ARGUS_PEER=faces\n# ARGUS_ADMIN_INSECURE=1 is commented out\n")

    def sources(**svc) -> list[str]:
        return _admin_switch_sources(svc, tmp_path)

    assert sources(environment=["ARGUS_PEER=faces"], env_file=["clean.env"]) == []
    assert sources(environment=["ARGUS_ADMIN_INSECURE"])  # passed through from the host
    assert sources(environment={"ARGUS_ADMIN_INSECURE": "${ARGUS_ADMIN_INSECURE:-}"})
    assert sources(env_file="dev.env")
    assert sources(env_file=["clean.env", "dev.env"]) == ["env_file: dev.env"]
    assert sources(env_file=[{"path": "dev.env", "required": False}])
    assert sources(env_file=".env")  # not in the tree: its contents can't be vouched for


def _workflow(name: str) -> dict:
    return yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text())


def test_the_image_build_job_gets_a_read_only_token_it_does_not_keep():
    job = _workflow("ci.yml")["jobs"]["images"]
    assert job["permissions"] == {"contents": "read"}
    checkouts = [s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@")]
    assert checkouts and all(s["with"]["persist-credentials"] is False for s in checkouts)


@pytest.mark.parametrize("exists", [True, False])
@pytest.mark.parametrize(("tag", "prerelease"), [("v1.0.0", "false"), ("v1.0.0-rc.1", "true")])
def test_a_release_is_marked_prerelease_by_its_tag_whether_created_or_edited(tmp_path, exists, tag, prerelease):
    """The release step's own script, run with a ``gh`` that records what it was asked to do."""
    (step,) = [s for s in _workflow("release.yml")["jobs"]["github-release"]["steps"] if "run" in s]
    gh = tmp_path / "gh"
    gh.write_text(f'#!/bin/sh\n[ "$2" = view ] && exit {0 if exists else 1}\necho "$@" >> calls\n')
    gh.chmod(0o755)
    env = {"PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", "GITHUB_REF_NAME": tag}
    subprocess.run(["bash", "-e", "-c", step["run"]], cwd=tmp_path, env=env, check=True)
    (call,) = (tmp_path / "calls").read_text().splitlines()
    assert call.startswith(f"release {'edit' if exists else 'create'} {tag} ")
    assert f"--prerelease={prerelease}" in call.split()
