"""Retina's declared settings: every old name still reaches the server that reads it, in code, images and compose."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from argus_retina import declared
from argus_retina.declared import SETTINGS

ROOT = Path(__file__).parent.parent
RENAMED = [s for s in SETTINGS if s.aliases]
NAMES = {name for s in SETTINGS for name in (s.name, *s.aliases)}

# module, its attributes, the environment (without the ARGUS_RETINA_ prefix), and what the attributes become.
READS = [
    ("nudenet", {"NUDENET_MODEL": "/x/n.onnx", "NUDENET_RESOLUTION": "320"}, {"MODEL": "/x/n.onnx", "RESOLUTION": 320}),
    (
        "erax",
        {"ERAX_MODEL": "/x/e.pt", "ERAX_CONF": "0.4", "ERAX_IOU": "0.6"},
        {"MODEL": "/x/e.pt", "CONF": 0.4, "IOU": 0.6},
    ),
    (
        "watermark",
        {"WATERMARK_MODEL": "/x/w.pt", "WATERMARK_CONF": "0.1", "WATERMARK_IOU": "0.7", "WATERMARK_IMGSZ": "640"},
        {"MODEL": "/x/w.pt", "CONF": 0.1, "IOU": 0.7, "IMGSZ": 640},
    ),
    (
        "ocr",
        {"OCR_DET_MODEL": "/x/d", "OCR_REC_MODEL": "/x/r", "OCR_CLS_MODEL": "/x/c", "OCR_MIN_SCORE": "0.3"},
        {"DET": "/x/d", "REC": "/x/r", "CLS": "/x/c", "MIN_SCORE": 0.3},
    ),
    ("synthetic", {"SYNTHETIC_MODEL": "/x/s"}, {"MODEL": "/x/s"}),
    (
        "singguard",
        {
            "SINGGUARD_DIR": "/x/sg",
            "SINGGUARD_QUANT": "bf16",
            "SINGGUARD_MAX_NEW_TOKENS": "99",
            "SINGGUARD_MAX_NEW_TOKENS_FAST": "9",
            "SINGGUARD_FORCE_THINKING": "cascade",
        },
        {
            "DIR": "/x/sg",
            "QUANT": "bf16",
            "MAX_NEW": {"fast": 9, "fast-slow": 99, "slow": 99},
            "FORCE_THINKING": "cascade",
        },
    ),
    (
        "faces",
        {
            "INSIGHTFACE_ROOT": "/x/if",
            "FACES_PACK": "antelopev2",
            "MIVOLO_MODEL": "/x/m",
            "FACES_DET_THRESH": "0.7",
            "FACES_GPU_MEM_LIMIT_MB": "2048",
        },
        {"ROOT": "/x/if", "PACK": "antelopev2", "MIVOLO": "/x/m", "DET_THRESH": 0.7, "GPU_MEM_LIMIT_MB": 2048},
    ),
]
DEFAULTS = {
    "nudenet": {"MODEL": "/models/640m.onnx", "RESOLUTION": 640},
    "erax": {"MODEL": "/models/erax_nsfw_yolo11s.pt", "CONF": 0.2, "IOU": 0.3},
    "watermark": {"MODEL": "/models/watermark.pt", "CONF": 0.2, "IOU": 0.5, "IMGSZ": 1024},
    "ocr": {
        "DET": "/models/ocr/PP-OCRv6_det_small.onnx",
        "REC": "/models/ocr/PP-OCRv6_rec_small.onnx",
        "CLS": "/models/ocr/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
        "MIN_SCORE": 0.5,
    },
    "synthetic": {"MODEL": "/models/synthetic/model.safetensors"},
    "singguard": {
        "DIR": "/models/singguard",
        "QUANT": "4bit",
        "MAX_NEW": {"fast": 256, "fast-slow": 2048, "slow": 2048},
        "FORCE_THINKING": None,
    },
    "faces": {
        "ROOT": "/models/insightface",
        "PACK": "buffalo_l",
        "MIVOLO": "/models/faces/mivolo_v2_d1_384.onnx",
        "DET_THRESH": 0.5,
        "GPU_MEM_LIMIT_MB": 1024,
    },
}


def read(module: str, attributes: list[str], env: dict[str, str]) -> dict:
    """*attributes* of an image's module, imported in a fresh interpreter with *env* (they are read at import)."""
    code = (
        f"import json, argus_retina.{module} as m; print(json.dumps({{a: getattr(m, a) for a in {attributes!r}}}, "
        "default=str))"
    )
    clean = {k: v for k, v in os.environ.items() if k not in NAMES}
    out = subprocess.run([sys.executable, "-c", code], env={**clean, **env}, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_the_cases_cover_every_renamed_setting():
    assert {name for _, env, _ in READS for name in env} == {s.aliases[0] for s in RENAMED}


@pytest.mark.parametrize("prefix", ["", "ARGUS_RETINA_"], ids=["old-name", "new-name"])
@pytest.mark.parametrize(("module", "env", "want"), READS, ids=[r[0] for r in READS])
def test_each_server_reads_its_settings_under_both_names(module, env, want, prefix):
    assert read(module, list(want), {prefix + name: value for name, value in env.items()}) == want


@pytest.mark.parametrize("module", DEFAULTS)
def test_blank_settings_are_the_defaults(module):
    """Compose passes a blank for what .env leaves out."""
    env = next(env for name, env, _ in READS if name == module)
    blank = {prefix + name: "" for name in env for prefix in ("", "ARGUS_RETINA_")}
    assert read(module, list(DEFAULTS[module]), blank) == DEFAULTS[module]


def _env_keys(dockerfile_text: str) -> set[str]:
    """Every key declared by ENV instructions, in both ``ENV K=V ...`` and legacy ``ENV K V`` forms."""
    text = re.sub(r"\\[ \t]*\n", " ", dockerfile_text)
    keys: set[str] = set()
    for line in text.splitlines():
        match = re.match(r"^\s*ENV\s+(.*)$", line, re.IGNORECASE)
        if not match:
            continue
        rest = match.group(1).strip()
        if not rest:
            continue
        eq_keys = re.findall(r"(?:^|\s)([A-Z][A-Z0-9_]*)=", rest)
        if eq_keys:
            keys.update(eq_keys)
        else:
            # Legacy form: ENV KEY value (single key, value is the rest of the line).
            legacy = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\b", rest)
            if legacy:
                keys.add(legacy.group(1))
    return keys


@pytest.mark.parametrize("dockerfile", sorted(ROOT.glob("images/*/Dockerfile")), ids=lambda p: p.parent.name)
def test_no_image_sets_a_declared_setting(dockerfile):
    """Set in the image, the new name would beat a deployment that still sets the old one."""
    keys = _env_keys(dockerfile.read_text())
    assert "ARGUS_RETINA_COMMIT" in keys  # the ENV lines were found
    assert NAMES.isdisjoint(keys)


def test_env_keys_sees_legacy_space_separated_env():
    keys = _env_keys("ENV FOO bar baz\nENV A=1 \\\n  B=2\n")
    assert keys == {"FOO", "A", "B"}


def _check_compose_environment(compose: dict) -> dict[str, str]:
    """Check every service's environment individually so one service cannot mask another's bad entry."""
    old = {s.name: s.aliases[0] for s in RENAMED}
    ours: dict[str, str] = {}
    for service_name, service in compose["services"].items():
        env = dict(entry.split("=", 1) for entry in service["environment"])
        bad_old = set(old.values()) & set(env)
        assert not bad_old, f"{service_name} passes retired setting(s): {sorted(bad_old)}"
        for name, value in env.items():
            if name in old:
                expected = f"${{{name}:-${{{old[name]}:-}}}}"
                assert value == expected, f"{service_name} sets {name}={value!r}, expected {expected!r}"
                ours[name] = value
    return ours


def test_compose_falls_back_to_the_old_name_and_sets_no_default():
    """A default here would beat an old name set in an override file, as one in the image would."""
    ours = _check_compose_environment(yaml.safe_load((ROOT / "compose.yaml").read_text()))
    assert ours


def test_compose_check_catches_a_bad_value_even_when_a_later_service_is_valid():
    sample = RENAMED[0]
    compose = {
        "services": {
            "first": {"environment": [f"{sample.name}=literal-default"]},
            "second": {"environment": [f"{sample.name}=${{{sample.name}:-${{{sample.aliases[0]}:-}}}}"]},
        }
    }
    with pytest.raises(AssertionError, match="first"):
        _check_compose_environment(compose)


def test_a_setting_without_a_default_is_not_read_as_text(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(LookupError, match="HF_TOKEN"):
        declared.value(declared.HF_TOKEN)


def test_composes_host_paths_in_the_suite_file_are_not_the_containers(tmp_path):
    """INSIGHTFACE_ROOT and MIVOLO_MODEL are what compose mounts from the host. Faces reads the suite file too."""
    suite = tmp_path / "suite.env"
    suite.write_text("INSIGHTFACE_ROOT=/srv/host/insightface\nMIVOLO_MODEL=/srv/host/mivolo.onnx\n")
    suite.chmod(0o600)
    paths = {name: DEFAULTS["faces"][name] for name in ("ROOT", "MIVOLO")}
    assert read("faces", list(paths), {"ARGUS_ENV_FILE": str(suite)}) == paths
    suite.write_text("INSIGHTFACE_ROOT=/srv/host/insightface\nARGUS_RETINA_INSIGHTFACE_ROOT=/in/container\n")
    assert read("faces", ["ROOT"], {"ARGUS_ENV_FILE": str(suite)}) == {"ROOT": "/in/container"}


def test_compose_passes_the_plain_http_switch_to_both_gpu_servers_and_no_open_lock_switch():
    """Set in .env, as the README says, it does nothing unless compose hands it on."""
    services = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]
    for service in ("singguard", "faces"):
        env = services[service]["environment"]
        assert "ARGUS_PLAIN_HTTP_KEY_HOSTS=${ARGUS_PLAIN_HTTP_KEY_HOSTS:-}" in env
        assert not [line for line in env if "ALLOW_OPEN_LOCK_DIR" in line]  # gone: argus-cortex ADR-0024


# What src/ may read outside the declared settings, by module: declared.py's docstring says why. ``*`` is the whole
# environment handed on, not one variable: lock_warning's, whose own reads are checked by name.
UNDECLARED_READS = {
    ("sidecar", "ARGUS_RETINA_COMMIT"),
    ("sidecar", "UVICORN_HOST"),
    ("sidecar", "OPENCV_IO_MAX_IMAGE_PIXELS"),  # set, from MAX_PIXELS, for cv2
    ("sidecar", "*"),
    ("singguard", "*"),
    ("faces", "*"),
    ("healthcheck", "PORT"),
}
_ENV_NAME = re.compile(r"[A-Z][A-Z0-9]*(_[A-Z0-9]+)*")


def env_reads(source: str) -> set[str]:
    """Every environment variable *source* names, and ``*`` for an environment used whole or by a computed name.

    A variable is what ``environ`` or ``getenv`` (however imported) is asked for, and any other mapping's
    ``get("UPPER_CASE")`` or ``["UPPER_CASE"]``: an environment passed as an argument, or ``settings.get``.
    """
    tree = ast.parse(source)
    constants = {
        target.id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
        for target in node.targets
        if isinstance(target, ast.Name)
    }

    def named(node: ast.expr | None) -> str | None:
        found = constants.get(node.id) if isinstance(node, ast.Name) else getattr(node, "value", None)
        return found if isinstance(found, str) and _ENV_NAME.fullmatch(found) else None

    environ_aliases = {
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "os"
        for alias in node.names
        if alias.name in ("environ", "environb", "getenv", "getenvb") and alias.asname
    }

    def is_env(node: ast.AST) -> bool:
        name = node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", None)
        return name in ("environ", "environb", "getenv", "getenvb") or name in environ_aliases

    found: set[str] = set()
    resolved: set[int] = set()  # the environ and getenv nodes whose variable is known
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            source_node, key = node.value, node.slice
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.In):
            source_node, key = node.comparators[0], node.left
            if not is_env(source_node):
                continue
        elif isinstance(node, ast.Call) and node.args:
            by_method = isinstance(node.func, ast.Attribute) and node.func.attr in ("get", "pop", "setdefault")
            source_node, key = node.func.value if by_method else node.func, node.args[0]
            if not by_method and not is_env(source_node):
                continue
        else:
            continue
        if (name := named(key)) is not None:
            found.add(name)
            resolved.add(id(source_node))
    if any(is_env(node) and id(node) not in resolved for node in ast.walk(tree)):
        found.add("*")
    return found


def _src_env_reads(package: Path) -> set[tuple[str, str]]:
    return {
        (p.relative_to(package).with_suffix("").as_posix(), name)
        for p in package.rglob("*.py")
        for name in env_reads(p.read_text())
    }


def test_src_reads_no_environment_variable_that_is_not_declared():
    reads = _src_env_reads(ROOT / "src" / "argus_retina")
    assert {(module, name) for module, name in reads if name not in NAMES} == UNDECLARED_READS


def test_src_env_reads_includes_nested_modules(tmp_path):
    package = tmp_path / "argus_retina"
    nested = package / "detectors"
    nested.mkdir(parents=True)
    (nested / "model.py").write_text('import os\nos.environ["NESTED_KNOB"]\n')

    assert _src_env_reads(package) == {("detectors/model", "NESTED_KNOB")}


@pytest.mark.parametrize(
    ("source", "want"),
    [
        ('os.environ.get("NEW_KNOB", "1")', {"NEW_KNOB"}),
        ('os.environ["NEW_KNOB"]', {"NEW_KNOB"}),
        ('os.getenv("NEW_KNOB")', {"NEW_KNOB"}),
        ('from os import environ\nenviron["NEW_KNOB"]', {"NEW_KNOB"}),
        ('from os import environ as e\ne["NEW_KNOB"]', {"NEW_KNOB"}),
        ('KNOB = "NEW_KNOB"\nos.environ.get(KNOB)', {"NEW_KNOB"}),
        ('settings.get("NEW_KNOB")', {"NEW_KNOB"}),
        ("os.environ.get(name)", {"*"}),
        ("dict(os.environ)", {"*"}),
        ('"NEW_KNOB" in os.environ', {"NEW_KNOB"}),
        ('body.get("model")', set()),
    ],
)
def test_env_reads_sees_every_way_to_read_a_variable(source, want):
    assert env_reads(source) == want
