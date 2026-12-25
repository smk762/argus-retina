"""Every variable retina's servers read, declared once (cortex ADR-0010). ``.env.example`` is generated from
:data:`SETTINGS`, and CI fails when the two differ::

    python -m argus_cortex.settings --env-example argus_retina.declared:SETTINGS

Retina's own variables are ``ARGUS_RETINA_<NAME>``; the names they had before are still read, with a deprecation
warning. Each value comes from the process environment, else the suite file, and blank is unset. One list covers every
image: each module reads its own part of it.

**A Dockerfile must not set one of these.** The image's value under the new name would win over a deployment that still
sets the old one, so the defaults live here only (``tests/test_declared.py``).

What stays on ``os.environ``, because it describes one container or belongs to another program: ``ARGUS_RETINA_COMMIT``
(``sidecar``), ``PORT`` (``healthcheck``) and uvicorn's ``UVICORN_HOST`` (``sidecar.listen_host``). Cortex reads
``ARGUS_PEER``, ``ARGUS_ADMIN_INSECURE`` and ``ARGUS_PUBLISHED_BIND`` itself. ``compose.yaml`` alone reads the ports,
binds, image tag and host paths; they are documented there and in the README.
"""

from __future__ import annotations

from argus_cortex.settings import Setting, service_env

_ALL = "Every image"
_NUDENET = "NudeNet"
_ERAX = "EraX"
_WATERMARK = "Watermark"
_OCR = "OCR"
_SYNTHETIC = "Synthetic"
_SINGGUARD = "SingGuard"
_FACES = "Faces"
_SHARED = "SingGuard and faces: settings a host's services share (they can live in the suite file)"


def _retina(name: str, help: str, *aliases: str, **kw) -> Setting:  # noqa: A002, ANN003 - Setting's own field names
    return Setting(service_env("retina", name), help, aliases=aliases, **kw)


def value(setting: Setting) -> str:
    """The value of a setting declared with a default, so never ``None``."""
    found = setting.get()
    if found is None:
        raise LookupError(f"{setting.name} has no default")
    return found


def container_path(setting: Setting) -> str:
    """The value of a path whose old name is also compose's name for the host path it mounts there.

    The old name counts only from the container's own environment. In the suite file, which a host's services share, it
    is the host's path, which doesn't exist in the container.
    """
    if setting.source() in {f"file:{alias}" for alias in setting.aliases}:
        return setting.default or ""
    return value(setting)


MAX_PIXELS = _retina(
    "MAX_PIXELS",
    "The largest image a server decodes, in pixels. The default, 2**27, admits a 108 MP phone photo.",
    default=str(2**27),
    section=_ALL,
)

NUDENET_MODEL = _retina(
    "NUDENET_MODEL",
    "The ONNX weights file, in the container.",
    "NUDENET_MODEL",
    default="/models/640m.onnx",
    section=_NUDENET,
)
NUDENET_RESOLUTION = _retina(
    "NUDENET_RESOLUTION", "Inference resolution, in pixels.", "NUDENET_RESOLUTION", default="640", section=_NUDENET
)

ERAX_MODEL = _retina(
    "ERAX_MODEL",
    "The weights file, in the container.",
    "ERAX_MODEL",
    default="/models/erax_nsfw_yolo11s.pt",
    section=_ERAX,
)
ERAX_CONF = _retina("ERAX_CONF", "Lowest confidence reported.", "ERAX_CONF", default="0.2", section=_ERAX)
ERAX_IOU = _retina("ERAX_IOU", "Overlap at which boxes are merged.", "ERAX_IOU", default="0.3", section=_ERAX)

WATERMARK_MODEL = _retina(
    "WATERMARK_MODEL",
    "The weights file, in the container: the image has none, so mount one there. Compose mounts the host file named by\n"
    "WATERMARK_WEIGHTS.",
    "WATERMARK_MODEL",
    default="/models/watermark.pt",
    section=_WATERMARK,
)
WATERMARK_CONF = _retina(
    "WATERMARK_CONF",
    "Lowest confidence reported: a floor below curator's own min_conf.",
    "WATERMARK_CONF",
    default="0.2",
    section=_WATERMARK,
)
WATERMARK_IOU = _retina(
    "WATERMARK_IOU", "Overlap at which boxes are merged.", "WATERMARK_IOU", default="0.5", section=_WATERMARK
)
WATERMARK_IMGSZ = _retina(
    "WATERMARK_IMGSZ",
    "Inference size, in pixels. The default is the YOLO11x's training size.",
    "WATERMARK_IMGSZ",
    default="1024",
    section=_WATERMARK,
)

OCR_DET_MODEL = _retina(
    "OCR_DET_MODEL",
    "The text detector's ONNX file, in the container.",
    "OCR_DET_MODEL",
    default="/models/ocr/PP-OCRv6_det_small.onnx",
    section=_OCR,
)
OCR_REC_MODEL = _retina(
    "OCR_REC_MODEL",
    "The recogniser's ONNX file, in the container.",
    "OCR_REC_MODEL",
    default="/models/ocr/PP-OCRv6_rec_small.onnx",
    section=_OCR,
)
OCR_CLS_MODEL = _retina(
    "OCR_CLS_MODEL",
    "The text direction classifier's ONNX file, in the container.",
    "OCR_CLS_MODEL",
    default="/models/ocr/ch_ppocr_mobile_v2.0_cls_mobile.onnx",
    section=_OCR,
)
OCR_MIN_SCORE = _retina(
    "OCR_MIN_SCORE", "Lines read with less confidence are dropped.", "OCR_MIN_SCORE", default="0.5", section=_OCR
)

SYNTHETIC_MODEL = _retina(
    "SYNTHETIC_MODEL",
    "The weights file, in the container.",
    "SYNTHETIC_MODEL",
    default="/models/synthetic/model.safetensors",
    section=_SYNTHETIC,
)

SINGGUARD_DIR = _retina(
    "SINGGUARD_DIR",
    "Where the weights are fetched to, in the container. Mount a volume there.",
    "SINGGUARD_DIR",
    default="/models/singguard",
    section=_SINGGUARD,
)
SINGGUARD_QUANT = _retina(
    "SINGGUARD_QUANT",
    "4bit (about 3.5 GB of VRAM) or bf16 (about 9 GB).",
    "SINGGUARD_QUANT",
    default="4bit",
    section=_SINGGUARD,
)
SINGGUARD_MAX_NEW_TOKENS = _retina(
    "SINGGUARD_MAX_NEW_TOKENS",
    "Token budget of the reasoning modes. A generation cut off before its answer is a failed check.",
    "SINGGUARD_MAX_NEW_TOKENS",
    default="2048",
    section=_SINGGUARD,
)
SINGGUARD_MAX_NEW_TOKENS_FAST = _retina(
    "SINGGUARD_MAX_NEW_TOKENS_FAST",
    "Token budget of the fast mode.",
    "SINGGUARD_MAX_NEW_TOKENS_FAST",
    default="256",
    section=_SINGGUARD,
)
SINGGUARD_FORCE_THINKING = _retina(
    "SINGGUARD_FORCE_THINKING",
    "Judge every request in one mode, whatever it asks for: fast, fast-slow, slow or cascade. Unset: as asked.",
    "SINGGUARD_FORCE_THINKING",
    example="cascade",
    section=_SINGGUARD,
)
HF_TOKEN = Setting(
    "HF_TOKEN",
    "Hugging Face token for the first start's weight fetch. Give it to singguard alone, in a compose override, and\n"
    "keep it out of the suite file (README).",
    secret=True,
    section=_SINGGUARD,
)

INSIGHTFACE_ROOT = _retina(
    "INSIGHTFACE_ROOT",
    "InsightFace's root, in the container: the pack is at <root>/models/<pack>. In compose's own .env, INSIGHTFACE_ROOT\n"
    "is something else and is not renamed: the host directory to mount.",
    "INSIGHTFACE_ROOT",
    default="/models/insightface",
    section=_FACES,
)
FACES_PACK = _retina("FACES_PACK", "The InsightFace pack.", "FACES_PACK", default="buffalo_l", section=_FACES)
MIVOLO_MODEL = _retina(
    "MIVOLO_MODEL",
    "The MiVOLO ONNX file, in the container. In compose's own .env, MIVOLO_MODEL is something else and is not renamed:\n"
    "the host file to mount.",
    "MIVOLO_MODEL",
    default="/models/faces/mivolo_v2_d1_384.onnx",
    section=_FACES,
)
FACES_DET_THRESH = _retina(
    "FACES_DET_THRESH", "Lowest detection score reported.", "FACES_DET_THRESH", default="0.5", section=_FACES
)
FACES_GPU_MEM_LIMIT_MB = _retina(
    "FACES_GPU_MEM_LIMIT_MB",
    "The most VRAM each ONNX Runtime CUDA session's arena may hold, in MB.",
    "FACES_GPU_MEM_LIMIT_MB",
    default="1024",
    section=_FACES,
)

# Cortex's names, shared across the suite, so not renamed. Cortex reads the ARGUS_GPU_* ones; lock_warning in singguard
# and faces reads them too.
ADMIN_TOKEN = Setting(
    "ARGUS_ADMIN_TOKEN",
    "Bearer token of /admin/unload, /admin/evict and /admin/wake. Unset, they answer 503.",
    secret=True,
    section=_SHARED,
)
GPU_BROKER_URL = Setting(
    "ARGUS_GPU_BROKER_URL",
    "argus-iris's broker, asked for a GPU lease. Unset: no lease is taken.",
    example="https://broker.example:8120",
    section=_SHARED,
)
GPU_BROKER_TOKEN = Setting("ARGUS_GPU_BROKER_TOKEN", "The broker's token.", secret=True, section=_SHARED)
GPU_COORDINATOR = Setting(
    "ARGUS_GPU_COORDINATOR",
    "broker, lease (the host lock file) or none. Unset: broker when a broker URL is set, else none.",
    example="none",
    section=_SHARED,
)
GPU_BROKER_FALLBACK = Setting(
    "ARGUS_GPU_BROKER_FALLBACK",
    "What to do when the broker can't be reached: lease (the host lock file) or none.",
    default="lease",
    section=_SHARED,
)
GPU_LEASE_PATH = Setting(
    "ARGUS_GPU_LEASE_PATH",
    "The host lock file. Compose sets it; the host directory it mounts there is ARGUS_GPU_LOCK_DIR.",
    example="/run/argus-gpu/argus-gpu.lock",
    section=_SHARED,
)
GPU_LEASE_TIMEOUT_S = Setting(
    "ARGUS_GPU_LEASE_TIMEOUT_S", "Seconds to wait for a lease.", example="300", section=_SHARED
)

GPU_ALLOW_OPEN_LOCK_DIR = Setting(
    "ARGUS_GPU_ALLOW_OPEN_LOCK_DIR",
    "1 keeps a lock directory every local user can write (the old /tmp/argus-gpu) working, with a warning, while a\n"
    "host's services move. Unset: a lease there is refused.",
    example="1",
    section=_SHARED,
)
PLAIN_HTTP_KEY_HOSTS = Setting(
    "ARGUS_PLAIN_HTTP_KEY_HOSTS",
    "host:port pairs, comma-separated, that may be sent a token over plain http. Unset: a broker on http:// counts as\n"
    "unreachable.",
    example="broker.example:8120",
    section=_SHARED,
)

SETTINGS: tuple[Setting, ...] = (
    MAX_PIXELS,
    NUDENET_MODEL,
    NUDENET_RESOLUTION,
    ERAX_MODEL,
    ERAX_CONF,
    ERAX_IOU,
    WATERMARK_MODEL,
    WATERMARK_CONF,
    WATERMARK_IOU,
    WATERMARK_IMGSZ,
    OCR_DET_MODEL,
    OCR_REC_MODEL,
    OCR_CLS_MODEL,
    OCR_MIN_SCORE,
    SYNTHETIC_MODEL,
    SINGGUARD_DIR,
    SINGGUARD_QUANT,
    SINGGUARD_MAX_NEW_TOKENS,
    SINGGUARD_MAX_NEW_TOKENS_FAST,
    SINGGUARD_FORCE_THINKING,
    HF_TOKEN,
    INSIGHTFACE_ROOT,
    FACES_PACK,
    MIVOLO_MODEL,
    FACES_DET_THRESH,
    FACES_GPU_MEM_LIMIT_MB,
    ADMIN_TOKEN,
    GPU_BROKER_URL,
    GPU_BROKER_TOKEN,
    GPU_COORDINATOR,
    GPU_BROKER_FALLBACK,
    GPU_LEASE_PATH,
    GPU_LEASE_TIMEOUT_S,
    GPU_ALLOW_OPEN_LOCK_DIR,
    PLAIN_HTTP_KEY_HOSTS,
)
