"""The HTTP contract every retina image serves, around one detector.

``POST /infer`` takes multipart image fields (``f1``, ``f2``, ...) and answers NudeNet's shape,
``{"prediction": [[{"class", "score", "box": [x, y, w, h]}, ...], ...], "success": true}``, one list per image
in field order. ``argus_cortex.moderation`` parses it. Every multipart route answers 413 to more than
``MAX_IMAGE_PARTS`` file parts, a part over ``MAX_PART_BYTES``, images over ``MAX_UPLOAD_BYTES`` together, or a
request body over ``MAX_BODY_BYTES``; a JSON route caps its body with ``capped_route``.

``GET /health`` answers argus-cortex's ``ResidentHealth`` (``model_state``, ``busy``, ``idle_s``), plus what the
image runs (``model`` and whatever else it names, e.g. ``resolution``, which ``NudeNetClient.info()`` reads), and
``version`` and ``commit``: AGPL section 13, the source this image was built from. The same body is argus-cortex's
``ServiceHealth`` (``argus_cortex.service.install_health``): ``service`` (``argus-retina``), ``status``, ``started_at``,
``wire``, ``checks``, ``build`` (the commit) and ``peer`` (``ARGUS_PEER``, which compose sets to the container's
``argus.peer`` label). It always answers 200, as it did before: ``status`` is ``degraded`` (the ``model`` check) while
the model loads or after it failed to, and ``ok`` once a request would be served. ``503`` and ``starting`` are not
used, because argus-iris and ``NudeNetClient.info()`` read the body while the model loads. A GPU model that failed to
load stays ``degraded`` (and the HEALTHCHECK unhealthy) although each request still tries to load it again
(``Resident.accepting``): a request may be served, but none is until a load succeeds.

The model loads on a background thread at startup, so ``/health`` answers ``loading`` (then ``cpu`` or ``gpu``, or
``error``) instead of the port staying closed. ``/infer`` answers 503 until it is loaded. One inference runs at a time.
Calls waiting for it are served by ``X-Argus-Priority`` (cortex's ``PRIORITY_CLASSES``, ``realtime`` first), in arrival
order within a class; none is pre-empted once it starts. No header is ``interactive``; an unknown class is a 400.
``/health``'s ``queued`` counts the waiting calls per class.

An image that holds VRAM (``Resident(..., device="gpu")``) also serves argus-cortex's resident admin routes,
``POST /admin/unload``, ``/admin/evict`` and ``/admin/wake``, behind ``Authorization: Bearer $ARGUS_ADMIN_TOKEN``
(``argus_cortex.auth.admin_bearer``: closed with a 503 while the token is unset. The one exception is for local
development: ``ARGUS_ADMIN_INSECURE`` exactly ``1``, with the listen address (``--host``, else ``UVICORN_HOST``) and ``ARGUS_PUBLISHED_BIND`` both loopback). Unload and wake answer ``ResidentActionReply``, or 409 ``ResidentBusyReply`` while work
runs; evict answers 501, as there is no CPU stage to evict to. After an unload the next request loads the model again.
Only the admin routes take a token: ``/infer``, ``/health`` and each image's own route answer anyone who can reach the
port, so publish it only where every host that can reach it may use it.

Moved from argus-cull's ``sidecar-common/sidecar.py`` (argus-cortex#88).
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import logging
import os
import stat
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, asynccontextmanager, nullcontext
from pathlib import Path
from typing import Any, Literal

from argus_cortex.gpu_wire import PRIORITY_CLASSES, RESIDENT_VERSION
from argus_cortex.service import DependencyCheck, install_health
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

import argus_retina
from argus_retina import declared

__all__ = [
    "Busy",
    "Detect",
    "Loader",
    "NotReady",
    "Resident",
    "UnreadableImage",
    "capped_route",
    "create_app",
    "decode_all",
    "decode_bgr",
    "form_images",
    "lock_warning",
    "upload_form",
]

Detect = Callable[[list[bytes]], list[list[dict[str, Any]]]]
# What a loader returns: the detector /infer calls (Detect), or the model object a module's own route uses.
Loader = Callable[[], Any]
State = Literal["unloaded", "loading", "cpu", "gpu", "error"]
Device = Literal["cpu", "gpu"]
# A GPU lease from argus-cortex's coordinator (argus-iris's broker, a host lock, or nothing), held for a block of work.
Lease = Callable[[], AbstractContextManager[Any]]

# The source commit, for /health (AGPL section 13). The image's Dockerfile sets it from the build. Read from the
# environment only, not declared as a setting: it describes this one image, so a suite file must not name it.
COMMIT_ENV = "ARGUS_RETINA_COMMIT"
# ServiceHealth's ``service``: the package, the same for every image. The image is ``peer`` (and ``detector``).
SERVICE = "argus-retina"

# The largest image /infer decodes, in pixels: 2**27 (134 MP, about 400 MB as BGR) still admits a 108 MP phone photo.
# OpenCV's own default is 2**30 (about 3 GB as BGR), so a small, highly compressed upload declaring huge dimensions
# could OOM the server. OpenCV checks the header against OPENCV_IO_MAX_IMAGE_PIXELS before it allocates, but reads
# it when cv2 is imported, so it is set here: every image module imports this one before anything imports cv2.
# decode_bgr checks the decoded size too, so the budget holds (if not the allocation) should cv2 come first.
MAX_PIXELS = int(declared.value(declared.MAX_PIXELS))
if not 0 < MAX_PIXELS < 2**64:  # OpenCV parses it as a size_t and aborts the process at import on anything else
    raise ValueError(f"{declared.MAX_PIXELS.name} must be a positive pixel count, not {MAX_PIXELS}")
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(MAX_PIXELS)

# The upload itself, before decode: one part, and the batch, so a client cannot fill memory with file bodies.
# A 32 MiB part still holds a large JPEG under the pixel budget; 32 parts share 128 MiB rather than multiplying it.
MAX_IMAGE_PARTS = 32
MAX_PART_BYTES = 32 * 1024 * 1024
MAX_UPLOAD_BYTES = 128 * 1024 * 1024
# The whole request body, counted as it arrives, so upload_form's parser never holds or spools more. The extra
# MiB is room for the multipart boundaries and part headers around a full batch.
MAX_BODY_BYTES = MAX_UPLOAD_BYTES + 1024 * 1024
_READ_CHUNK = 1024 * 1024


class UnreadableImage(ValueError):
    """A part that doesn't decode as an image: the caller's fault (422), unlike a ValueError inside a model."""


class _Entered:
    """A context manager whose ``__enter__`` failing (the lease refused or timed out) is ``NotReady``, while an error in
    the body passes through as itself."""

    def __init__(self, cm: AbstractContextManager[Any]):
        self._cm = cm

    def __enter__(self) -> Any:
        try:
            return self._cm.__enter__()
        except Exception as exc:
            raise NotReady(f"no GPU lease: {exc}") from exc

    def __exit__(self, *exc_info: Any) -> Any:
        return self._cm.__exit__(*exc_info)


PRIORITY_HEADER = "X-Argus-Priority"
DEFAULT_PRIORITY = "interactive"  # a caller that sends no header, as images/ocr/gpu-tenant.yaml declares


class PriorityLock:
    """A lock whose waiters get it highest priority class first (``PRIORITY_CLASSES``), in arrival order within one.

    The holder is never pre-empted. ``acquire(blocking=False)`` succeeds only when nothing holds or waits for it.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._held = False
        self._waiting: list[tuple[int, int, str]] = []  # a heap of (rank, arrival, class)
        self._arrival = itertools.count()

    def acquire(self, priority: str = DEFAULT_PRIORITY, blocking: bool = True) -> bool:
        rank = PRIORITY_CLASSES.index(priority)  # ValueError for an unknown class
        with self._cond:
            if not self._held and not self._waiting:
                self._held = True
                return True
            if not blocking:
                return False
            ticket = (rank, next(self._arrival), priority)
            heapq.heappush(self._waiting, ticket)
            try:
                while self._held or self._waiting[0] != ticket:
                    self._cond.wait()
            except BaseException:
                self._waiting.remove(ticket)
                heapq.heapify(self._waiting)
                self._cond.notify_all()  # the head may have changed
                raise
            heapq.heappop(self._waiting)
            self._held = True
            return True

    def release(self) -> None:
        with self._cond:
            if not self._held:
                raise RuntimeError("release of an unheld PriorityLock")
            self._held = False
            self._cond.notify_all()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc_info: Any) -> None:
        self.release()

    def waiting(self) -> dict[str, int]:
        """How many calls wait in each class, every class named."""
        with self._cond:
            counts = dict.fromkeys(PRIORITY_CLASSES, 0)
            for _rank, _arrival, priority in self._waiting:
                counts[priority] += 1
            return counts


class AsyncPriorityGate:
    """``PriorityLock``'s order for calls waiting on the event loop: highest class first, arrival order within one.

    ``/infer`` waits here before it takes a worker thread. The threadpool hands out its threads first come, first
    served, so a call that waited for one in a thread could sit behind every batch call that took one before it.
    """

    def __init__(self) -> None:
        self._held = False
        self._waiting: list[tuple[int, int, str, asyncio.Future[None]]] = []  # a heap of (rank, arrival, class, turn)
        self._arrival = itertools.count()

    async def acquire(self, priority: str = DEFAULT_PRIORITY) -> None:
        rank = PRIORITY_CLASSES.index(priority)  # ValueError for an unknown class
        if not self._held and not self._waiting:
            self._held = True
            return
        turn: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        entry = (rank, next(self._arrival), priority, turn)
        heapq.heappush(self._waiting, entry)
        try:
            await turn
        except BaseException:
            if turn.done() and not turn.cancelled():
                self.release()  # handed the gate as it was cancelled: pass it on
            elif entry in self._waiting:  # a release() may have popped and skipped it already
                self._waiting.remove(entry)
                heapq.heapify(self._waiting)
            raise

    def release(self) -> None:
        if not self._held:
            raise RuntimeError("release of an unheld AsyncPriorityGate")
        while self._waiting:
            turn = heapq.heappop(self._waiting)[3]
            if not turn.done():
                turn.set_result(None)  # the gate passes straight to the next waiter
                return
        self._held = False

    def waiting(self) -> dict[str, int]:
        """How many calls wait in each class, every class named."""
        counts = dict.fromkeys(PRIORITY_CLASSES, 0)
        for _rank, _arrival, priority, _turn in list(self._waiting):
            counts[priority] += 1
        return counts

    def in_flight(self) -> int:
        """Calls that hold the gate or wait for it. ``/admin/unload`` treats them as busy."""
        return (1 if self._held else 0) + len(self._waiting)


def request_priority(request: Request) -> str:
    """The caller's ``X-Argus-Priority``: ``interactive`` when absent or blank, a 400 when not a known class."""
    raw = request.headers.get(PRIORITY_HEADER, "").strip().lower()
    if not raw:
        return DEFAULT_PRIORITY
    if raw not in PRIORITY_CLASSES:
        raise HTTPException(status_code=400, detail=f"{PRIORITY_HEADER} must be one of {', '.join(PRIORITY_CLASSES)}")
    return raw


class Busy(RuntimeError):
    """An admin action refused because work is running: nothing was done (409)."""

    def __init__(self, active: int):
        super().__init__(f"{active} running")
        self.active = active


class NotReady(RuntimeError):
    """The model is loading or failed to load (503)."""


def capped(request: Request, limit: int) -> Request:
    """*request* with its body refused (413) once more than *limit* bytes arrive, before the rest is read."""
    received = 0

    async def receive() -> Any:
        nonlocal received
        message = await request.receive()
        received += len(message.get("body", b""))
        if received > limit:
            raise HTTPException(status_code=413, detail=f"request body over {limit} bytes")
        return message

    return Request(request.scope, receive)


def upload_form(request: Request) -> Any:
    """``request.form()`` with the body capped at ``MAX_BODY_BYTES``: 413 before the rest is read.

    Starlette parses the whole body before ``form_images`` sees a part, keeping text fields in memory and spooling
    large files to disk with no total limit, so the part caps alone don't bound an upload.
    """
    return capped(request, MAX_BODY_BYTES).form()


def capped_route(limit: int) -> type[APIRoute]:
    """A route class (``route_class_override``) for a JSON route, whose body FastAPI would otherwise read whole."""

    class CappedRoute(APIRoute):
        def get_route_handler(self) -> Callable[[Request], Any]:
            handler = super().get_route_handler()

            async def handle(request: Request) -> Any:
                return await handler(capped(request, limit))

            return handle

    return CappedRoute


async def _read_part(item: Any, limit: int) -> bytes:
    """The part's bytes, read in chunks, refusing past *limit* without buffering the rest."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await item.read(_READ_CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail=f"image part over {limit} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


async def form_images(form: Any) -> list[bytes]:
    """Every multipart file part in the order it was sent (callers name them ``f1``, ``f2``, ...; the name isn't read).

    At most ``MAX_IMAGE_PARTS`` file parts, each at most ``MAX_PART_BYTES``, and ``MAX_UPLOAD_BYTES`` together.
    A larger upload is 413. Parts are read in chunks, so an over-size body is not held first.
    """
    blobs: list[bytes] = []
    total = 0
    seen = 0
    for _key, item in form.multi_items():
        if not hasattr(item, "read"):
            continue
        seen += 1
        if seen > MAX_IMAGE_PARTS:
            raise HTTPException(status_code=413, detail=f"more than {MAX_IMAGE_PARTS} image parts")
        blob = await _read_part(item, MAX_PART_BYTES)
        total += len(blob)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"upload over {MAX_UPLOAD_BYTES} bytes")
        blobs.append(blob)
    return blobs


def decode_bgr(data: bytes) -> Any:
    """Three-channel BGR in stored pixel order (no EXIF rotation).

    Every detector decodes the same way, so a caller can compare one detector's boxes with another's. Grayscale
    frames come back as three channels. Raises ``UnreadableImage`` for an empty part, one OpenCV can't decode, and
    one larger than ``MAX_PIXELS``.
    """
    import cv2  # noqa: PLC0415 - in the server extra
    import numpy as np  # noqa: PLC0415

    if not data:
        raise UnreadableImage("empty image")
    try:
        # cv2.error: a codec failing on corrupt data, or a header over OPENCV_IO_MAX_IMAGE_PIXELS
        mat = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error as exc:
        if (
            getattr(exc, "code", None) == cv2.Error.StsNoMem
        ):  # the server ran out of memory: a 500, not the caller's fault
            raise
        raise UnreadableImage(f"unreadable image (or over {MAX_PIXELS} pixels)") from exc
    if mat is None:
        raise UnreadableImage("unreadable image")
    if mat.shape[0] * mat.shape[1] > MAX_PIXELS:
        raise UnreadableImage(f"image over {MAX_PIXELS} pixels")
    return mat


def decode_all(images: list[bytes]) -> Iterator[Any]:
    """Every image decoded once now, so an unreadable one raises here; then the frames, one at a time, in order.

    The frames kept hold at most ``MAX_PIXELS`` between them. One past that is dropped after its check and decoded
    again when its turn comes, so a batch of small files can't unpack into many times one image's memory.
    """
    kept: list[Any] = []
    room = MAX_PIXELS
    for data in images:
        frame = decode_bgr(data)
        pixels = frame.shape[0] * frame.shape[1]
        kept.append(frame if pixels <= room else None)
        if pixels <= room:
            room -= pixels
    return (decode_bgr(data) if frame is None else frame for data, frame in zip(images, kept, strict=True))


class Resident:
    """One model: loads it, runs one inference at a time, and reports its state for ``/health``.

    *device* is where the loaded model lives. ``"cpu"`` images never unload; a ``"gpu"`` one can be unloaded (and
    woken) by argus-iris through the admin routes, and loads again on the next request. *release* runs after an
    unload, once the model is dropped (``gc`` and ``torch.cuda.empty_cache``); *memory* returns ``/health``'s ``gpu``
    block (cortex's ``ResidentGpu``), or None when it can't be read.

    *lease*, on a GPU image, holds a GPU lease (``argus_cortex.gpu``) around the startup load and around each request,
    including the load a request after an unload does, so argus-iris can make room first. It is taken inside the
    one-at-a-time lock: one request, one lease. ``wake`` takes none: argus-iris calls it, having made room itself. A
    lease that can't be had is ``NotReady`` (503), and the reason is kept.
    """

    def __init__(
        self,
        name: str,
        loader: Loader,
        info: dict[str, Any],
        *,
        device: Device = "cpu",
        release: Callable[[], None] | None = None,
        memory: Callable[[], dict[str, float] | None] | None = None,
        lease: Lease | None = None,
    ):
        self.name = name
        self.info = info
        self.device: Device = device
        self._loader = loader
        self._release = release
        self._memory = memory
        self._lease = lease
        self._model: Any = None
        self.state: State = "unloaded"
        self.error = ""
        self._lock = PriorityLock()  # one inference, or one unload, at a time; waiters by priority class
        self.admission = AsyncPriorityGate()  # /infer's place in line, taken before a worker thread
        self._load_lock = threading.Lock()  # one load at a time
        self._busy = 0
        self._busy_lock = threading.Lock()
        self._last_done: float | None = None
        self.log = logging.getLogger(f"argus_retina.{name.lower()}")

    def load(self) -> None:
        with self._load_lock:
            if self._model is not None:
                return
            self.state, self.error = "loading", ""
            try:
                model = self._loader()
            except Exception as exc:  # reported on /health; the server stays up to say so
                self.log.exception("%s failed to load", self.name)
                self.state, self.error = "error", f"{type(exc).__name__}: {exc}"[:500]
                return
            self._model = model
            # CPU images keep CUDA_VISIBLE_DEVICES empty; a GPU image's loader puts the model on the GPU or fails.
            self.state = self.device
            self._last_done = time.monotonic()
            self.log.info("%s loaded: %s", self.name, self.info)

    def _leased(self) -> AbstractContextManager[Any]:
        if self._lease is None:
            return nullcontext()
        try:
            return _Entered(self._lease())
        except Exception as exc:
            raise NotReady(f"no GPU lease for {self.name}: {exc}") from exc

    def load_leased(self) -> None:
        """``load`` under a GPU lease: the startup load.

        A lease that can't be had leaves the model unloaded, with the reason kept: the next request loads it under its
        own lease, once argus-iris has made room.
        """
        try:
            with self._leased():
                self.load()
        except NotReady as exc:
            self.log.warning("%s", exc)
            # A request may have had its own lease and loaded the model meanwhile: a loaded model stays as it is.
            with self._load_lock:
                # A request's own failed load keeps its reason: the refusal is not why the model is missing.
                if self._model is None and self.state != "error":
                    self.error = str(exc)[:500]
                    self.state = "unloaded"

    def start(self) -> threading.Thread:
        t = threading.Thread(target=self.load_leased, name=f"load-{self.name}", daemon=True)
        t.start()
        return t

    def run(self, work: Callable[[Any], Any], priority: str = DEFAULT_PRIORITY) -> Any:
        """``work(model)``, one call at a time. A GPU model unloaded by an admin loads again first.

        Waiting calls start highest *priority* class first, in arrival order within a class.

        Raises ``NotReady`` while the model is loading or failed to load, or when a GPU lease can't be had. A refused
        lease keeps its reason, and a model that is not loaded stays ``unloaded``, so ``/health`` says why. A GPU model
        that failed to load tries again on each request (a lease or out-of-memory failure passes once argus-iris makes
        room); a CPU one does not.
        """
        if priority not in PRIORITY_CLASSES:
            raise ValueError(f"unknown priority class {priority!r}")
        with self._busy_lock:
            self._busy += 1
        try:
            self._lock.acquire(priority)
            try:
                entered = False
                try:
                    with self._leased():
                        entered = True
                        if self._model is None and self.device == "gpu" and self.state in ("unloaded", "error"):
                            self.load()
                        model = self._model
                        if model is None:
                            raise NotReady(f"{self.name} is {self.state}")
                        # The lease was had, so a reason kept from an earlier refusal no longer applies.
                        self.error = ""
                        return work(model)
                except NotReady as exc:
                    # ``_leased`` refused before the body ran. A NotReady from the body (the model isn't there) keeps
                    # the state the load recorded; a startup load already in progress is left alone.
                    if not entered and self.state not in ("loading", "error"):
                        self.log.warning("%s", exc)
                        self.error = str(exc)[:500]
                        if self._model is None:
                            self.state = "unloaded"
                    elif not entered and self.state == "error":
                        # A failed load keeps its reason on /health: the refusal is not why the model is missing.
                        self.log.warning("%s", exc)
                    raise
            finally:
                self._lock.release()
        finally:
            with self._busy_lock:
                self._busy -= 1
                self._last_done = time.monotonic()

    def _queued(self) -> dict[str, int]:
        waiting, admitting = self._lock.waiting(), self.admission.waiting()
        return {c: waiting[c] + admitting[c] for c in PRIORITY_CLASSES}

    def detect(self, images: list[bytes], priority: str = DEFAULT_PRIORITY) -> list[list[dict[str, Any]]]:
        return self.run(lambda detect: detect(images), priority)

    @property
    def accepting(self) -> bool:
        """A request goes on to ``run``: the resident is ready, or it is a GPU model that failed to load, which ``run``
        tries to load again (a busy GPU or an out-of-memory load passes once argus-iris makes room). ``ready`` stays
        false for the latter, so the HEALTHCHECK still reports the failure."""
        return self.ready or (self.device == "gpu" and self.state == "error")

    @property
    def ready(self) -> bool:
        """A request would be served: the model is loaded, or (on a GPU image) unloaded and loads on demand."""
        return self.state in ("cpu", "gpu") or (self.device == "gpu" and self.state == "unloaded")

    def unload(self) -> bool:
        """Drop the model and free what it held. True when something was freed, False when it was already unloaded.

        A CPU image never unloads: the call returns False and the model stays, so the next request is still served.
        Raises ``Busy`` while work runs or waits, including a call that holds or waits at the admission gate, and
        ``NotReady`` while a GPU model is loading. A model that failed to load has nothing to free: it stays ``error``,
        with its reason, so ``/health`` still reports the failure.

        The state is ``unloaded`` before ``release`` runs. A failure there (``torch.cuda.empty_cache``) is logged; the
        model stays dropped, and the next request loads it again.
        """
        if self.device == "cpu":
            return False
        if not self._load_lock.acquire(blocking=False):
            raise NotReady(f"{self.name} is loading")
        try:
            if not self._lock.acquire(blocking=False):
                raise Busy(max(self._busy, 1))
            try:
                admitted = self.admission.in_flight()
                if (
                    self._busy or admitted
                ):  # a request waiting for the lock or the admission gate counts: it was accepted
                    raise Busy(max(self._busy, admitted))
                freed, self._model = self._model is not None, None
                if freed or self.state != "error":  # nothing freed from a failed load: its failure stays reported
                    self.state, self.error = "unloaded", ""
                if freed and self._release is not None:
                    try:
                        self._release()
                    except Exception:
                        self.log.exception("%s release failed", self.name)
            finally:
                self._lock.release()
        finally:
            self._load_lock.release()
        self.log.info("%s unloaded (freed: %s)", self.name, freed)
        return freed

    def wake(self) -> None:
        """Load the model now, if it isn't loaded. Raises ``Busy``, or ``NotReady`` when it is loading or fails.

        A CPU model that failed to load is not retried, as ``run`` does not retry it either.
        """
        if self._model is not None:
            return
        if self.state == "loading":
            raise NotReady(f"{self.name} is loading")
        if self.device == "cpu" and self.state == "error":
            # run() does not retry a failed CPU load; wake() must not open a second path that does.
            raise NotReady(
                f"{self.name} is {self.state}: {self.error}" if self.error else f"{self.name} is {self.state}"
            )
        if not self._lock.acquire(blocking=False):
            raise Busy(max(self._busy, 1))
        try:
            self.load()
        finally:
            self._lock.release()
        if self._model is None:
            raise NotReady(
                f"{self.name} is {self.state}: {self.error}" if self.error else f"{self.name} is {self.state}"
            )

    def health(self) -> dict[str, Any]:
        busy = self._busy > 0
        idle = None
        if not busy and self.state in ("cpu", "gpu") and self._last_done is not None:
            idle = round(time.monotonic() - self._last_done, 1)
        body: dict[str, Any] = {
            "resident_version": RESIDENT_VERSION,
            "model_state": self.state,
            "busy": busy,
            "idle_s": idle,
            "queued": self._queued(),
            "detector": self.name,
            "device": self.device,
            **self.info,
            "version": argus_retina.__version__,
            "commit": os.environ.get(COMMIT_ENV) or None,
        }
        if self._memory is not None:
            try:
                gpu = self._memory()
            except Exception:  # memory figures are a nicety; /health must still answer
                self.log.debug("reading GPU memory failed", exc_info=True)
                gpu = None
            if gpu:
                body["gpu"] = gpu
        if self.error:
            body["error"] = self.error
        return body

    def action_reply(self, unloaded: bool | None) -> dict[str, Any]:
        """``ResidentActionReply``: the state after an admin action."""
        return {"resident_version": "1.0", "status": "ok", "model_state": self.state, "unloaded": unloaded}


def coordinator_or_none(build: Callable[[], Any], log: logging.Logger) -> Any:
    """*build()*, the host's GPU coordinator, or None (logged) when the settings can't make one."""
    try:
        return build()
    except Exception:  # noqa: BLE001 - a bad setting must not stop the server; the first lease reports it too
        log.warning("no GPU coordinator from the ARGUS_GPU_* settings", exc_info=True)
        return None


def create_app(
    resident: Resident,
    *,
    load: bool = True,
    infer: bool = True,
    coordinator: Callable[[], Any] | None = None,
) -> FastAPI:
    """The FastAPI app around *resident*. ``load=False`` leaves loading to the caller (tests).

    ``infer=False`` leaves out ``POST /infer``, for an image that serves its own route (SingGuard). A GPU resident
    also gets the admin routes.

    *coordinator* returns the GPU coordinator the image leases from (``argus_cortex.gpu``). The app keeps the image's
    tenant registered with argus-iris while it serves (``gpu.aregistered``: at startup, again every few minutes, and
    signed off at shutdown), so the broker knows the resident before the first request and gets the admin token for
    ``/admin/*``. Nothing happens unless that coordinator is the broker (``ARGUS_GPU_BROKER_URL``), and a broker
    that is down never delays startup.
    """

    @asynccontextmanager
    async def lifespan(_app: FastAPI):  # type: ignore[no-untyped-def]
        if resident.device == "gpu":
            warn_if_admin_open(resident.log)
        if load:
            resident.start()
        gpu = coordinator_or_none(coordinator, resident.log) if coordinator is not None else None
        if gpu is None:
            yield
            return
        from argus_cortex.gpu import aregistered  # noqa: PLC0415 - its httpx is only in the GPU images

        async with aregistered(gpu):
            yield

    app = FastAPI(title=f"argus-retina {resident.name}", version=argus_retina.__version__, lifespan=lifespan)

    def own_fields() -> dict[str, Any]:
        body = resident.health()
        del body["version"]  # ServiceHealth's own field: install_health sets it, to the same value
        return body

    # async: answered on the event loop, so /infer calls queued on the threadpool can't starve the HEALTHCHECK.
    async def model_check() -> DependencyCheck:
        return DependencyCheck(ok=resident.ready, detail=None if resident.ready else resident.state)

    # No readiness=: that answers 503 while loading, and argus-iris and NudeNetClient.info() read this body then.
    # A model that is loading or failed is a failed check instead (status degraded, still 200). The check only reads
    # state, so it is not cached: status follows model_state at once.
    install_health(
        app,
        service=SERVICE,
        version=argus_retina.__version__,
        wire={"resident_version": RESIDENT_VERSION},
        checks={"model": model_check},
        extra=own_fields,
        build=os.environ.get(COMMIT_ENV) or None,
        check_ttl_s=0,
    )

    if infer:

        @app.post("/infer")
        async def infer_route(request: Request) -> dict[str, Any]:
            if not resident.accepting:
                raise HTTPException(status_code=503, detail=f"{resident.name} is {resident.state}")
            priority = request_priority(request)
            async with upload_form(request) as form:  # closes the spooled upload files
                images = await form_images(form)
            if not images:
                raise HTTPException(status_code=400, detail="expected multipart image fields (f1, ...)")
            await resident.admission.acquire(priority)
            try:
                prediction = await run_in_threadpool(resident.detect, images, priority)
            except UnreadableImage as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            except NotReady as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except Exception as exc:
                resident.log.exception("%s detect failed", resident.name)
                raise HTTPException(status_code=500, detail=f"{resident.name} detect failed") from exc
            finally:
                resident.admission.release()
            return {"prediction": prediction, "success": True}

    if resident.device == "gpu":
        add_admin_routes(app, resident)

    return app


def listen_host() -> str:
    """The address the server listens on, for the admin opt-out.

    An explicit ``--host`` wins, as it does for uvicorn: the images pass ``--host 0.0.0.0``, so there the opt-out never
    applies even if ``UVICORN_HOST`` is loopback. The last ``--host`` wins, as it does for uvicorn. A ``--host`` with no
    usable value is taken as ``0.0.0.0``, so the opt-out stays closed. Else ``UVICORN_HOST``. With neither, the address
    is taken to be ``0.0.0.0``, so the opt-out stays closed.
    """
    args = sys.argv[1:]
    host: str | None = None
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--host":
            if i + 1 < len(args) and not args[i + 1].startswith("-"):
                host = args[i + 1]
                i += 2
                continue
            return "0.0.0.0"
        if arg.startswith("--host="):
            value = arg.split("=", 1)[1]
            if not value:
                return "0.0.0.0"
            host = value
        i += 1
    if host is not None:
        return host
    # uvicorn's own variable, read where uvicorn reads it: a value only the suite file holds would not be its address.
    return os.environ.get("UVICORN_HOST", "0.0.0.0")


def lock_warning(env: Mapping[str, str] = os.environ) -> str | None:
    """Why the GPU lease's lock-file fallback would fail here, or None.

    The GPU images run as a non-root user, and Docker creates a missing bind-mount directory as root, mode 755, so the
    first lease that falls back to the host lock (the broker unreachable, say after a reboot) is refused. So is every
    lease in a directory any user can write (cortex 0.21 on). Said once at startup, naming the path, rather than only
    in the 503 of a later check (argus-retina#20).
    """
    # cortex's choice: ARGUS_GPU_COORDINATOR, else the broker when ARGUS_GPU_BROKER_URL is set.
    url = env.get("ARGUS_GPU_BROKER_URL", "").strip()
    coordinator = env.get("ARGUS_GPU_COORDINATOR", "").strip().lower() or ("broker" if url else "none")
    fallback = env.get("ARGUS_GPU_BROKER_FALLBACK", "lease").strip().lower() or "lease"
    if coordinator != "lease" and not (coordinator == "broker" and fallback == "lease"):
        return None
    path = env.get("ARGUS_GPU_LEASE_PATH", "").strip()
    if not path:
        from argus_cortex.gpu import default_lock_path  # noqa: PLC0415 - in the GPU images

        path = default_lock_path()
    lock = Path(path)
    allowed = env.get("ARGUS_GPU_ALLOW_OPEN_LOCK_DIR", "").strip().lower() in ("1", "true", "yes", "on")
    try:
        if not allowed and lock.parent.is_dir() and lock.parent.stat().st_mode & stat.S_IWOTH:
            problem = "is in a directory every local user can write"
        elif lock.parent.is_dir() and not os.access(lock.parent, os.X_OK):
            problem = f"can't be reached by uid {os.getuid()} (its directory isn't searchable)"
        elif lock.exists():
            if os.access(lock, os.R_OK | os.W_OK):
                return None
            problem = f"can't be opened by uid {os.getuid()}"
        else:
            # The lease makes a missing directory, so what has to be writable is the nearest one that is there.
            there = next((d for d in lock.parents if d.exists()), lock.parent)
            if os.access(there, os.W_OK | os.X_OK):
                return None
            fault = "isn't writable" if there == lock.parent else "is missing"
            problem = f"can't be created by uid {os.getuid()} (its directory {fault})"
    except PermissionError:
        problem = f"can't be reached by uid {os.getuid()} (its directory isn't searchable)"
    return (
        f"the GPU lease lock {lock} {problem}, so a lease that falls back to it will be refused: "
        "make the host's ARGUS_GPU_LOCK_DIR root:argus mode 3770 and join group 8120 (see the README)"
    )


def warn_if_admin_open(log: logging.Logger) -> bool:
    """Say loudly at startup that the development opt-out leaves the admin routes open. True when it does.

    The opt-out is still read on every request; this only makes it visible in the log.
    """
    from argus_cortex.auth import admin_insecure_refusal  # noqa: PLC0415 - CPU images serve no admin routes

    if declared.ADMIN_TOKEN.get() or admin_insecure_refusal(listen_host()) is not None:
        return False
    log.warning(
        "ARGUS_ADMIN_INSECURE=1 and ARGUS_ADMIN_TOKEN is not set: /admin/unload and /admin/wake answer anyone who "
        "can reach this port. For local development only."
    )
    return True


def add_admin_routes(app: FastAPI, resident: Resident) -> None:
    """``/admin/unload``, ``/admin/evict`` and ``/admin/wake`` (argus-cortex's resident contract).

    Cortex's evict moves a model to a CPU stage and keeps it warm; a GPU model on this server has none (a 4-bit
    bitsandbytes model can't move to the CPU). So ``/admin/evict`` refuses with 501 and changes nothing, rather than
    unloading under a name that promises a warm model, and a manifest declares only ``unload_path`` and ``warm_path``.
    """
    from argus_cortex.auth import admin_bearer  # noqa: PLC0415 - CPU images need no admin

    # The suite's rule (argus_cortex.auth): a set token is required, and without one the routes are closed (503) unless
    # the development opt-out holds, on loopback only. Read on every request, so a change needs no restart.
    admin = [Depends(admin_bearer(declared.ADMIN_TOKEN, listen_host=listen_host))]

    def act(action: Callable[[], bool | None]) -> Callable[[], Any]:
        async def route() -> Any:
            try:
                unloaded = await run_in_threadpool(action)
            except Busy as exc:
                body = {"resident_version": "1.0", "status": "busy", "active": exc.active}
                return JSONResponse(status_code=409, content=body)
            except NotReady as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            return resident.action_reply(unloaded)

        return route

    app.add_api_route("/admin/unload", act(resident.unload), methods=["POST"], dependencies=admin)

    async def evict() -> Any:
        raise HTTPException(
            status_code=501, detail=f"{resident.name} has no CPU stage to evict to: POST /admin/unload frees the card"
        )

    app.add_api_route("/admin/evict", evict, methods=["POST"], dependencies=admin)
    app.add_api_route("/admin/wake", act(resident.wake), methods=["POST"], dependencies=admin)


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
