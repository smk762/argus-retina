"""Tests never read a developer's suite file (argus_cortex.settings): set before any module reads a setting."""

import os

os.environ["ARGUS_ENV_FILE"] = "off"

import pytest  # noqa: E402
from hypothesis import settings as _hyp  # noqa: E402

# Property tests (hypothesis): CI runs a fixed set of examples, so a red run is the same run on a re-try and a green
# one doesn't hide a flake behind luck; a local run explores new ones. HYPOTHESIS_PROFILE=deep hunts (thousands of
# examples per test) when a parser, a decoder or the resident lifecycle changes.
_hyp.register_profile("ci", derandomize=True, deadline=None, print_blob=True, database=None)
_hyp.register_profile("dev", deadline=None)
_hyp.register_profile("deep", deadline=None, max_examples=3000)
_hyp.load_profile(os.environ.get("HYPOTHESIS_PROFILE") or ("ci" if os.environ.get("CI") else "dev"))


@pytest.fixture(autouse=True)
def _admin_routes_open(monkeypatch):
    """The admin routes are closed without ARGUS_ADMIN_TOKEN. Tests that aren't about that open them, as a developer
    would; the tests of the gate take the variable away again."""
    monkeypatch.delenv("ARGUS_ADMIN_TOKEN", raising=False)
    monkeypatch.setenv("ARGUS_ADMIN_INSECURE", "1")
    monkeypatch.setenv("UVICORN_HOST", "127.0.0.1")  # the opt-out counts on loopback only
    monkeypatch.setenv("ARGUS_PUBLISHED_BIND", "127.0.0.1")
