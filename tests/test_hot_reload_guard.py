"""Regression check for Streamlit hot-reload of the matcher module."""

import importlib
import inspect
from pathlib import Path

import judex.matcher as matcher_module
from streamlit.testing.v1 import AppTest


def test_app_reloads_stale_matcher_module(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("JUDEX_DB_PATH", str(tmp_path / "guard.db"))

    def stale_init(
        self,
        sections=matcher_module.SECTIONS,
        approved_examples=(),
        curated_examples=(),
        profile=None,
    ) -> None:
        pass

    patched_class = matcher_module.BNSMatcher
    original_init = patched_class.__init__
    patched_class.__init__ = stale_init
    try:
        at = AppTest.from_file("app.py", default_timeout=60)
        at.run()
        assert not at.exception
        assert "curated_signature" in inspect.signature(
            matcher_module.BNSMatcher.__init__
        ).parameters
    finally:
        # Restore the exact class object patched here; other test modules may
        # already hold references to it from collection time.
        patched_class.__init__ = original_init
        importlib.reload(matcher_module)
