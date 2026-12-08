"""Upstream entrypoints stay independent of the fork's serve transport."""
from agy_headless_bridge import bridge

def test_serve_subcommand_dispatches_without_changing_normal_prompt(monkeypatch):
    from agy_headless_bridge import __main__, rest_proxy

    monkeypatch.setattr(rest_proxy, "main", lambda argv: 37 if argv == ["--port", "8080"] else 1)
    assert __main__.main(["serve", "--port", "8080"]) == 37
    monkeypatch.setattr(bridge, "run_result", lambda prompt, **kwargs: bridge.AgyResult(prompt))
    assert bridge.main(["serve"]) == 0
