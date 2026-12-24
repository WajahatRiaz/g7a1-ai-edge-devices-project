import pytest
import requests

from a1_agent.client import LlamaServerClient


def test_server_error_text_reaches_the_session_error(monkeypatch):
    # llama-server explains a 400 (e.g. context overflow) in the body. The
    # runbook asks to disclose overflows, so the log must keep that text.
    class Reply:
        status_code = 400
        text = '{"error":{"type":"exceed_context_size_error","message":"the request exceeds the available context size"}}'

        def raise_for_status(self):
            raise requests.HTTPError("400 Client Error: Bad Request for url: x", response=self)

    monkeypatch.setattr(
        "a1_agent.client.requests.post",
        lambda url, json, timeout, stream=False: Reply(),
    )
    with pytest.raises(requests.HTTPError, match="exceeds the available context size"):
        LlamaServerClient().chat([])
