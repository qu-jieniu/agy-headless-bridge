import json

import pytest

from agy_headless_bridge import task_client as tc

TASK_ID = "12345678-1234-4234-9234-123456789abc"


class Response:
    def __init__(self, value, status=200, headers=None):
        self.raw = value if isinstance(value, bytes) else json.dumps(value).encode()
        self.status = status
        self.headers = headers or {}
        self.fp = None
        self.closed = False

    def getheader(self, name, default=None):
        return self.headers.get(name, default)

    def read1(self, size):
        data, self.raw = self.raw[:size], self.raw[size:]
        return data

    def close(self):
        self.closed = True


class Connection:
    def __init__(self, response):
        self.response = response
        self.timeout = 1
        self.sock = None
        self.calls = []
        self.closed = False

    def request(self, *args):
        self.calls.append(args)

    def getresponse(self):
        return self.response

    def close(self):
        self.closed = True


@pytest.mark.parametrize("method,path", [("POST", f"/tasks/{TASK_ID}/approve"),
                                             ("POST", "/native/tasks"), ("GET", "/healthz"),
                                             ("GET", "/tasks/../models"), ("GET", "/tasks/not-uuid")])
def test_transport_allowlist_rejects_arbitrary_routes(method, path):
    with pytest.raises(tc.TaskClientError) as error:
        tc.UnixTaskClient("/not-used").request(method, path)
    assert error.value.status == 400


def test_unix_uses_owner_socket_only(monkeypatch):
    connection = Connection(Response({"models": []}))
    observed = []
    def factory(path, timeout):
        observed.append((path, timeout))
        return connection
    monkeypatch.setattr(tc, "_UnixConnection", factory)
    assert tc.UnixTaskClient("/scratch/service.sock").request("GET", "/models") == {"models": []}
    assert observed == [("/scratch/service.sock", 10)]
    assert connection.calls[0][:2] == ("GET", "/models")
    assert connection.closed


def test_oversize_and_private_upstream_errors_sanitized(monkeypatch):
    connection = Connection(Response(b"x" * (tc.MAX_RESPONSE + 1)))
    monkeypatch.setattr(tc, "_UnixConnection", lambda *args: connection)
    with pytest.raises(tc.TaskClientError) as error:
        tc.UnixTaskClient().request("GET", "/models")
    assert error.value.status == 502
    connection.response = Response({"error": {"code": "idempotency_conflict", "message": "/private/token"}}, status=409)
    with pytest.raises(tc.TaskClientError) as error:
        tc.UnixTaskClient().request("POST", "/tasks", {})
    assert error.value.status == 409 and "/private" not in str(error.value)


@pytest.mark.parametrize("url", ["http://example.test/mcp", "https://user:secret@example.test/mcp",
                                    "https://example.test/mcp#fragment", ""])
def test_remote_endpoint_validation(url):
    with pytest.raises(ValueError):
        tc.MCPTaskClient(url, "/not-used")


def remote(tmp_path, monkeypatch, names=None):
    token = tmp_path / "access-token"
    token.write_text("existing-contextforge-access-token\n")
    token.chmod(0o600)
    client = tc.MCPTaskClient("https://mcp.example.test/mcp", str(token))
    calls = []
    def rpc(method, params=None, notification=False):
        calls.append((method, params, notification))
        if method == "initialize":
            return {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}}}
        if method == "notifications/initialized":
            return {}
        if method == "tools/list":
            return {"tools": [{"name": name} for name in (names or ["omp_" + tool for tool in client._TOOLS])]}
        if params["name"].endswith(("gemini_task_models", "gemini-task-models")):
            return {"structuredContent": {"models": []}}
        return {"structuredContent": {"id": TASK_ID, "state": "awaiting_approval"}}
    monkeypatch.setattr(client, "_rpc", rpc)
    return client, calls


def test_remote_discovers_and_forwards_only_fixed_tools(tmp_path, monkeypatch):
    client, calls = remote(tmp_path, monkeypatch)
    client.request("POST", "/tasks", {"request_id": "same-id", "task": {"prompt": "Review", "mode": "read", "model": "gemini-4-neon-medium", "account": "jieniuu8"}})
    assert calls[-1][0] == "tools/call"
    assert calls[-1][1] == {"name": "omp_gemini_task_submit", "arguments": {
        "request_id": "same-id", "prompt": "Review", "model": "gemini-4-neon-medium", "account": "jieniuu8"}}
    client.request("GET", f"/tasks/{TASK_ID}")
    assert calls[-1][1] == {"name": "omp_gemini_task_status", "arguments": {"task_id": TASK_ID}}
    client.request("DELETE", f"/tasks/{TASK_ID}")
    assert calls[-1][1]["name"] == "omp_gemini_task_cancel"
    assert len([call for call in calls if call[0] == "initialize"]) == 1


def test_remote_ambiguous_names_fail_closed(tmp_path, monkeypatch):
    names = ["a_" + tool for tool in tc.MCPTaskClient._TOOLS] + ["b_gemini_task_submit"]
    client, _ = remote(tmp_path, monkeypatch, names)
    with pytest.raises(tc.TaskClientError) as error:
        client.request("GET", "/models")
    assert error.value.status == 503


def test_remote_token_permissions_and_symlink_refused(tmp_path):
    path = tmp_path / "token"
    path.write_text("secret")
    path.chmod(0o644)
    client = tc.MCPTaskClient("https://example.test/mcp", str(path))
    with pytest.raises(tc.TaskClientError):
        client._token()
    path.chmod(0o600)
    assert client._token() == "secret"
    link = tmp_path / "link"
    link.symlink_to(path)
    client.token_file = str(link)
    with pytest.raises(tc.TaskClientError):
        client._token()


def test_remote_upload_limit_prevents_call(tmp_path, monkeypatch):
    client, calls = remote(tmp_path, monkeypatch)
    with pytest.raises(tc.TaskClientError) as error:
        client.request("POST", "/files", {"filename": "x.png", "mime": "image/png", "data": "A" * (tc.REMOTE_UPLOAD_BASE64 + 1)})
    assert error.value.status == 413
    assert not any(call[0] == "tools/call" for call in calls)


def test_remote_conflict_and_terminal_error_are_different(tmp_path, monkeypatch):
    client, _ = remote(tmp_path, monkeypatch)
    client.request("GET", "/models")
    monkeypatch.setattr(client, "_rpc", lambda *args, **kwargs: {"isError": True, "content": [{"type": "text", "text": "Task conflict; inspect the existing task and reuse its original request ID."}]})
    with pytest.raises(tc.TaskClientError) as error:
        client.request("POST", "/tasks", {"request_id": "same-id", "task": {"prompt": "Review"}})
    assert error.value.status == 409
    job = {"id": TASK_ID, "state": "failed", "error": {"code": "task_failed", "message": "Sanitized"}}
    monkeypatch.setattr(client, "_rpc", lambda *args, **kwargs: {"structuredContent": job})
    assert client.request("GET", f"/tasks/{TASK_ID}") == job


def test_remote_auth_rejection_has_no_refresh_or_local_fallback(tmp_path, monkeypatch):
    token = tmp_path / "token"
    token.write_text("secret")
    token.chmod(0o600)
    connection = Connection(Response({}, status=401))
    monkeypatch.setattr(tc.http.client, "HTTPSConnection", lambda *args, **kwargs: connection)
    client = tc.MCPTaskClient("https://example.test/mcp", str(token))
    with pytest.raises(tc.TaskClientError) as error:
        client.request("GET", "/models")
    assert error.value.code == "mcp_authentication_failed"
    assert len(connection.calls) == 1
    assert connection.calls[0][3]["Authorization"] == "Bearer secret"
    assert connection.closed


def test_sse_response_is_read_until_matching_rpc_id():
    raw = b': heartbeat\n\ndata: {"jsonrpc":"2.0","method":"notifications/progress"}\n\ndata: {"jsonrpc":"2.0","id":3,"result":{"models":[]}}\n\n'
    response, actual = tc._response(Connection(Response(raw, headers={"Content-Type": "text/event-stream"})), 3)
    assert actual == raw


def test_empty_remote_selection_does_not_fall_back(monkeypatch):
    monkeypatch.setenv("AGY_BRIDGE_MCP_URL", "")
    with pytest.raises(ValueError):
        tc.configured_client()


@pytest.mark.parametrize("prefix", ["", "omp-"])
def test_actual_contextforge_slug_names_are_discovered(tmp_path, monkeypatch, prefix):
    names = ["omp-" + tool.replace("_", "-") for tool in tc.MCPTaskClient._TOOLS]
    client, calls = remote(tmp_path, monkeypatch, names)
    client.prefix = prefix
    assert client.request("GET", "/models") == {"models": []}
    assert calls[-1][1]["name"] == "omp-gemini-task-models"
    client.request("POST", "/tasks", {"request_id": "slug-request", "task": {"prompt": "Review", "mode": "read"}})
    assert calls[-1][1]["name"] == "omp-gemini-task-submit"
    client.request("GET", f"/tasks/{TASK_ID}")
    assert calls[-1][1]["name"] == "omp-gemini-task-status"
    client.request("DELETE", f"/tasks/{TASK_ID}")
    assert calls[-1][1]["name"] == "omp-gemini-task-cancel"
    client.request("POST", "/files", {"filename": "x.txt", "mime": "text/plain", "data": "aGVsbG8="})
    assert calls[-1][1]["name"] == "omp-gemini-task-upload"


def test_native_and_slug_forms_together_are_ambiguous(tmp_path, monkeypatch):
    names = ["omp-" + tool.replace("_", "-") for tool in tc.MCPTaskClient._TOOLS]
    names.append("omp-gemini_task_submit")
    client, _ = remote(tmp_path, monkeypatch, names)
    client.prefix = "omp-"
    with pytest.raises(tc.TaskClientError) as error:
        client.request("GET", "/models")
    assert error.value.status == 503


@pytest.mark.parametrize("headers,raw", [
    ({"Content-Length": str(tc.MAX_RESPONSE + 1)}, b""),
    ({"Content-Length": "invalid"}, b""),
    ({}, b"x" * (tc.MAX_RESPONSE + 1)),
])
def test_response_socket_closes_on_header_or_body_cap_failure(headers, raw):
    response = Response(raw, headers=headers)
    with pytest.raises(tc.TaskClientError):
        tc._response(Connection(response))
    assert response.closed
