"""Isolated transport fixtures: no provider, agy, owner service or live MCP calls."""
import base64
import http.client
import json
import threading
import socket

import pytest

from agy_headless_bridge import rest_proxy

MODEL = "task/jieniuu8/gemini-4-neon-medium"
TASK_ID = "12345678-1234-4234-9234-123456789abc"
FILE_ID = "12345678-1234-4234-9234-123456789abd"


class Backend:
    remote = False

    def __init__(self):
        self.calls = []
        self.states = ["completed"]
        self.result = {"answer": "Hello ₹", "usage": {"input_tokens": 7, "output_tokens": 2}}

    def request(self, method, path, body=None):
        self.calls.append((method, path, body))
        if path == "/models":
            return {"models": [{"id": MODEL, "account": "jieniuu8", "model": "gemini-4-neon-medium"}]}
        if path == "/files":
            return {"id": FILE_ID, "sha256": "0" * 64, "bytes": len(base64.b64decode(body["data"]))}
        if method == "POST":
            return {"id": TASK_ID, "state": "awaiting_approval", "digest": "f" * 64}
        if method == "DELETE":
            return {"id": TASK_ID, "state": "cancelled"}
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        return {"id": TASK_ID, "state": state, "result": self.result if state == "completed" else None}


@pytest.fixture
def frontend(tmp_path):
    backend = Backend()
    with rest_proxy.make_server(0, "secret", client=backend, ledger_path=str(tmp_path / "state" / "ledger.sqlite"),
                                poll_interval=0.001, wait_timeout=2) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port, backend
        finally:
            server.shutdown()
            thread.join(3)


def call(frontend, body=None, method=None, path=None, **headers):
    port, _ = frontend
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=4)
    try:
        connection.request(method or ("POST" if body is not None else "GET"),
                           path or ("/v1/chat/completions" if body is not None else "/v1/models"),
                           json.dumps(body) if body is not None else None,
                           {"Authorization": "Bearer secret", "Content-Type": "application/json",
                            "Idempotency-Key": "request-1", **headers})
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def chat(**extra):
    return {"model": MODEL, "messages": [{"role": "user", "content": "Say hello"}], **extra}


def test_model_alias_and_actual_native_usage(frontend):
    status, _, raw = call(frontend)
    assert status == 200
    assert json.loads(raw)["data"][0]["id"] == MODEL
    status, headers, raw = call(frontend, chat())
    assert status == 200 and headers["X-Task-ID"] == TASK_ID
    reply = json.loads(raw)
    assert reply["choices"][0]["message"]["content"] == "Hello ₹"
    assert reply["usage"] == {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9}
    task = next(body["task"] for method, path, body in frontend[1].calls if path == "/tasks")
    assert task["prompt"] == "Say hello" and task["mode"] == "read"
    assert task["account"] == "jieniuu8"


@pytest.mark.parametrize("extra", [{"temperature": 0}, {"tools": []}, {"max_tokens": 1},
                                      {"n": True}, {"task": {"repo": "/etc"}},
                                      {"task": {"include": ["/etc/passwd"]}},
                                      {"task": {"mode": "propose"}}])
def test_unsupported_fields_rejected_before_submission(frontend, extra):
    assert call(frontend, chat(**extra))[0] == 400
    assert not any(path == "/tasks" for _, path, _ in frontend[1].calls)


def test_auth_origin_host_and_native_route_fail_closed(frontend):
    assert call(frontend, chat(), Authorization="")[0] == 401
    assert call(frontend, chat(), Origin="https://example.test")[0] == 403
    assert call(frontend, chat(), Host="attacker.test")[0] == 403
    assert call(frontend, {}, path=f"/v1/tasks/{TASK_ID}/approve")[0] == 404
    assert call(frontend, {}, path="/native/tasks")[0] == 404
    assert not frontend[1].calls


def test_requires_idempotency_key_and_rejects_changed_payload(frontend):
    assert call(frontend, chat(), **{"Idempotency-Key": ""})[0] == 400
    assert call(frontend, chat())[0] == 200
    assert call(frontend, chat())[0] == 200
    assert call(frontend, chat(messages=[{"role": "user", "content": "different"}]))[0] == 409
    assert len([x for x in frontend[1].calls if x[0] == "POST" and x[1] == "/tasks"]) == 2


def test_async_job_and_cancel_preserve_approval(frontend):
    body = {"model": MODEL, "prompt": "Review", "repo": "omp-web"}
    status, headers, raw = call(frontend, body, path="/v1/tasks")
    assert status == 202 and headers["X-Task-ID"] == TASK_ID
    assert json.loads(raw)["state"] == "awaiting_approval"
    assert call(frontend, method="DELETE", path=f"/v1/tasks/{TASK_ID}")[0] == 200
    assert frontend[1].calls[-1] == ("DELETE", f"/tasks/{TASK_ID}", None)


def test_stream_heartbeats_until_real_completion(frontend):
    frontend[1].states = ["awaiting_approval", "running", "completed"]
    status, headers, raw = call(frontend, chat(stream=True, stream_options={"include_usage": True}))
    assert status == 200 and headers["X-Task-ID"] == TASK_ID
    assert b": awaiting_approval" in raw and b": running" in raw
    events = [json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith("data: {")]
    assert events[0]["choices"][0]["delta"]["content"] == "Hello ₹"
    assert events[-1]["usage"]["total_tokens"] == 9
    assert raw.endswith(b"data: [DONE]\n\n")


def test_prior_instructions_are_context_not_native_overrides(frontend):
    call(frontend, chat(messages=[{"role": "system", "content": "Prior instruction"},
                                  {"role": "user", "content": "Actual task"}]))
    task = next(body["task"] for method, path, body in frontend[1].calls if path == "/tasks")
    assert task["prompt"] == "Actual task"
    assert "Prior instruction" in task["context"]
    assert "system" not in task


def test_data_image_uploaded_once_across_retry(frontend):
    image = base64.b64encode(b"\x89PNG\r\n\x1a\nfixture").decode()
    body = chat(messages=[{"role": "user", "content": [{"type": "text", "text": "Inspect"},
                  {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}}]}])
    assert call(frontend, body)[0] == 200
    assert call(frontend, body)[0] == 200
    assert len([x for x in frontend[1].calls if x[1] == "/files"]) == 1
    tasks = [x[2]["task"] for x in frontend[1].calls if x[1] == "/tasks"]
    assert tasks[0]["file_ids"] == tasks[1]["file_ids"] == [FILE_ID]


@pytest.mark.parametrize("url", ["https://example.test/a.png", "file:///tmp/a.png", "data:image/gif;base64,R0lG"])
def test_non_data_or_unsupported_images_rejected(frontend, url):
    body = chat(messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}])
    assert call(frontend, body)[0] == 400
    assert not any(x[1] in {"/tasks", "/files"} for x in frontend[1].calls)


def test_schema_requires_native_structured_output_and_validation(frontend):
    body = chat(response_format={"type": "json_schema", "json_schema": {"name": "answer", "strict": True,
                "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}}})
    frontend[1].result["structured_output"] = {"ok": True}
    assert json.loads(call(frontend, body)[2])["choices"][0]["message"]["content"] == '{"ok":true}'
    frontend[1].result["structured_output"] = {"ok": "not boolean"}
    assert call(frontend, body)[0] == 502
    del frontend[1].result["structured_output"]
    assert call(frontend, body)[0] == 502


def test_timeout_is_not_fake_answer(frontend):
    frontend[1].states = ["timed_out"]
    status, _, raw = call(frontend, chat())
    assert status == 504
    assert json.loads(raw)["error"]["task_id"] == TASK_ID


def test_unknown_usage_is_omitted(frontend):
    frontend[1].result["usage"] = {"input_tokens": True, "output_tokens": 1}
    assert "usage" not in json.loads(call(frontend, chat())[2])


def test_json_file_upload(frontend):
    body = {"filename": "note.txt", "mime": "text/plain", "data": base64.b64encode(b"hello").decode()}
    status, _, raw = call(frontend, body, path="/v1/files")
    assert status == 200
    assert json.loads(raw)["id"] == FILE_ID


def test_api_key_mandatory(tmp_path):
    with pytest.raises(ValueError):
        rest_proxy.make_server(0, "", ledger_path=str(tmp_path / "ledger.sqlite"))


@pytest.mark.parametrize("reference", ["https://example.test/schema", "file:///etc/passwd"])
def test_schema_cannot_resolve_external_resources(frontend, reference):
    body = chat(response_format={"type": "json_schema", "json_schema": {
        "name": "result", "schema": {"$ref": reference}}})
    assert call(frontend, body)[0] == 400
    assert not any(path == "/tasks" for _, path, _ in frontend[1].calls)


def test_chat_disconnect_cancels_the_exact_existing_job(frontend):
    port, backend = frontend
    backend.states = ["awaiting_approval"]
    cancelled = threading.Event()
    original = backend.request
    def request(method, path, body=None):
        value = original(method, path, body)
        if method == "DELETE":
            cancelled.set()
        return value
    backend.request = request
    body = json.dumps(chat(stream=True)).encode()
    connection = socket.create_connection(("127.0.0.1", port), timeout=3)
    connection.sendall((f"POST /v1/chat/completions HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n"
                        "Authorization: Bearer secret\r\nIdempotency-Key: disconnect-1\r\n"
                        f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n").encode() + body)
    received = b""
    while b": awaiting_approval" not in received:
        chunk = connection.recv(4096)
        assert chunk, "Connection ended before an approval-wait heartbeat"
        received += chunk
    connection.close()
    assert cancelled.wait(3)
    assert ("DELETE", f"/tasks/{TASK_ID}", None) in backend.calls


def test_retry_image_bindings_survive_adapter_ledger_restart(tmp_path):
    path = str(tmp_path / "private" / "ledger.sqlite")
    first = rest_proxy._Ledger(path)
    with first.lock:
        assert first.files("same-key", "same-digest") == []
        first.save("same-key", [FILE_ID])
    first.db.close()
    second = rest_proxy._Ledger(path)
    try:
        assert second.files("same-key", "same-digest") == [FILE_ID]
        with pytest.raises(rest_proxy.TaskClientError) as error:
            second.files("same-key", "different-digest")
        assert error.value.status == 409
    finally:
        second.db.close()


def test_multipart_file_upload(frontend):
    port, _ = frontend
    payload = (b"--boundary\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nuser_data\r\n"
               b"--boundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\"note.txt\"\r\n"
               b"Content-Type: text/plain\r\n\r\nhello\r\n--boundary--\r\n")
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        connection.request("POST", "/v1/files", payload, {"Authorization": "Bearer secret",
                           "Content-Type": "multipart/form-data; boundary=boundary"})
        response = connection.getresponse()
        assert response.status == 200
        assert json.loads(response.read())["filename"] == "note.txt"
    finally:
        connection.close()
