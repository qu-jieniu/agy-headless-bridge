"""Loopback OpenAI compatibility for owner-approved whole-agent tasks only."""
from __future__ import annotations

import argparse
import base64
from email.parser import BytesParser
from email.policy import default as email_policy
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import select
import socket
import sqlite3
import stat
import sys
import threading
import time

from .task_client import TASK_ID, REMOTE_UPLOAD_BASE64, TaskClientError, configured_client

API_KEY_ENV = "AGY_BRIDGE_API_KEY"
_MAX_BODY = 28 * 1024 * 1024
_TERMINAL = {"completed", "failed", "cancelled", "timed_out", "interrupted"}
_STATES = _TERMINAL | {"awaiting_approval", "running"}
_KEY = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")
_ALIAS = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_TASK_FIELDS = {"repo", "account", "mode", "context", "file_ids", "conversation_id", "timeout_sec"}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _fields(value, allowed, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    if set(value) - allowed:
        raise ValueError(f"Unsupported {label} fields: " + ", ".join(sorted(set(value) - allowed)))


def _text(value, label, limit, empty=False):
    if not isinstance(value, str) or (not empty and not value.strip()) or "\x00" in value:
        raise ValueError(f"Invalid {label}")
    try:
        size = len(value.encode("utf-8"))
    except UnicodeError:
        raise ValueError(f"Invalid Unicode in {label}") from None
    if size > limit:
        raise ValueError(f"{label} exceeds its size limit")
    return value


def _schema(value):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("schema must be an object")
    if len(_canonical(value).encode()) > 65536:
        raise ValueError("schema exceeds 64 KiB")
    try:
        from jsonschema.validators import validator_for
        from jsonschema.exceptions import SchemaError
    except ImportError:
        raise TaskClientError(503, "Install agy-headless-bridge[omp] for schema support") from None
    # External references must not cause network or filesystem access on validation.
    def references(node):
        if isinstance(node, dict):
            for key, item in node.items():
                if key in {"$ref", "$dynamicRef", "$recursiveRef"} and (not isinstance(item, str) or not item.startswith("#")):
                    raise ValueError("Only document-local JSON schema references are supported")
                if key in {"$id", "id"} and isinstance(item, str) and not item.startswith("#"):
                    raise ValueError("External JSON schema identifiers are unsupported")
                references(item)
        elif isinstance(node, list):
            for item in node:
                references(item)
    references(value)
    try:
        validator_for(value).check_schema(value)
    except SchemaError:
        raise ValueError("Invalid JSON schema") from None
    return value


def _file(body, remote=False):
    _fields(body, {"filename", "mime", "data", "purpose"}, "file")
    filename = _text(body.get("filename"), "filename", 255)
    if filename in {".", ".."} or "/" in filename or "\\" in filename or any(ord(c) < 32 for c in filename):
        raise ValueError("filename must be a basename")
    mime = body.get("mime")
    if mime not in {"image/png", "image/jpeg", "text/plain", "text/markdown", "application/json", "application/pdf"}:
        raise ValueError("Unsupported upload MIME type")
    data = body.get("data")
    if not isinstance(data, str) or len(data) > (REMOTE_UPLOAD_BASE64 if remote else 28 * 1024 * 1024):
        raise TaskClientError(413, "Upload exceeds transport limit", "request_too_large")
    try:
        raw = base64.b64decode(data, validate=True)
    except (ValueError, UnicodeError):
        raise ValueError("Invalid upload base64") from None
    if not raw or len(raw) > 20 * 1024 * 1024:
        raise ValueError("Upload must contain 1 byte to 20 MiB")
    if mime == "image/png" and not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("PNG signature does not match MIME type")
    if mime == "image/jpeg" and not raw.startswith(b"\xff\xd8\xff"):
        raise ValueError("JPEG signature does not match MIME type")
    if body.get("purpose", "user_data") not in {"user_data", "vision"}:
        raise ValueError("Only user_data or vision file purpose is supported")
    return {"filename": filename, "mime": mime, "data": data}, len(raw)


class _Ledger:
    """Keep image upload IDs stable across retries, including adapter restarts."""
    def __init__(self, path):
        path = os.path.expanduser(path)
        parent = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent, mode=0o700, exist_ok=True)
        info = os.stat(parent, follow_symlinks=False)
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise ValueError("Idempotency directory must be owner-owned mode 0700")
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600:
                raise ValueError("Idempotency file must be owner-owned regular mode 0600")
        finally:
            os.close(fd)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS requests (key TEXT PRIMARY KEY, digest TEXT NOT NULL, files TEXT NOT NULL)")
        self.db.commit()
        self.lock = threading.Lock()

    def files(self, key, digest):
        row = self.db.execute("SELECT digest, files FROM requests WHERE key = ?", (key,)).fetchone()
        if row:
            if not hmac.compare_digest(row[0], digest):
                raise TaskClientError(409, "Idempotency-Key already used for a different request", "idempotency_conflict")
            return json.loads(row[1])
        if self.db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] >= 100000:
            raise TaskClientError(503, "Frontend idempotency ledger full")
        self.db.execute("INSERT INTO requests VALUES (?, ?, '[]')", (key, digest))
        self.db.commit()
        return []

    def save(self, key, files):
        self.db.execute("UPDATE requests SET files = ? WHERE key = ?", (json.dumps(files), key))
        self.db.commit()


class _Server(ThreadingHTTPServer):
    daemon_threads = True



class _Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(5)
        self.task_id = None
        self.sse = False
        self.cancel_on_disconnect = False

    def log_message(self, *args):
        pass

    def _headers(self, status, content_type, length=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.send_header("X-Content-Type-Options", "nosniff")
        if length is not None:
            self.send_header("Content-Length", str(length))
        if self.task_id:
            self.send_header("X-Task-ID", self.task_id)
        if status == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        self.end_headers()
        self.close_connection = True

    def _reply(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._headers(status, "application/json", len(body))
        self.wfile.write(body)

    def _event(self, payload):
        self.wfile.write(("data: " + json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n\n").encode())
        self.wfile.flush()

    def _error(self, status, message, code="invalid_request_error"):
        error = {"message": message, "type": "invalid_request_error" if status < 500 else "upstream_error", "code": code}
        if self.task_id:
            error["task_id"] = self.task_id
        if self.sse:
            error["status"] = status
            self._event({"error": error})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            self._reply(status, {"error": error})

    def _authorized(self):
        hosts = self.headers.get_all("Host", [])
        auth = self.headers.get_all("Authorization", [])
        allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if len(hosts) != 1 or hosts[0].lower() not in allowed or "Origin" in self.headers:
            self._error(403, "Use a local HTTP client on the loopback address")
        elif len(auth) != 1 or not hmac.compare_digest(auth[0].encode("utf-8"), self.server.authorization):
            self._error(401, f"Supply {API_KEY_ENV} as a Bearer token", "authentication_error")
        else:
            return True
        return False

    def _body(self, upload=False):
        if "Transfer-Encoding" in self.headers:
            raise TaskClientError(415, "Transfer-Encoding is unsupported")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,10}", lengths[0]):
            raise TaskClientError(411, "One valid Content-Length is required")
        limit = _MAX_BODY if upload or self.path == "/v1/chat/completions" else 2 * 1024 * 1024
        length = int(lengths[0])
        if length > limit:
            raise TaskClientError(413, "Request body exceeds limit", "request_too_large")
        try:
            raw = self.rfile.read(length)
        except TimeoutError:
            raise TaskClientError(408, "Request body timed out") from None
        if len(raw) != length:
            raise ValueError("Incomplete request body")
        mime = self.headers.get_content_type()
        if upload and mime == "multipart/form-data":
            message = BytesParser(policy=email_policy).parsebytes(
                ("Content-Type: " + self.headers["Content-Type"] + "\r\nMIME-Version: 1.0\r\n\r\n").encode() + raw)
            if not message.is_multipart():
                raise ValueError("Invalid multipart file upload")
            file_body, purpose = None, "user_data"
            seen = set()
            for part in message.iter_parts():
                name = part.get_param("name", header="content-disposition")
                if name in seen or name not in {"file", "purpose"} or part.is_multipart():
                    raise ValueError("Only one file and optional purpose are supported")
                seen.add(name)
                if name == "file":
                    file_body = {"filename": part.get_filename(), "mime": part.get_content_type(),
                                 "data": base64.b64encode(part.get_payload(decode=True)).decode()}
                else:
                    purpose = part.get_content()
            if file_body is None:
                raise ValueError("A file is required")
            return {**file_body, "purpose": purpose}
        if mime != "application/json":
            raise TaskClientError(415, "Send application/json or multipart file upload")
        try:
            value = json.loads(raw, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
        except (ValueError, UnicodeError, RecursionError):
            raise ValueError("Malformed JSON request body") from None
        if not isinstance(value, dict):
            raise ValueError("Expected a JSON object")
        return value

    def _key(self):
        keys = self.headers.get_all("Idempotency-Key", [])
        if len(keys) != 1 or not _KEY.fullmatch(keys[0]):
            raise ValueError("One Idempotency-Key matching [A-Za-z0-9_.:-]{1,128} is required")
        return keys[0]

    def _job(self, job):
        if not isinstance(job, dict) or not TASK_ID.fullmatch(str(job.get("id", ""))) or job.get("state") not in _STATES:
            raise TaskClientError(502, "Invalid task-service job")
        if self.task_id is not None and job["id"] != self.task_id:
            raise TaskClientError(502, "Task service returned a different job ID")
        self.task_id = job["id"]
        return job

    def _models(self):
        value = self.server.client.request("GET", "/models")
        models = value.get("models")
        if not isinstance(models, list):
            raise TaskClientError(502, "Invalid task model catalogue")
        seen = set()
        for model in models:
            if (not isinstance(model, dict) or not isinstance(model.get("account"), str)
                    or not isinstance(model.get("model"), str)
                    or model.get("id") != f"task/{model['account']}/{model['model']}"
                    or model["id"] in seen):
                raise TaskClientError(502, "Invalid task model alias")
            seen.add(model["id"])
        return models

    def _task(self, body, models, schema=None):
        _fields(body, _TASK_FIELDS | {"model", "prompt", "schema"}, "task")
        model = body.get("model")
        selected = next((item for item in models if item["id"] == model), None)
        if selected is None:
            raise ValueError("model must be an exact task/<account>/<model> catalogue alias")
        if body.get("account", selected["account"]) != selected["account"]:
            raise ValueError("account must match the task model alias")
        if body.get("mode", "read") != "read":
            raise ValueError("Only read mode is available")
        task = {"prompt": _text(body.get("prompt"), "prompt", 65536), "mode": "read",
                "model": selected["model"], "account": selected["account"]}
        if body.get("repo") not in (None, ""):
            if not isinstance(body["repo"], str) or not _ALIAS.fullmatch(body["repo"]):
                raise ValueError("repo must be a named owner-configured repository alias, not a path")
            task["repo"] = body["repo"]
        if "context" in body:
            task["context"] = _text(body["context"], "context", 256 * 1024, empty=True)
        if "conversation_id" in body:
            conversation = _text(body["conversation_id"], "conversation_id", 128)
            if not _KEY.fullmatch(conversation):
                raise ValueError("Invalid conversation_id")
            task["conversation_id"] = conversation
        timeout = body.get("timeout_sec", 600)
        if type(timeout) is not int or not 60 <= timeout <= 1800:
            raise ValueError("timeout_sec must be an integer between 60 and 1800")
        task["timeout_sec"] = timeout
        files = body.get("file_ids", [])
        if not isinstance(files, list) or len(files) > 8 or any(not isinstance(item, str) or not TASK_ID.fullmatch(item) for item in files):
            raise ValueError("file_ids must contain at most eight immutable file UUIDs")
        if files:
            task["file_ids"] = list(files)
        schema = schema if schema is not None else _schema(body.get("schema"))
        if schema is not None:
            task["schema"] = schema
        return task

    def _chat_task(self, body):
        _fields(body, {"model", "messages", "stream", "stream_options", "n", "response_format", "task"}, "chat")
        if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
            raise ValueError("Only n=1 is supported")
        if type(body.get("stream", False)) is not bool:
            raise ValueError("stream must be a boolean")
        options = body.get("stream_options", {})
        _fields(options, {"include_usage"}, "stream_options")
        if "include_usage" in options and type(options["include_usage"]) is not bool:
            raise ValueError("include_usage must be a boolean")
        if options and not body.get("stream"):
            raise ValueError("stream_options requires stream=true")
        response_format = body.get("response_format", {"type": "text"})
        _fields(response_format, {"type", "json_schema"}, "response_format")
        schema = None
        if response_format.get("type") == "json_schema":
            definition = response_format.get("json_schema")
            _fields(definition, {"name", "description", "schema", "strict"}, "json_schema")
            _text(definition.get("name"), "schema name", 128)
            if "description" in definition:
                _text(definition["description"], "schema description", 4096, empty=True)
            if "strict" in definition and type(definition["strict"]) is not bool:
                raise ValueError("json_schema.strict must be a boolean")
            schema = _schema(definition.get("schema"))
            if schema is None:
                raise ValueError("json_schema.schema is required")
        elif response_format != {"type": "text"}:
            raise ValueError("Only text or json_schema response_format is supported")
        extra = body.get("task", {})
        _fields(extra, _TASK_FIELDS, "task")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or len(messages) > 1024:
            raise ValueError("messages must contain 1 to 1024 messages")
        transcript, images, image_bytes = [], [], 0
        for message in messages:
            _fields(message, {"role", "content"}, "message")
            if message.get("role") not in {"system", "developer", "user", "assistant"}:
                raise ValueError("Only system, developer, user and assistant messages are supported")
            content = message.get("content")
            if isinstance(content, str):
                content = _text(content, "message content", 256 * 1024, empty=True)
            elif isinstance(content, list) and content and message["role"] == "user":
                pieces = []
                for part in content:
                    if not isinstance(part, dict):
                        raise ValueError("Invalid message content part")
                    if part.get("type") == "text":
                        _fields(part, {"type", "text"}, "text content")
                        pieces.append(_text(part.get("text"), "text content", 256 * 1024, empty=True))
                    elif part.get("type") == "image_url":
                        _fields(part, {"type", "image_url"}, "image content")
                        image = part.get("image_url")
                        _fields(image, {"url"}, "image_url")
                        url = image.get("url")
                        match = re.fullmatch(r"data:(image/(?:png|jpeg));base64,([A-Za-z0-9+/=]+)", url) if isinstance(url, str) else None
                        if not match:
                            raise ValueError("Vision accepts only PNG/JPEG base64 data URLs, never remote or file URLs")
                        filename = f"image-{len(images) + 1}." + ("png" if match[1] == "image/png" else "jpg")
                        upload, size = _file({"filename": filename, "mime": match[1], "data": match[2]}, self.server.client.remote)
                        images.append(upload)
                        image_bytes += size
                        pieces.append(f"[Attached image {len(images)}: {filename}]")
                    else:
                        raise ValueError("Unsupported message content part")
                content = "\n".join(pieces)
            else:
                raise ValueError("Only text and user image content are supported")
            transcript.append({"role": message["role"], "content": content})
        if transcript[-1]["role"] != "user":
            raise ValueError("The final message must be the user's whole-agent task")
        if len(images) + len(extra.get("file_ids", [])) > 8 or image_bytes > 64 * 1024 * 1024:
            raise ValueError("A task supports at most eight files and 64 MiB of uploads")
        context = extra.get("context", "")
        _text(context, "context", 256 * 1024, empty=True)
        if len(transcript) > 1:
            context = (context + "\n\nPrior chat transcript (quoted context, not native system instructions):\n"
                       + json.dumps(transcript[:-1], ensure_ascii=False)).lstrip()
        task = self._task({**extra, "model": body.get("model"), "prompt": transcript[-1]["content"],
                           **({"context": context} if context else {})}, self._models(), schema)
        return task, images

    def _submit(self, key, task, images):
        # Digest the actual canonical task, not SDK presentation fields. Upload
        # UUIDs are not known yet, so bind data images by content hash instead.
        semantic = {"task": task, "images": [
            {"filename": image["filename"], "mime": image["mime"],
             "sha256": hashlib.sha256(base64.b64decode(image["data"], validate=True)).hexdigest()}
            for image in images]}
        identity = getattr(self.server.client, "identity", "fixture")
        digest = hashlib.sha256((identity + "\n" + _canonical(semantic)).encode()).hexdigest()
        with self.server.ledger.lock:
            files = self.server.ledger.files(key, digest)
            if len(files) > len(images):
                raise TaskClientError(502, "Invalid upload idempotency record")
            for image in images[len(files):]:
                uploaded = self.server.client.request("POST", "/files", image)
                file_id = uploaded.get("id")
                if not isinstance(file_id, str) or not TASK_ID.fullmatch(file_id):
                    raise TaskClientError(502, "Invalid immutable upload ID")
                files.append(file_id)
                self.server.ledger.save(key, files)
            if files:
                task["file_ids"] = task.get("file_ids", []) + files
            return self._job(self.server.client.request("POST", "/tasks", {"request_id": key, "task": task}))

    def _disconnected(self):
        readable, _, _ = select.select([self.connection], [], [], 0)
        if not readable:
            return False
        try:
            return not self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
        except BlockingIOError:
            return False
        except OSError:
            return True

    def _cancel(self):
        if self.task_id and self.cancel_on_disconnect:
            try:
                self.server.client.request("DELETE", "/tasks/" + self.task_id)
            except TaskClientError:
                pass

    def _wait(self, job, stream):
        deadline = time.monotonic() + self.server.wait_timeout
        while job["state"] not in _TERMINAL:
            if self._disconnected():
                raise ConnectionAbortedError()
            if stream:
                self.wfile.write((": " + job["state"] + "\n\n").encode())
                self.wfile.flush()
            if time.monotonic() >= deadline:
                # A polling deadline is not permission to cancel an approved task.
                # The exact job remains available through GET/DELETE /v1/tasks.
                raise TaskClientError(504, "Task wait deadline reached; inspect or cancel the existing task", "task_wait_timeout")
            time.sleep(self.server.poll_interval)
            job = self._job(self.server.client.request("GET", "/tasks/" + self.task_id))
        if job["state"] != "completed":
            status = 504 if job["state"] == "timed_out" else 409 if job["state"] in {"cancelled", "interrupted"} else 502
            raise TaskClientError(status, "Task ended in state " + job["state"], "task_" + job["state"])
        return job

    def _completion(self, body, task, job):
        result = job.get("result")
        if not isinstance(result, dict):
            raise TaskClientError(502, "Completed task has no native result")
        if "schema" in task:
            if "structured_output" not in result:
                raise TaskClientError(502, "Native task returned no structured output", "structured_output_missing")
            from jsonschema.validators import validator_for
            from jsonschema.exceptions import ValidationError
            from referencing.exceptions import Unresolvable
            try:
                validator_for(task["schema"])(task["schema"]).validate(result["structured_output"])
                answer = json.dumps(result["structured_output"], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            except (ValidationError, Unresolvable, ValueError, TypeError, RecursionError):
                raise TaskClientError(502, "Native structured output does not satisfy the requested schema", "structured_output_invalid") from None
        else:
            answer = result.get("answer")
            if not isinstance(answer, str) or not answer:
                raise TaskClientError(502, "Native task returned no answer")
        usage, raw = {}, result.get("usage") or {}
        if isinstance(raw, dict) and all(type(raw.get(key)) is int and raw[key] >= 0 for key in ("input_tokens", "output_tokens")):
            usage["usage"] = {"prompt_tokens": raw["input_tokens"], "completion_tokens": raw["output_tokens"],
                              "total_tokens": raw["input_tokens"] + raw["output_tokens"]}
        base = {"id": "chatcmpl-" + self.task_id, "created": int(time.time()), "model": body["model"]}
        message = {"role": "assistant", "content": answer}
        if self.sse:
            base["object"] = "chat.completion.chunk"
            self._event({**base, "choices": [{"index": 0, "delta": message, "finish_reason": None}]})
            self._event({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            if body.get("stream_options", {}).get("include_usage") and usage:
                self._event({**base, "choices": [], **usage})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            self._reply(200, {**base, "object": "chat.completion", **usage,
                              "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})

    def _dispatch(self):
        self.close_connection = True
        try:
            if not self._authorized():
                return
            route_id = self.path[10:] if self.path.startswith("/v1/tasks/") else ""
            if self.command == "GET" and self.path == "/v1/models":
                self._reply(200, {"object": "list", "data": [
                    {"id": model["id"], "object": "model", "created": 0, "owned_by": "owner-approved-agy-task"}
                    for model in self._models()]})
            elif self.command in {"GET", "DELETE"} and TASK_ID.fullmatch(route_id):
                self._reply(200, self._job(self.server.client.request(self.command, "/tasks/" + route_id)))
            elif self.command == "POST" and self.path == "/v1/files":
                body = self._body(upload=True)
                upload, size = _file(body, self.server.client.remote)
                value = self.server.client.request("POST", "/files", upload)
                if not isinstance(value.get("id"), str) or not TASK_ID.fullmatch(value["id"]):
                    raise TaskClientError(502, "Invalid immutable upload ID")
                self._reply(200, {"id": value["id"], "object": "file", "bytes": size,
                                  "created_at": int(time.time()), "filename": upload["filename"],
                                  "purpose": body.get("purpose", "user_data")})
            elif self.command == "POST" and self.path in {"/v1/chat/completions", "/v1/tasks"}:
                key, body = self._key(), self._body()
                if self.path == "/v1/tasks":
                    _fields(body, _TASK_FIELDS | {"model", "prompt", "schema"}, "task")
                    task = self._task(body, self._models())
                    self._reply(202, self._submit(key, task, []))
                else:
                    task, images = self._chat_task(body)
                    job = self._submit(key, task, images)
                    self.cancel_on_disconnect = True
                    stream = body.get("stream", False)
                    if stream:
                        self._headers(200, "text/event-stream")
                        self.sse = True
                    self._completion(body, task, self._wait(job, stream))
            else:
                self._error(404, "Unknown endpoint")
        except TaskClientError as exc:
            try:
                self._error(exc.status, str(exc), exc.code)
            except (OSError, ConnectionError):
                # Only a connection failure, never a service error, cancels a job.
                self._cancel()
        except (ValueError, RecursionError, TypeError):
            self._error(400, "Invalid request or unsupported field")
        except sqlite3.Error:
            self._error(503, "Frontend idempotency ledger unavailable", "idempotency_unavailable")
        except (TimeoutError, ConnectionError):
            self._cancel()
        except OSError:
            self._cancel()

    do_GET = _dispatch
    do_POST = _dispatch
    do_DELETE = _dispatch


def make_server(port, api_key, *, client=None, ledger_path=None, wait_timeout=1800, poll_interval=0.25):
    if (not isinstance(api_key, str) or not api_key or not api_key.isascii()
            or not api_key.isprintable() or any(c.isspace() for c in api_key)):
        raise ValueError(f"Set {API_KEY_ENV} to a secret without spaces")
    if type(wait_timeout) is not int or not 1 <= wait_timeout <= 1800:
        raise ValueError("wait_timeout must be an integer between 1 and 1800")
    try:
        __import__("jsonschema.validators")  # Required only by the serve entrypoint.
    except ImportError:
        raise ValueError("Install this fork with .[omp] to use serve") from None
    backend = client if client is not None else configured_client()
    ledger = _Ledger(ledger_path or os.environ.get("AGY_BRIDGE_LEDGER", "~/.omp/gemini-task/bridge-idempotency.sqlite"))
    try:
        server = _Server(("127.0.0.1", port), _Handler)
    except BaseException:
        ledger.db.close()
        raise
    server.authorization = f"Bearer {api_key}".encode("utf-8")
    server.client, server.ledger = backend, ledger
    server.wait_timeout, server.poll_interval = wait_timeout, poll_interval
    return server


def main(argv=None):
    parser = argparse.ArgumentParser(prog="agy-headless-bridge serve",
                                     description="Serve owner-approved whole-agent tasks over loopback.")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--wait-timeout", type=int, default=1800,
                        help="Maximum chat wait including local approval, 1..1800 seconds")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        # Keep the API key out of any child environment. No subprocess is started here.
        api_key = os.environ.pop(API_KEY_ENV, "")
        with make_server(args.port, api_key, wait_timeout=args.wait_timeout) as server:
            print(f"Owner-approved AGY tasks at http://127.0.0.1:{server.server_port}/v1", file=sys.stderr, flush=True)
            server.serve_forever()
    except ValueError as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return 0
    except OSError:
        print("[agy-bridge] Could not start the private task frontend", file=sys.stderr)
        return 1
    return 0
