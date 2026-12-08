"""Private task-service transports; never starts agy or obtains provider credentials."""
from __future__ import annotations

import http.client
import json
import os
import re
import socket
import stat
import threading
import time
from urllib.parse import urlsplit

MAX_RESPONSE = 1024 * 1024
TASK_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z")
REMOTE_UPLOAD_BASE64 = 512 * 1024


class TaskClientError(Exception):
    def __init__(self, status, message, code="task_service_error"):
        super().__init__(message)
        self.status = status
        self.code = code


def _route(method, path):
    if (method, path) in {("GET", "/models"), ("POST", "/tasks"), ("POST", "/files")}:
        return
    if method in {"GET", "DELETE"} and path.startswith("/tasks/") and TASK_ID.fullmatch(path[7:]):
        return
    raise TaskClientError(400, "Unsupported task-service route", "invalid_request")


def _json(raw):
    try:
        value = json.loads(raw)
    except (ValueError, UnicodeError, RecursionError):
        raise TaskClientError(502, "Invalid task-service response") from None
    if not isinstance(value, dict):
        raise TaskClientError(502, "Invalid task-service response")
    return value


def _response(connection, rpc_id=None):
    response = connection.getresponse()
    try:
        length = response.getheader("Content-Length")
        if length is not None:
            try:
                if int(length) < 0 or int(length) > MAX_RESPONSE:
                    raise ValueError()
            except ValueError:
                raise TaskClientError(502, "Task-service response exceeds limit") from None
        deadline = time.monotonic() + connection.timeout
        raw = bytearray()
        is_sse = response.getheader("Content-Type", "").split(";")[0] == "text/event-stream"
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError()
            # HTTP/1.0 may detach connection.sock as soon as headers arrive.
            sock = connection.sock
            if sock is None:
                sock = getattr(getattr(response.fp, "raw", None), "_sock", None)
            if sock is not None:
                sock.settimeout(remaining)
            chunk = response.read1(min(65536, MAX_RESPONSE + 1 - len(raw)))
            if not chunk:
                break
            raw.extend(chunk)
            if len(raw) > MAX_RESPONSE:
                raise TaskClientError(502, "Task-service response exceeds limit")
            if is_sse and rpc_id is not None:
                # Return on the matching response even if SSE stays open.
                text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
                for event in text.split("\n\n")[:-1]:
                    data = "\n".join(line[5:].lstrip() for line in event.splitlines() if line.startswith("data:"))
                    if data and _json(data).get("id") == rpc_id:
                        return response, bytes(raw)
        return response, bytes(raw)
    finally:
        # HTTPResponse may own a detached HTTP/1.0 socket. Connection.close()
        # alone cannot release it on a cap failure or an early SSE return.
        response.close()


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        try:
            self.sock.connect(self.path)
        except BaseException:
            self.sock.close()
            raise


class UnixTaskClient:
    """One bounded owner-only Unix HTTP request per operation."""
    remote = False

    def __init__(self, socket_path=None):
        self.socket_path = os.path.expanduser(socket_path or os.environ.get(
            "GEMINI_TASK_SOCKET", "~/.omp/gemini-task/service.sock"))
        self.identity = "unix:" + os.path.abspath(self.socket_path)

    def request(self, method, path, body=None):
        _route(method, path)
        connection = _UnixConnection(self.socket_path, 15 if method == "DELETE" else 10)
        try:
            encoded = json.dumps(body, allow_nan=False).encode() if body is not None else None
            limit = 28 * 1024 * 1024 if path == "/files" else 2 * 1024 * 1024
            if encoded is not None and len(encoded) > limit:
                raise TaskClientError(413, "Task-service request exceeds limit", "request_too_large")
            connection.request(method, path, encoded, {"Content-Type": "application/json", "Host": "localhost"})
            response, raw = _response(connection)
            value = _json(raw)
            if not 200 <= response.status < 300:
                error = value.get("error", {})
                code = error.get("code", "task_service_error") if isinstance(error, dict) else "task_service_error"
                # Do not expose service exception text, host paths or credentials.
                raise TaskClientError(response.status, "Task service rejected the request", str(code))
            return value
        except TaskClientError:
            raise
        except (OSError, http.client.HTTPException, ValueError):
            raise TaskClientError(503, "Owner task service unavailable; no direct execution fallback") from None
        finally:
            connection.close()


class MCPTaskClient:
    """Existing authenticated ContextForge MCP boundary, not an OAuth client."""
    remote = True
    _TOOLS = ("gemini_task_submit", "gemini_task_status", "gemini_task_cancel",
              "gemini_task_upload", "gemini_task_models")

    def __init__(self, url, token_file, prefix=""):
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
                or parsed.password is not None or parsed.fragment):
            raise ValueError("AGY_BRIDGE_MCP_URL must be HTTPS without credentials or fragments")
        try:
            port = parsed.port or 443
        except ValueError:
            raise ValueError("Invalid MCP endpoint port") from None
        self.host, self.port = parsed.hostname, port
        self.path = parsed.path or "/"
        if parsed.query:
            self.path += "?" + parsed.query
        self.identity = "mcp:" + url
        if not token_file:
            raise ValueError("AGY_BRIDGE_MCP_TOKEN_FILE is required in remote mode")
        self.token_file = os.path.expanduser(token_file)
        self.prefix = prefix
        self.session = None
        self.tools = None
        self.counter = 0
        self.lock = threading.Lock()
        self.protocol = "2025-03-26"

    def _token(self):
        try:
            fd = os.open(self.token_file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as source:
                info = os.fstat(source.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                        or stat.S_IMODE(info.st_mode) != 0o600):
                    raise ValueError()
                raw = source.read(16385)
            token = raw.decode("ascii").strip()
            if not token or len(raw) > 16384 or any(c.isspace() for c in token) or not token.isprintable():
                raise ValueError()
            return token
        except (OSError, ValueError, UnicodeError):
            raise TaskClientError(503, "MCP access-token file must be owner-owned regular mode 0600") from None

    def _rpc(self, method, params=None, notification=False):
        self.counter += 1
        request = {"jsonrpc": "2.0", "method": method}
        if not notification:
            request["id"] = self.counter
        if params is not None:
            request["params"] = params
        encoded = json.dumps(request, allow_nan=False).encode()
        if len(encoded) > MAX_RESPONSE:
            raise TaskClientError(413, "Remote MCP request exceeds 1 MiB", "request_too_large")
        headers = {"Authorization": "Bearer " + self._token(), "Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream", "MCP-Protocol-Version": self.protocol}
        if self.session:
            headers["Mcp-Session-Id"] = self.session
        connection = http.client.HTTPSConnection(self.host, self.port, timeout=15)
        try:
            connection.request("POST", self.path, encoded, headers)
            response, raw = _response(connection, request.get("id"))
            if response.status in (401, 403):
                raise TaskClientError(503, "MCP authentication rejected; renew the existing access token manually", "mcp_authentication_failed")
            if not 200 <= response.status < 300:
                raise TaskClientError(502, "Remote MCP request failed")
            session = response.getheader("Mcp-Session-Id")
            if session:
                if len(session) > 512 or not session.isascii() or not session.isprintable():
                    raise TaskClientError(502, "Invalid MCP session")
                self.session = session
            if notification and not raw:
                return {}
            if response.getheader("Content-Type", "").split(";")[0] == "text/event-stream":
                values = []
                for event in raw.decode("utf-8").replace("\r\n", "\n").split("\n\n"):
                    data = "\n".join(line[5:].lstrip() for line in event.splitlines() if line.startswith("data:"))
                    if data:
                        values.append(_json(data))
                matching = [value for value in values if value.get("id") == request.get("id")]
                if len(matching) != 1:
                    raise TaskClientError(502, "Invalid MCP response")
                value = matching[0]
            else:
                value = _json(raw)
            if value.get("id") != request.get("id") or "error" in value or not isinstance(value.get("result"), dict):
                raise TaskClientError(502, "Remote MCP operation rejected")
            return value["result"]
        except TaskClientError:
            raise
        except (OSError, http.client.HTTPException, ValueError, UnicodeError):
            raise TaskClientError(503, "Remote MCP unavailable; no local execution fallback") from None
        finally:
            connection.close()

    def _discover(self):
        initialized = self._rpc("initialize", {"protocolVersion": self.protocol, "capabilities": {},
                                               "clientInfo": {"name": "omp-agent-task-bridge", "version": "1"}})
        protocol = initialized.get("protocolVersion")
        if protocol not in {"2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25", "2026-07-28"}:
            raise TaskClientError(502, "Unsupported MCP protocol version")
        self.protocol = protocol
        self._rpc("notifications/initialized", notification=True)
        names = []
        cursor = None
        for _ in range(8):
            result = self._rpc("tools/list", {"cursor": cursor} if cursor else {})
            tools = result.get("tools")
            if not isinstance(tools, list):
                raise TaskClientError(502, "Invalid MCP tool catalogue")
            names.extend(tool.get("name") for tool in tools if isinstance(tool, dict) and isinstance(tool.get("name"), str))
            cursor = result.get("nextCursor")
            if not cursor:
                break
            if not isinstance(cursor, str) or len(cursor) > 4096:
                raise TaskClientError(502, "Invalid MCP tool cursor")
        else:
            raise TaskClientError(502, "MCP tool catalogue exceeds discovery limit")
        selected = {}
        for tool in self._TOOLS:
            forms = {tool, tool.replace("_", "-")}
            if self.prefix:
                matches = [name for name in names if any(name == self.prefix + form for form in forms)]
            else:
                matches = [name for name in names if any(
                    name == form or any(name.endswith(delimiter + form) for delimiter in ("_", ".", "/", "-"))
                    for form in forms)]
            if len(matches) != 1:
                raise TaskClientError(503, "Required task MCP tool missing or ambiguous; configure AGY_BRIDGE_MCP_TOOL_PREFIX")
            selected[tool] = matches[0]
        self.tools = selected

    def request(self, method, path, body=None):
        _route(method, path)
        with self.lock:
            if self.tools is None:
                self._discover()
            if path == "/models":
                tool, arguments = "gemini_task_models", {}
            elif path == "/files":
                if not isinstance(body, dict) or len(body.get("data", "")) > REMOTE_UPLOAD_BASE64:
                    raise TaskClientError(413, "Remote upload base64 exceeds 512 KiB", "request_too_large")
                tool, arguments = "gemini_task_upload", body
            elif path == "/tasks":
                task = dict(body["task"])
                task.pop("mode", None)
                tool, arguments = "gemini_task_submit", {"request_id": body["request_id"], **task}
            else:
                tool = "gemini_task_status" if method == "GET" else "gemini_task_cancel"
                arguments = {"task_id": path[7:]}
            result = self._rpc("tools/call", {"name": self.tools[tool], "arguments": arguments})
            if result.get("isError"):
                messages = [item.get("text", "") for item in result.get("content", [])
                            if isinstance(item, dict) and item.get("type") == "text"]
                statuses = {
                    "Task conflict; inspect the existing task and reuse its original request ID.": 409,
                    "Task service rejected the request.": 400,
                    "Task service access refused.": 403,
                    "Task or file was not found.": 404,
                    "Task or file has expired.": 410,
                    "Task service payload limit exceeded.": 413,
                    "Task service rejected task parameters.": 422,
                    "Task service is busy; no account fallback is permitted.": 429,
                }
                status = next((status for message, status in statuses.items()
                               if any(text.endswith(message) for text in messages)), 502)
                raise TaskClientError(status, "Task MCP service rejected the request",
                                      "idempotency_conflict" if status == 409 else "mcp_task_error")
            value = result.get("structuredContent")
            if not isinstance(value, dict):
                content = result.get("content", [])
                text = [item.get("text") for item in content if isinstance(item, dict) and item.get("type") == "text"]
                if len(text) != 1:
                    raise TaskClientError(502, "Task MCP tool returned no structured result")
                value = _json(text[0])
            return value


def configured_client():
    url = os.environ.get("AGY_BRIDGE_MCP_URL")
    if url is not None:
        return MCPTaskClient(url, os.environ.get("AGY_BRIDGE_MCP_TOKEN_FILE", ""),
                             os.environ.get("AGY_BRIDGE_MCP_TOOL_PREFIX", ""))
    return UnixTaskClient()
