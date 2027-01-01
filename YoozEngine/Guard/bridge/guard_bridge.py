"""Isolated Yooz Guard LiteLLM bridge worker.

Designed to run strictly under `python -I -S`:
- Zero ambient credentials or Keychain access (scrubs credential/proxy/TLS env
  vars at boot).
- Zero `.pth` or `site.py` execution; optional verified `--site-packages` path is
  added directly to `sys.path` only when explicitly passed.
- Speaks newline-delimited JSON (NDJSON) over stdin/stdout with signal-safe
  shutdown and cooperative cancellation (`{"type": "cancel", "request_id": "..."}`)
  that immediately unblocks active streams via socket shutdown.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import hmac
import http.client
import json
import os
import signal
import socket
import ssl
import sys
import threading
from typing import Any
from urllib.parse import urlsplit

SCRUBBED_ENV_KEYS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "OPENAI_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_PROFILE",
    "AWS_SHARED_CREDENTIALS_FILE",
    "AWS_CONFIG_FILE",
    "CEREBRAS_API_KEY",
    "OPENROUTER_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "LITELLM_API_KEY",
    "LITELLM_PROXY_API_KEY",
    "KEYCHAIN_ACCESS_TOKEN",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
)


def scrub_ambient_environment() -> None:
    """Remove ambient provider credentials, proxies, and custom CA env vars."""
    for key in SCRUBBED_ENV_KEYS:
        os.environ.pop(key, None)


def _shutdown_connection_socket(conn: http.client.HTTPConnection) -> None:
    """Forcefully unblock any blocked readline/recv on `conn` before closing."""
    sock = getattr(conn, "sock", None)
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
    try:
        conn.close()
    except OSError:
        pass


class BridgeRuntime:
    """Concurrent NDJSON stream runner with cooperative cancellation."""

    def __init__(self, litellm_module: Any | None = None) -> None:
        self._litellm = litellm_module
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._active_connections: dict[str, http.client.HTTPConnection] = {}
        self._active_streams: dict[str, Any] = {}
        self._workers: list[threading.Thread] = []
        self._shutdown = threading.Event()

    def emit(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, separators=(",", ":"), ensure_ascii=True) + "\n"
        with self._write_lock:
            sys.stdout.write(line)
            sys.stdout.flush()

    def cancel_request(self, request_id: str) -> None:
        with self._state_lock:
            event = self._cancel_events.get(request_id)
            if event is not None:
                event.set()
            conn = self._active_connections.get(request_id)
            stream = self._active_streams.get(request_id)
        if conn is not None:
            _shutdown_connection_socket(conn)
        if stream is not None and hasattr(stream, "close"):
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass

    def cancel_all(self) -> None:
        self._shutdown.set()
        with self._state_lock:
            for event in self._cancel_events.values():
                event.set()
            conns = list(self._active_connections.values())
            streams = list(self._active_streams.values())
        for conn in conns:
            _shutdown_connection_socket(conn)
        for stream in streams:
            if hasattr(stream, "close"):
                try:
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass

    def start_chat(self, command: dict[str, Any]) -> None:
        request_id = str(command.get("request_id") or "")
        cancel_event = threading.Event()
        worker = threading.Thread(
            target=self._run_chat,
            args=(request_id, command, cancel_event),
            daemon=True,
        )
        with self._state_lock:
            self._workers = [t for t in self._workers if t.is_alive()]
            self._cancel_events[request_id] = cancel_event
            self._workers.append(worker)
        worker.start()

    def wait_all(self) -> None:
        with self._state_lock:
            workers = list(self._workers)
        for worker in workers:
            worker.join(timeout=5.0)

    def _run_chat(
        self,
        request_id: str,
        command: dict[str, Any],
        cancel_event: threading.Event,
    ) -> None:
        try:
            endpoint_url = str(command.get("endpoint_url") or "")
            if not endpoint_url:
                raise ValueError("missing endpoint_url")
            provider = str(command.get("provider") or "openai")
            wire_format = str(command.get("wire_format") or "openAIChat")
            model = str(command.get("model") or "")
            messages = command.get("messages") or []
            credentials = command.get("credentials") or {}
            stream = bool(command.get("stream", True))

            if self._litellm is not None and bool(command.get("use_litellm", False)):
                self._run_via_litellm(
                    request_id=request_id,
                    command=command,
                    cancel_event=cancel_event,
                )
                return

            self._run_via_http(
                request_id=request_id,
                provider=provider,
                wire_format=wire_format,
                model=model,
                messages=messages,
                endpoint_url=endpoint_url,
                credentials=credentials,
                temperature=command.get("temperature"),
                max_tokens=command.get("max_tokens"),
                stream=stream,
                cancel_event=cancel_event,
            )
        except Exception as exc:  # noqa: BLE001
            if cancel_event.is_set() or self._shutdown.is_set():
                self.emit(
                    {
                        "type": "done",
                        "request_id": request_id,
                        "finish_reason": "cancelled",
                    }
                )
            else:
                self.emit(
                    {
                        "type": "error",
                        "request_id": request_id,
                        "code": "guard_bridge_failed",
                        "message": str(exc),
                    }
                )
        finally:
            with self._state_lock:
                self._cancel_events.pop(request_id, None)
                conn = self._active_connections.pop(request_id, None)
                stream_obj = self._active_streams.pop(request_id, None)
            if conn is not None:
                _shutdown_connection_socket(conn)
            if stream_obj is not None and hasattr(stream_obj, "close"):
                try:
                    stream_obj.close()
                except Exception:  # noqa: BLE001
                    pass

    def _run_via_litellm(
        self,
        request_id: str,
        command: dict[str, Any],
        cancel_event: threading.Event,
    ) -> None:
        creds = command.get("credentials") or {}
        stream = bool(command.get("stream", True))
        kwargs: dict[str, Any] = {
            "model": command.get("litellm_model") or command.get("model"),
            "messages": command.get("messages") or [],
            "stream": stream,
        }
        if stream:
            kwargs["stream_options"] = {"include_usage": True}
        if command.get("api_base"):
            kwargs["api_base"] = command["api_base"]
        if creds.get("api_key"):
            kwargs["api_key"] = creds["api_key"]
        if creds.get("aws_access_key_id"):
            kwargs["aws_access_key_id"] = creds["aws_access_key_id"]
        if creds.get("aws_secret_access_key"):
            kwargs["aws_secret_access_key"] = creds["aws_secret_access_key"]
        if creds.get("aws_session_token"):
            kwargs["aws_session_token"] = creds["aws_session_token"]
        if creds.get("aws_region"):
            kwargs["aws_region_name"] = creds["aws_region"]
        if command.get("temperature") is not None:
            kwargs["temperature"] = command["temperature"]
        if command.get("max_tokens") is not None:
            kwargs["max_tokens"] = command["max_tokens"]

        if cancel_event.is_set() or self._shutdown.is_set():
            self.emit(
                {
                    "type": "done",
                    "request_id": request_id,
                    "finish_reason": "cancelled",
                }
            )
            return

        response = self._litellm.completion(**kwargs)
        with self._state_lock:
            if cancel_event.is_set() or self._shutdown.is_set():
                if hasattr(response, "close"):
                    response.close()
                self.emit(
                    {
                        "type": "done",
                        "request_id": request_id,
                        "finish_reason": "cancelled",
                    }
                )
                return
            self._active_streams[request_id] = response

        finish_reason = "stop"
        for chunk in response:
            if cancel_event.is_set() or self._shutdown.is_set():
                self.emit(
                    {
                        "type": "done",
                        "request_id": request_id,
                        "finish_reason": "cancelled",
                    }
                )
                return
            choices = getattr(chunk, "choices", None) or []
            if choices:
                delta_obj = getattr(choices[0], "delta", None)
                content = getattr(delta_obj, "content", None) if delta_obj else None
                if content:
                    self.emit(
                        {
                            "type": "delta",
                            "request_id": request_id,
                            "delta": content,
                        }
                    )
                raw_reason = getattr(choices[0], "finish_reason", None)
                if raw_reason:
                    finish_reason = _map_finish_reason(raw_reason)
            usage_obj = getattr(chunk, "usage", None)
            if usage_obj is not None:
                prompt = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
                completion = int(getattr(usage_obj, "completion_tokens", 0) or 0)
                total = int(
                    getattr(usage_obj, "total_tokens", prompt + completion)
                    or (prompt + completion)
                )
                self.emit(
                    {
                        "type": "usage",
                        "request_id": request_id,
                        "prompt_tokens": prompt,
                        "completion_tokens": completion,
                        "total_tokens": total,
                    }
                )
        self.emit(
            {
                "type": "done",
                "request_id": request_id,
                "finish_reason": finish_reason,
            }
        )

    def _run_via_http(
        self,
        request_id: str,
        provider: str,
        wire_format: str,
        model: str,
        messages: list[dict[str, Any]],
        endpoint_url: str,
        credentials: dict[str, Any],
        temperature: Any,
        max_tokens: Any,
        stream: bool,
        cancel_event: threading.Event,
    ) -> None:
        parsed = urlsplit(endpoint_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"unsupported endpoint scheme in {endpoint_url!r}")

        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        if parsed.scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                parsed.hostname,
                port,
                timeout=30,
                context=ssl.create_default_context(),
            )
        else:
            conn = http.client.HTTPConnection(parsed.hostname, port, timeout=30)

        with self._state_lock:
            if cancel_event.is_set() or self._shutdown.is_set():
                self.emit(
                    {
                        "type": "done",
                        "request_id": request_id,
                        "finish_reason": "cancelled",
                    }
                )
                return
            self._active_connections[request_id] = conn

        body_obj = _build_request_body(
            wire_format=wire_format,
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=stream,
        )
        body_bytes = json.dumps(body_obj, separators=(",", ":")).encode("utf-8")

        headers = {"Content-Type": "application/json"}
        if stream:
            headers["Accept"] = "text/event-stream"

        api_key = credentials.get("api_key")
        if provider == "anthropic":
            headers["anthropic-version"] = "2023-06-01"
            if api_key:
                headers["x-api-key"] = str(api_key)
        elif provider == "aws_bedrock":
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            elif credentials.get("aws_access_key_id") and credentials.get(
                "aws_secret_access_key"
            ):
                _apply_aws_sigv4(
                    headers=headers,
                    method="POST",
                    parsed_url=parsed,
                    body=body_bytes,
                    credentials=credentials,
                )
            else:
                raise RuntimeError("missing credentials for aws_bedrock")
        elif provider in {"openai", "cerebras", "openrouter"}:
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

        conn.request("POST", path, body=body_bytes, headers=headers)
        response = conn.getresponse()

        if response.status < 200 or response.status >= 300:
            err_preview = response.read(512).decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {response.status}: {err_preview}")

        finish_reason = "stop"
        if not stream:
            raw = response.read().decode("utf-8", errors="replace")
            obj = json.loads(raw)
            text, finish_reason, usage = _parse_non_stream(obj, wire_format)
            if text:
                self.emit({"type": "delta", "request_id": request_id, "delta": text})
            if usage:
                self.emit({"type": "usage", "request_id": request_id, **usage})
            self.emit(
                {
                    "type": "done",
                    "request_id": request_id,
                    "finish_reason": finish_reason,
                }
            )
            return

        while True:
            if cancel_event.is_set() or self._shutdown.is_set():
                self.emit(
                    {
                        "type": "done",
                        "request_id": request_id,
                        "finish_reason": "cancelled",
                    }
                )
                return

            raw_line = response.readline()
            if not raw_line:
                break

            if cancel_event.is_set() or self._shutdown.is_set():
                self.emit(
                    {
                        "type": "done",
                        "request_id": request_id,
                        "finish_reason": "cancelled",
                    }
                )
                return

            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":") or line.startswith("event:"):
                continue
            payload_str = line[5:].strip() if line.startswith("data:") else line
            if payload_str == "[DONE]":
                break
            try:
                obj = json.loads(payload_str)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"malformed SSE JSON frame: {exc}") from exc

            if obj.get("type") == "error" or obj.get("error"):
                raise RuntimeError(f"upstream stream error: {obj.get('error') or obj}")

            delta, reason, usage = _parse_stream_chunk(obj, wire_format)
            if delta:
                self.emit({"type": "delta", "request_id": request_id, "delta": delta})
            if usage:
                self.emit({"type": "usage", "request_id": request_id, **usage})
            if reason:
                finish_reason = reason

        self.emit(
            {
                "type": "done",
                "request_id": request_id,
                "finish_reason": "cancelled" if cancel_event.is_set() else finish_reason,
            }
        )


def _apply_aws_sigv4(
    headers: dict[str, str],
    method: str,
    parsed_url: Any,
    body: bytes,
    credentials: dict[str, Any],
) -> None:
    """Compute AWS Signature Version 4 headers for Bedrock Runtime."""
    access_key = str(credentials["aws_access_key_id"])
    secret_key = str(credentials["aws_secret_access_key"])
    region = str(credentials.get("aws_region") or "us-east-1")
    service = "bedrock"
    now = datetime.datetime.now(datetime.timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")

    payload_hash = hashlib.sha256(body).hexdigest()
    host = parsed_url.hostname
    if parsed_url.port:
        host = f"{host}:{parsed_url.port}"

    headers["Host"] = host
    headers["X-Amz-Date"] = amz_date
    headers["X-Amz-Content-Sha256"] = payload_hash
    signed_items = [
        ("host", host),
        ("x-amz-content-sha256", payload_hash),
        ("x-amz-date", amz_date),
    ]
    session_token = credentials.get("aws_session_token")
    if session_token:
        headers["X-Amz-Security-Token"] = str(session_token)
        signed_items.append(("x-amz-security-token", str(session_token)))
    signed_items.sort(key=lambda item: item[0])

    canonical_headers = "".join(f"{k}:{v.strip()}\n" for k, v in signed_items)
    signed_headers = ";".join(k for k, _ in signed_items)
    canonical_uri = parsed_url.path or "/"
    canonical_query = parsed_url.query or ""

    canonical_request = "\n".join(
        [
            method,
            canonical_uri,
            canonical_query,
            canonical_headers,
            signed_headers,
            payload_hash,
        ]
    )
    credential_scope = f"{date_stamp}/{region}/{service}/aws4_request"
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            amz_date,
            credential_scope,
            hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
        ]
    )

    def sign(key: bytes, msg: str) -> bytes:
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()

    k_date = sign(f"AWS4{secret_key}".encode("utf-8"), date_stamp)
    k_region = sign(k_date, region)
    k_service = sign(k_region, service)
    k_signing = sign(k_service, "aws4_request")
    signature = hmac.new(
        k_signing, string_to_sign.encode("utf-8"), hashlib.sha256
    ).hexdigest()

    headers["Authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{credential_scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )


def _map_finish_reason(raw: str | None) -> str:
    value = (raw or "stop").lower()
    if value in {"length", "max_tokens"}:
        return "length"
    if value in {"cancelled", "canceled"}:
        return "cancelled"
    if value in {"blocked", "content_filter"}:
        return "blocked"
    return "stop"


def _build_request_body(
    wire_format: str,
    model: str,
    messages: list[dict[str, Any]],
    temperature: Any,
    max_tokens: Any,
    stream: bool,
) -> dict[str, Any]:
    if wire_format == "anthropicMessages":
        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        chat_msgs = [
            {
                "role": "assistant" if m.get("role") == "assistant" else "user",
                "content": m.get("content", ""),
            }
            for m in messages
            if m.get("role") != "system"
        ]
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens or 1024,
            "messages": chat_msgs,
            "stream": stream,
        }
        if system_parts:
            body["system"] = "\n\n".join(system_parts)
        if temperature is not None:
            body["temperature"] = temperature
        return body

    if wire_format == "bedrockConverse":
        system_blocks = [
            {"text": m.get("content", "")}
            for m in messages
            if m.get("role") == "system"
        ]
        chat_msgs = [
            {
                "role": "assistant" if m.get("role") == "assistant" else "user",
                "content": [{"text": m.get("content", "")}],
            }
            for m in messages
            if m.get("role") != "system"
        ]
        body = {"messages": chat_msgs}
        if system_blocks:
            body["system"] = system_blocks
        inference_config: dict[str, Any] = {}
        if temperature is not None:
            inference_config["temperature"] = temperature
        if max_tokens is not None:
            inference_config["maxTokens"] = max_tokens
        if inference_config:
            body["inferenceConfig"] = inference_config
        return body

    body = {
        "model": model,
        "messages": messages,
        "stream": stream,
    }
    if temperature is not None:
        body["temperature"] = temperature
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    return body


def _parse_non_stream(
    obj: dict[str, Any], wire_format: str
) -> tuple[str, str, dict[str, int] | None]:
    if wire_format == "anthropicMessages":
        text = "".join(
            block.get("text", "")
            for block in (obj.get("content") or [])
            if isinstance(block, dict)
        )
        usage_raw = obj.get("usage")
        usage = None
        if isinstance(usage_raw, dict):
            prompt = int(usage_raw.get("input_tokens", 0))
            completion = int(usage_raw.get("output_tokens", 0))
            usage = {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            }
        return text, _map_finish_reason(obj.get("stop_reason")), usage

    if wire_format == "bedrockConverse":
        content = (obj.get("output") or {}).get("message", {}).get("content") or []
        text = "".join(
            block.get("text", "") for block in content if isinstance(block, dict)
        )
        usage_raw = obj.get("usage")
        usage = None
        if isinstance(usage_raw, dict):
            prompt = int(usage_raw.get("inputTokens", 0))
            completion = int(usage_raw.get("outputTokens", 0))
            total = int(usage_raw.get("totalTokens", prompt + completion))
            usage = {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": total,
            }
        return text, _map_finish_reason(obj.get("stopReason")), usage

    choices = obj.get("choices") or []
    text = ""
    finish = "stop"
    if choices:
        text = str((choices[0].get("message") or {}).get("content") or "")
        finish = _map_finish_reason(choices[0].get("finish_reason"))
    usage_raw = obj.get("usage")
    usage = None
    if isinstance(usage_raw, dict):
        prompt = int(usage_raw.get("prompt_tokens", 0))
        completion = int(usage_raw.get("completion_tokens", 0))
        total = int(usage_raw.get("total_tokens", prompt + completion))
        usage = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
        }
    return text, finish, usage


def _parse_stream_chunk(
    obj: dict[str, Any], wire_format: str
) -> tuple[str | None, str | None, dict[str, int] | None]:
    if wire_format == "anthropicMessages":
        event_type = obj.get("type")
        if event_type == "content_block_delta":
            delta = (obj.get("delta") or {}).get("text")
            return (str(delta) if delta else None), None, None
        if event_type == "message_delta":
            reason = (obj.get("delta") or {}).get("stop_reason")
            usage_raw = obj.get("usage")
            usage = None
            if isinstance(usage_raw, dict):
                prompt = int(usage_raw.get("input_tokens", 0))
                completion = int(usage_raw.get("output_tokens", 0))
                usage = {
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "total_tokens": prompt + completion,
                }
            return None, (_map_finish_reason(reason) if reason else None), usage
        return None, None, None

    if wire_format == "bedrockConverse":
        block = obj.get("contentBlockDelta")
        if isinstance(block, dict):
            delta = (block.get("delta") or {}).get("text")
            return (str(delta) if delta else None), None, None
        stop = obj.get("messageStop")
        if isinstance(stop, dict):
            return None, _map_finish_reason(stop.get("stopReason")), None
        meta = obj.get("metadata")
        if isinstance(meta, dict) and isinstance(meta.get("usage"), dict):
            u = meta["usage"]
            prompt = int(u.get("inputTokens", 0))
            completion = int(u.get("outputTokens", 0))
            total = int(u.get("totalTokens", prompt + completion))
            return (
                None,
                None,
                {
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "total_tokens": total,
                },
            )
        return None, None, None

    choices = obj.get("choices") or []
    delta_text = None
    finish = None
    if choices:
        delta_obj = choices[0].get("delta") or {}
        if delta_obj.get("content"):
            delta_text = str(delta_obj["content"])
        if choices[0].get("finish_reason"):
            finish = _map_finish_reason(choices[0]["finish_reason"])
    usage_raw = obj.get("usage")
    usage = None
    if isinstance(usage_raw, dict):
        prompt = int(usage_raw.get("prompt_tokens", 0))
        completion = int(usage_raw.get("completion_tokens", 0))
        total = int(usage_raw.get("total_tokens", prompt + completion))
        usage = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
        }
    return delta_text, finish, usage


def main() -> int:
    scrub_ambient_environment()
    parser = argparse.ArgumentParser(description="Yooz Guard isolated bridge worker")
    parser.add_argument(
        "--site-packages",
        help="Optional verified site-packages directory for litellm-core",
    )
    args = parser.parse_args()

    litellm_module = None
    if args.site_packages:
        sys.path.insert(0, args.site_packages)
        import litellm  # type: ignore[import-not-found]

        litellm.telemetry = False
        litellm_module = litellm

    runtime = BridgeRuntime(litellm_module=litellm_module)

    # Signal-safe self-pipe: signal handler performs only async-signal-safe
    # os.write and never acquires Python locks.
    sig_r, sig_w = os.pipe()
    os.set_blocking(sig_w, False)

    def signal_watcher() -> None:
        try:
            data = os.read(sig_r, 1)
            if data:
                runtime.cancel_all()
        except OSError:
            pass
        finally:
            try:
                os.close(sig_r)
            except OSError:
                pass

    watcher = threading.Thread(target=signal_watcher, daemon=True)
    watcher.start()

    def handle_signal(_signum: int, _frame: Any) -> None:
        try:
            os.write(sig_w, b"x")
        except OSError:
            pass

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                command = json.loads(line)
            except json.JSONDecodeError as exc:
                runtime.emit(
                    {
                        "type": "error",
                        "code": "invalid_command",
                        "message": str(exc),
                    }
                )
                continue

            cmd_type = command.get("type")
            if cmd_type == "ping":
                runtime.emit(
                    {
                        "type": "pong",
                        "isolated": bool(sys.flags.isolated and sys.flags.no_site),
                        "litellm_loaded": litellm_module is not None,
                        "ambient_credentials": [
                            k for k in SCRUBBED_ENV_KEYS if k in os.environ
                        ],
                    }
                )
            elif cmd_type == "chat":
                runtime.start_chat(command)
            elif cmd_type == "cancel":
                runtime.cancel_request(str(command.get("request_id") or ""))
            elif cmd_type == "shutdown":
                break
            else:
                runtime.emit(
                    {
                        "type": "error",
                        "code": "unknown_command",
                        "message": f"unsupported command type: {cmd_type!r}",
                    }
                )
    finally:
        try:
            os.close(sig_w)
        except OSError:
            pass
        runtime.wait_all()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
