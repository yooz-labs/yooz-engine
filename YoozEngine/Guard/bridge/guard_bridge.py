"""Isolated Yooz Guard LiteLLM bridge worker.

Designed to run strictly under `python -I -S`:
- Zero ambient credentials or Keychain access (scrubs credential env vars at boot).
- Zero `.pth` or `site.py` execution; optional verified `--site-packages` path is
  added directly to `sys.path` only when explicitly passed.
- Speaks newline-delimited JSON (NDJSON) over stdin/stdout with cooperative
  cancellation (`{"type": "cancel", "request_id": "..."}`) on active streams.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import ssl
import sys
import threading
from typing import Any
from urllib.parse import urlsplit

SCRUBBED_ENV_KEYS = (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_PROFILE",
    "AWS_SHARED_CREDENTIALS_FILE",
    "CEREBRAS_API_KEY",
    "OPENROUTER_API_KEY",
    "LITELLM_API_KEY",
    "LITELLM_PROXY_API_KEY",
    "KEYCHAIN_ACCESS_TOKEN",
)


def scrub_ambient_environment() -> None:
    """Remove any ambient provider credentials from this worker's process env."""
    for key in SCRUBBED_ENV_KEYS:
        os.environ.pop(key, None)


class BridgeRuntime:
    """Concurrent NDJSON stream runner with cooperative cancellation."""

    def __init__(self, litellm_module: Any | None = None) -> None:
        self._litellm = litellm_module
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._active_connections: dict[str, http.client.HTTPConnection] = {}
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
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass

    def cancel_all(self) -> None:
        self._shutdown.set()
        with self._state_lock:
            for event in self._cancel_events.values():
                event.set()
            for conn in self._active_connections.values():
                try:
                    conn.close()
                except OSError:
                    pass

    def start_chat(self, command: dict[str, Any]) -> None:
        request_id = str(command.get("request_id") or "")
        cancel_event = threading.Event()
        with self._state_lock:
            self._cancel_events[request_id] = cancel_event

        worker = threading.Thread(
            target=self._run_chat,
            args=(request_id, command, cancel_event),
            daemon=True,
        )
        self._workers.append(worker)
        worker.start()

    def wait_all(self) -> None:
        for worker in list(self._workers):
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
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass

    def _run_via_litellm(
        self,
        request_id: str,
        command: dict[str, Any],
        cancel_event: threading.Event,
    ) -> None:
        creds = command.get("credentials") or {}
        kwargs: dict[str, Any] = {
            "model": command.get("litellm_model") or command.get("model"),
            "messages": command.get("messages") or [],
            "stream": bool(command.get("stream", True)),
        }
        if command.get("endpoint_url"):
            kwargs["api_base"] = command["endpoint_url"]
        if creds.get("api_key"):
            kwargs["api_key"] = creds["api_key"]
        if command.get("temperature") is not None:
            kwargs["temperature"] = command["temperature"]
        if command.get("max_tokens") is not None:
            kwargs["max_tokens"] = command["max_tokens"]

        response = self._litellm.completion(**kwargs)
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
            self._active_connections[request_id] = conn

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
            elif credentials.get("aws_access_key_id"):
                region = credentials.get("aws_region") or "us-east-1"
                ak = credentials["aws_access_key_id"]
                headers["Authorization"] = (
                    f"AWS4-HMAC-SHA256 Credential={ak}/{region}/bedrock/aws4_request"
                )
        elif provider in {"openai", "cerebras", "openrouter"}:
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

        body_obj = _build_request_body(
            wire_format=wire_format,
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=stream,
        )
        body_bytes = json.dumps(body_obj, separators=(",", ":")).encode("utf-8")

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
            except json.JSONDecodeError:
                continue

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

    def handle_signal(_signum: int, _frame: Any) -> None:
        runtime.cancel_all()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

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

    runtime.wait_all()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
