"""HTTP client for llama-server chat completions."""

from __future__ import annotations

import json
import time
from typing import Any

import requests


def _raise_for_status(response: requests.Response) -> None:
    """Keep llama-server's error text (e.g. context overflow) in the session log."""
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        detail = (response.text or "").strip()[:500]
        raise requests.HTTPError(f"{exc} | server: {detail}", response=response) from exc


class LlamaServerClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        cache_prompt: bool = False,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        max_tokens: int = 2048,
        timeout_s: float = 1800.0,
        chat_template_kwargs: dict[str, Any] | None = None,
        seed: int | None = None,
        check_template: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_prompt = cache_prompt
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.chat_template_kwargs = chat_template_kwargs or {}
        self.seed = seed
        self.check_template = check_template

    def health(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/health", timeout=5)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        on_delta: Any = None,
    ) -> dict[str, Any]:
        """
        POST /v1/chat/completions.

        Baseline: cache_prompt=false so the full history is re-prefilled every turn.
        Schemas may also be in the system prompt; tools= here is optional.
        Pass on_delta to stream tokens. Experiments leave it unset and stay non-streaming.
        """
        stream = on_delta is not None
        body: dict[str, Any] = {
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "max_tokens": self.max_tokens,
            "cache_prompt": self.cache_prompt,
            "stream": stream,
        }
        if stream:
            body["return_progress"] = True
            body["timings_per_token"] = True
        if self.seed is not None:
            body["seed"] = self.seed
        if self.chat_template_kwargs:
            body["chat_template_kwargs"] = self.chat_template_kwargs
        if tools is not None:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice

        rendered = None
        if self.check_template:
            probe = requests.post(f"{self.base_url}/apply-template", json=body, timeout=self.timeout_s)
            _raise_for_status(probe)
            rendered = probe.json()["prompt"]
        t0 = time.perf_counter()
        response = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json=body,
            timeout=self.timeout_s,
            stream=stream,
        )
        if stream:
            return self._read_stream(response, t0, on_delta, rendered)
        wall_s = time.perf_counter() - t0
        _raise_for_status(response)
        payload = response.json()
        usage = payload.get("usage") or {}
        timings = payload.get("timings") or {}
        message = payload["choices"][0]["message"]
        return {
            "message": message,
            "usage": usage,
            "timings": timings,
            "wall_s": wall_s,
            "raw": payload,
            "rendered_prompt": rendered,
        }

    def _read_stream(
        self,
        response: requests.Response,
        t0: float,
        on_delta: Any,
        rendered: str | None,
    ) -> dict[str, Any]:
        _raise_for_status(response)
        content = ""
        reasoning = ""
        tool_calls: dict[int, dict[str, Any]] = {}
        usage: dict[str, Any] = {}
        timings: dict[str, Any] = {}
        finish_reason = None
        prompt_progress = None
        try:
            for raw in response.iter_lines(decode_unicode=True):
                if not raw:
                    continue
                line = raw.strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if chunk.get("timings"):
                    timings = chunk["timings"]
                if chunk.get("prompt_progress"):
                    prompt_progress = chunk["prompt_progress"]
                choices = chunk.get("choices") or []
                if not choices:
                    on_delta(
                        {
                            "reasoning": reasoning,
                            "content": content,
                            "tool_calls": [],
                            "prompt_progress": prompt_progress,
                            "timings": timings,
                        }
                    )
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                if delta.get("reasoning_content"):
                    reasoning += delta["reasoning_content"]
                if delta.get("content"):
                    content += delta["content"]
                for call in delta.get("tool_calls") or []:
                    index = int(call.get("index") or 0)
                    slot = tool_calls.setdefault(
                        index,
                        {
                            "id": None,
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    if call.get("id"):
                        slot["id"] = call["id"]
                    fn = call.get("function") or {}
                    if fn.get("name"):
                        slot["function"]["name"] = fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]
                on_delta(
                    {
                        "reasoning": reasoning,
                        "content": content,
                        "tool_calls": [
                            {
                                "name": item["function"]["name"],
                                "arguments": item["function"]["arguments"],
                            }
                            for _, item in sorted(tool_calls.items())
                        ],
                        "prompt_progress": prompt_progress,
                        "timings": timings,
                    }
                )
        finally:
            response.close()
        wall_s = time.perf_counter() - t0
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning:
            message["reasoning_content"] = reasoning
        if tool_calls:
            message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
        return {
            "message": message,
            "usage": usage,
            "timings": timings,
            "wall_s": wall_s,
            "raw": {"finish_reason": finish_reason},
            "rendered_prompt": rendered,
        }
