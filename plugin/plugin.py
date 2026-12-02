# PawzoChat-Gemini-Fix
# Copyright (C) 2026 qiushendamowang
# SPDX-License-Identifier: AGPL-3.0-or-later

"""PawzoChat 官方兼容插件：修复 Google 原生接口调用 Gemini 3/3.8/4+ 的两处问题。

1. 工具调用续轮保留原始 candidate.content（含 thought_signature），避免触发 HTTP 400；
   对无签名的历史持久化工具记录，在 Gemini 3+/4+ 上注入官方迁移标记
   skip_thought_signature_validator，且绝不污染磁盘聊天历史，随时可安全停用或卸载。
2. 过滤响应中标记为 thought=True 的思考摘要块，避免思考过程泄漏到正文与语音 TTS，
   并对 Gemini 返回正文中的异常 <think>/<thought> 标签做保守清洗。
"""

from __future__ import annotations

import base64
import dataclasses
import logging
import re
from typing import Any

from pawzochat.core.extensions.api import Plugin, PluginContext

SUPPORTED_HOST_VERSIONS = frozenset({"0.2.3", "0.2.4"})

# 挂在当轮活 ToolCall 实例上的私有属性名；不修改 ToolCall dataclass 字段，
# 因此 dataclasses.asdict(tc) 落盘历史时不会写出任何非标准字段。
_LIVE_CONTENT_ATTR = "_pawzo_gemini_fix_content"

# Google 官方文档指定的历史无签名工具调用跳过校验占位值（URL-safe Base64 精确还原）。
_SKIP_THOUGHT_SIGNATURE_TOKEN = "skip_thought_signature_validator"
_SKIP_THOUGHT_SIGNATURE_BYTES = base64.urlsafe_b64decode(_SKIP_THOUGHT_SIGNATURE_TOKEN)

_GEMINI_MAJOR_RE = re.compile(r"^(?:models/)?gemini-(\d+)(?:[.-]|$)", flags=re.IGNORECASE)
_THINK_TAG_HINT_RE = re.compile(r"</?(?:think|thought)\b", flags=re.IGNORECASE)
_PAIRED_THINK_RE = re.compile(r"<(think|thought)\b[^>]*>.*?</\1>\s*", flags=re.DOTALL | re.IGNORECASE)
_LEADING_CLOSE_THINK_RE = re.compile(r"^\s*.*?</(?:think|thought)>\s*", flags=re.DOTALL | re.IGNORECASE)
_TRAILING_OPEN_THINK_RE = re.compile(r"<(?:think|thought)\b[^>]*>.*\Z", flags=re.DOTALL | re.IGNORECASE)


def _is_strict_signature_model(model: str) -> bool:
    """判断模型名是否属于强制校验 thought_signature 的 Gemini 3+ 家族。"""
    match = _GEMINI_MAJOR_RE.match((model or "").strip())
    if not match:
        return False
    try:
        return int(match.group(1)) >= 3
    except ValueError:
        return False


def _strip_leaked_think_tags(text: str) -> str:
    """保守清洗文本中残留的 <think>/<thought> 思考块，避免误删正常正文。"""
    if not text or not _THINK_TAG_HINT_RE.search(text):
        return text
    cleaned = _PAIRED_THINK_RE.sub("", text)
    if re.search(r"</(?:think|thought)>", cleaned, flags=re.IGNORECASE):
        cleaned = _LEADING_CLOSE_THINK_RE.sub("", cleaned)
    if re.search(r"<(?:think|thought)\b[^>]*>", cleaned, flags=re.IGNORECASE):
        cleaned = _TRAILING_OPEN_THINK_RE.sub("", cleaned)
    return cleaned.strip()


def _extract_live_model_content(tool_calls: list[Any], types_mod: Any) -> Any | None:
    """从当前工具循环的活 ToolCall 实例提取原始 SDK Content。"""
    if not tool_calls:
        return None
    raw_content = getattr(tool_calls[0], _LIVE_CONTENT_ATTR, None)
    if raw_content is None:
        return None
    if not isinstance(raw_content, types_mod.Content):
        return None
    parts = getattr(raw_content, "parts", None)
    if not parts:
        return None
    if getattr(raw_content, "role", None) != "model":
        return types_mod.Content(role="model", parts=list(parts))
    return raw_content


def _build_gemini_contents(
    messages: list[dict],
    *,
    model: str,
    types_mod: Any,
    tool_call_cls: Any,
    tool_image_messages_fn: Any | None,
) -> tuple[str | None, list[Any]]:
    """兼容 PawzoChat 0.2.3/0.2.4 的 Gemini contents 构造器，完整保留工具调用签名。"""
    system_parts: list[str] = []
    contents: list[Any] = []
    strict_signature = _is_strict_signature_model(model)

    iter_messages = tool_image_messages_fn(messages) if tool_image_messages_fn is not None else messages
    previous_role = None

    for msg in iter_messages:
        role = msg["role"]
        follows_tool = previous_role == "tool"
        previous_role = role
        content = msg.get("content", "")

        if role == "system":
            text = content if isinstance(content, str) else str(content)
            if text:
                system_parts.append(text)
            continue

        if role == "tool":
            fn_name = msg.get("_function_name", "unknown")
            raw = msg.get("content", "")
            if isinstance(raw, list):
                text_parts = []
                for block in raw:
                    if hasattr(block, "text") and block.text:
                        text_parts.append(block.text)
                    elif isinstance(block, dict) and block.get("text"):
                        text_parts.append(block["text"])
                response_data = {"result": "\n".join(text_parts)} if text_parts else {"result": ""}
            else:
                response_data = {"result": str(raw)}

            if msg.get("_tool_is_error"):
                response_data = {"error": response_data["result"]}

            part = types_mod.Part.from_function_response(name=fn_name, response=response_data)
            # 连续工具返回合并进同一 user Content，满足 Google 并行工具调用协议（同时修复 0.2.3）
            if follows_tool and contents and getattr(contents[-1], "role", None) == "user":
                contents[-1].parts.append(part)
            else:
                contents.append(types_mod.Content(role="user", parts=[part]))
            continue

        if role == "assistant" and msg.get("tool_calls"):
            raw_tool_calls = msg["tool_calls"]
            live_content = _extract_live_model_content(raw_tool_calls, types_mod)
            if live_content is not None:
                contents.append(live_content)
                continue

            parts: list[Any] = []
            if content and isinstance(content, str):
                parts.append(types_mod.Part.from_text(text=content))
            for idx, tc in enumerate(raw_tool_calls):
                tc_obj = tc if isinstance(tc, tool_call_cls) else tool_call_cls(**tc)
                part = types_mod.Part.from_function_call(
                    name=tc_obj.name,
                    args=tc_obj.arguments,
                )
                # 已落盘的旧历史工具调用不含真实签名：仅在 Gemini 3+/4+ 首项补充官方历史绕过值
                if strict_signature and idx == 0 and not getattr(part, "thought_signature", None):
                    part.thought_signature = _SKIP_THOUGHT_SIGNATURE_BYTES
                parts.append(part)
            contents.append(types_mod.Content(role="model", parts=parts))
            continue

        gemini_role = "model" if role == "assistant" else "user"
        parts = []

        if isinstance(content, str):
            parts.append(types_mod.Part.from_text(text=content))
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    btype = block.get("type", "text")
                    if btype == "text":
                        parts.append(types_mod.Part.from_text(text=block.get("text", "")))
                    elif btype == "image" and block.get("data"):
                        raw_data = base64.b64decode(block["data"])
                        parts.append(types_mod.Part.from_bytes(
                            data=raw_data,
                            mime_type=block.get("mime_type", "image/jpeg"),
                        ))

        if parts:
            if msg.get("_tool_image_context") and follows_tool and contents:
                contents[-1].parts.extend(parts)
            else:
                contents.append(types_mod.Content(role=gemini_role, parts=parts))

    system_instruction = "\n\n".join(system_parts) if system_parts else None
    return system_instruction, contents


def _make_patched_chat(
    *,
    types_mod: Any,
    httpx_mod: Any,
    llm_response_cls: Any,
    tool_call_cls: Any,
    mcp_tools_to_gemini_fn: Any,
    tool_image_messages_fn: Any | None,
    provider_logger: logging.Logger,
):
    """生成用于替换 GeminiProvider.chat 的单一方法实现。"""

    def patched_chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        **kwargs,
    ):
        model = kwargs.pop("model", None)
        if not model:
            raise ValueError("未指定模型，请在角色设置中选择一个模型")
        temperature = kwargs.pop("temperature", 1.0)
        max_tokens = kwargs.pop("max_tokens", 2000)
        json_mode = kwargs.pop("json_mode", False)

        system_instruction, contents = _build_gemini_contents(
            messages,
            model=model,
            types_mod=types_mod,
            tool_call_cls=tool_call_cls,
            tool_image_messages_fn=tool_image_messages_fn,
        )

        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"
        config = types_mod.GenerateContentConfig(**config_kwargs)
        if system_instruction:
            config.system_instruction = system_instruction

        if tools:
            decls = mcp_tools_to_gemini_fn(tools)
            config.tools = [types_mod.Tool(function_declarations=[
                types_mod.FunctionDeclaration(**d) for d in decls
            ])]

        provider_logger.info("Gemini API 调用开始 (model=%s)", model)
        try:
            response = self._client.models.generate_content(
                model=model,
                contents=contents,
                config=config,
            )
        except httpx_mod.TimeoutException:
            provider_logger.warning("Gemini API 调用超时 (model=%s)", model, exc_info=True)
            raise
        except Exception:
            provider_logger.exception("Gemini API 调用失败 (model=%s)", model)
            raise

        if not response.candidates:
            return llm_response_cls(text="", finish_reason="stop")

        candidate = response.candidates[0]
        if not candidate.content or not candidate.content.parts:
            return llm_response_cls(text="", finish_reason="stop")

        text_parts: list[str] = []
        tool_calls: list[Any] = []

        for part in candidate.content.parts:
            if getattr(part, "text", None):
                # 过滤 Gemini 思考摘要块，避免思考过程进入聊天正文或 TTS 朗读
                if not getattr(part, "thought", False):
                    text_parts.append(part.text)
            elif getattr(part, "function_call", None):
                fc = part.function_call
                tool_calls.append(tool_call_cls(
                    id=f"gemini_{fc.name}_{id(fc)}",
                    name=fc.name,
                    arguments=dict(fc.args) if fc.args else {},
                ))

        cleaned_text = _strip_leaked_think_tags("\n".join(text_parts)) if text_parts else ""

        if tool_calls:
            # 仅在当轮活对象上附带原始 candidate.content，完整保留 thought_signature 与 Part 顺序
            setattr(tool_calls[0], _LIVE_CONTENT_ATTR, candidate.content)
            return llm_response_cls(
                text=cleaned_text or None,
                tool_calls=tool_calls,
                finish_reason="tool_use",
            )

        return llm_response_cls(
            text=cleaned_text,
            finish_reason="stop",
        )

    patched_chat._pawzo_gemini_thought_fix = True
    return patched_chat


class GeminiThoughtFixPlugin(Plugin):
    """仅替换 GeminiProvider.chat 单个类方法，并在停用/卸载时精确还原。"""

    def __init__(self) -> None:
        self._logger: logging.Logger | None = None
        self._provider_cls: Any = None
        self._original_chat: Any = None
        self._installed_chat: Any = None

    def setup(self, ctx: PluginContext) -> None:
        self._logger = ctx.logger

        import pawzochat
        host_version = str(getattr(pawzochat, "__version__", "") or "").strip()
        if host_version not in SUPPORTED_HOST_VERSIONS:
            ctx.logger.info(
                "[gemini_thought_fix] 当前宿主版本为 %s（本插件仅针对 0.2.3/0.2.4），已自动跳过以免覆盖新版官方实现。",
                host_version or "unknown",
            )
            return

        import httpx
        from google.genai import types
        from pawzochat.llm import base as llm_base
        from pawzochat.llm import converter as llm_converter
        from pawzochat.llm.providers import gemini_provider as gp_mod

        tool_call_cls = llm_base.ToolCall
        tc_field_names = {f.name for f in dataclasses.fields(tool_call_cls)}
        if tc_field_names & {"thought_signature", "gemini_thought_signature"}:
            ctx.logger.info(
                "[gemini_thought_fix] 检测到宿主 ToolCall 已原生支持签名字段，自动跳过热补丁。"
            )
            return

        provider_cls = gp_mod.GeminiProvider
        current_chat = getattr(provider_cls, "chat", None)
        if not callable(current_chat):
            ctx.logger.warning("[gemini_thought_fix] 未找到 GeminiProvider.chat，已跳过。")
            return
        if getattr(current_chat, "__module__", "") != gp_mod.__name__:
            ctx.logger.warning(
                "[gemini_thought_fix] 检测到 GeminiProvider.chat 已被其他扩展替换 (%s)，已跳过以避免冲突。",
                getattr(current_chat, "__module__", "unknown"),
            )
            return

        tool_image_messages_fn = getattr(llm_converter, "tool_image_messages", None)
        patched_chat = _make_patched_chat(
            types_mod=types,
            httpx_mod=httpx,
            llm_response_cls=llm_base.LLMResponse,
            tool_call_cls=tool_call_cls,
            mcp_tools_to_gemini_fn=llm_converter.mcp_tools_to_gemini,
            tool_image_messages_fn=tool_image_messages_fn,
            provider_logger=getattr(gp_mod, "logger", ctx.logger),
        )

        self._provider_cls = provider_cls
        self._original_chat = current_chat
        self._installed_chat = patched_chat
        provider_cls.chat = patched_chat
        ctx.logger.info(
            "[gemini_thought_fix] 已为 PawzoChat %s 启用 Gemini 3/3.8/4+ 思考过滤与工具签名修复。",
            host_version,
        )

    def teardown(self) -> None:
        if (
            self._provider_cls is not None
            and self._installed_chat is not None
            and getattr(self._provider_cls, "chat", None) is self._installed_chat
        ):
            self._provider_cls.chat = self._original_chat
            if self._logger is not None:
                self._logger.info("[gemini_thought_fix] 已还原宿主原版 GeminiProvider.chat。")
        self._provider_cls = None
        self._original_chat = None
        self._installed_chat = None


def create_plugin() -> Plugin:
    return GeminiThoughtFixPlugin()
