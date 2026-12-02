# PawzoChat-Gemini-Fix 端到端回归测试（直接基于官方 v0.2.4/v0.2.3 行为校验）
from __future__ import annotations

import base64
import dataclasses
import hashlib
import importlib.util
import json
import logging
import os
import subprocess
import sys
import tempfile
import types as pytypes
import unittest
import zipfile
from pathlib import Path

from google.genai import _common, types as genai_types

REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_FILE = REPO_ROOT / "plugin" / "plugin.py"
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_release.py"


def _load_plugin_module(module_name: str = "pawzochat_plugin_gemini_thought_fix"):
    spec = importlib.util.spec_from_file_location(module_name, PLUGIN_FILE)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_fake_pawzochat_host(
    *,
    host_version: str = "0.2.4",
    with_tool_image_messages: bool = True,
    with_native_signature_field: bool = False,
):
    """构造与官方 v0.2.4 / v0.2.3 接口一致的最小内存宿主模块树，避免受工作区代码污染。"""
    saved_modules = {
        name: mod for name, mod in sys.modules.items()
        if name == "pawzochat" or name.startswith("pawzochat.")
    }
    for name in list(saved_modules):
        del sys.modules[name]

    pkg = pytypes.ModuleType("pawzochat")
    pkg.__version__ = host_version
    pkg.__path__ = []

    core_pkg = pytypes.ModuleType("pawzochat.core")
    core_pkg.__path__ = []
    ext_pkg = pytypes.ModuleType("pawzochat.core.extensions")
    ext_pkg.__path__ = []
    api_mod = pytypes.ModuleType("pawzochat.core.extensions.api")

    class Plugin:
        def setup(self, ctx):
            raise NotImplementedError

        def teardown(self):
            pass

    @dataclasses.dataclass
    class PluginContext:
        manifest: object
        root_dir: Path
        config_path: Path
        state_dir: Path
        logger: logging.Logger
        config: dict

    api_mod.Plugin = Plugin
    api_mod.PluginContext = PluginContext

    llm_pkg = pytypes.ModuleType("pawzochat.llm")
    llm_pkg.__path__ = []
    base_mod = pytypes.ModuleType("pawzochat.llm.base")

    if with_native_signature_field:
        @dataclasses.dataclass
        class ToolCall:
            id: str
            name: str
            arguments: dict
            gemini_thought_signature: str | None = None
    else:
        @dataclasses.dataclass
        class ToolCall:
            id: str
            name: str
            arguments: dict

    @dataclasses.dataclass
    class LLMResponse:
        text: str | None = None
        tool_calls: list[ToolCall] | None = None
        finish_reason: str = "stop"

    base_mod.ToolCall = ToolCall
    base_mod.LLMResponse = LLMResponse

    converter_mod = pytypes.ModuleType("pawzochat.llm.converter")
    converter_mod.mcp_tools_to_gemini = lambda tools: [
        {"name": t["name"], "description": t.get("description", ""), "parameters": t.get("inputSchema", {})}
        for t in tools
    ]
    if with_tool_image_messages:
        converter_mod.tool_image_messages = lambda messages: list(messages)

    providers_pkg = pytypes.ModuleType("pawzochat.llm.providers")
    providers_pkg.__path__ = []
    gp_mod = pytypes.ModuleType("pawzochat.llm.providers.gemini_provider")
    gp_mod.logger = logging.getLogger("test.gemini_provider")

    class GeminiProvider:
        provider_type = "gemini"

        def __init__(self, fake_client):
            self._client = fake_client

        def chat(self, messages, tools=None, **kwargs):
            return LLMResponse(text="ORIG_UNPATCHED", finish_reason="stop")

    GeminiProvider.chat.__module__ = gp_mod.__name__
    gp_mod.GeminiProvider = GeminiProvider

    registered = {
        "pawzochat": pkg,
        "pawzochat.core": core_pkg,
        "pawzochat.core.extensions": ext_pkg,
        "pawzochat.core.extensions.api": api_mod,
        "pawzochat.llm": llm_pkg,
        "pawzochat.llm.base": base_mod,
        "pawzochat.llm.converter": converter_mod,
        "pawzochat.llm.providers": providers_pkg,
        "pawzochat.llm.providers.gemini_provider": gp_mod,
    }
    sys.modules.update(registered)
    return saved_modules, gp_mod, base_mod, api_mod


def _restore_modules(saved_modules: dict):
    for name in list(sys.modules):
        if name == "pawzochat" or name.startswith("pawzochat."):
            del sys.modules[name]
    sys.modules.update(saved_modules)


class _FakeModels:
    def __init__(self, responses: list[object]):
        self._responses = list(responses)
        self.calls: list[dict] = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self._responses.pop(0)


class _FakeClient:
    def __init__(self, responses: list[object]):
        self.models = _FakeModels(responses)


def _fake_response(content: genai_types.Content):
    return pytypes.SimpleNamespace(candidates=[pytypes.SimpleNamespace(content=content)])


def _make_ctx(api_mod):
    tmp = Path(tempfile.gettempdir()) / "pawzo_gemini_fix_test"
    return api_mod.PluginContext(
        manifest=None,
        root_dir=tmp,
        config_path=tmp / "config.yaml",
        state_dir=tmp / "state",
        logger=logging.getLogger("test.plugin"),
        config={},
    )


class TestGeminiThoughtFixPlugin(unittest.TestCase):
    def test_parallel_and_multi_step_tool_calls_preserve_signatures_and_filter_thoughts(self):
        saved, gp_mod, base_mod, api_mod = _make_fake_pawzochat_host(host_version="0.2.4")
        try:
            plugin_mod = _load_plugin_module("test_plugin_mod_1")
            plugin = plugin_mod.create_plugin()
            orig_chat = gp_mod.GeminiProvider.chat
            plugin.setup(_make_ctx(api_mod))
            self.assertIsNot(gp_mod.GeminiProvider.chat, orig_chat)

            sig1 = b"\x01\x02\x03\x04sig-step-1"
            sig2 = b"\x05\x06\x07\x08sig-step-2"

            # 第 1 步：思考块 + 并行双工具调用（按 Google 规范仅首 function_call 带签名）
            fc1 = genai_types.Part.from_function_call(name="record_memory", args={"content": "喜欢黑咖啡"})
            fc1.thought_signature = sig1
            fc2 = genai_types.Part.from_function_call(name="web_search", args={"q": "巴黎天气"})
            step1_content = genai_types.Content(
                role="model",
                parts=[
                    genai_types.Part(text="我应该先记住她的偏好再查天气", thought=True),
                    fc1,
                    fc2,
                ],
            )

            # 第 2 步：连续第 2 个工具步骤
            fc3 = genai_types.Part.from_function_call(name="record_memory", args={"content": "巴黎降温"})
            fc3.thought_signature = sig2
            step2_content = genai_types.Content(role="model", parts=[fc3])

            # 第 3 步：思考块 + 正常回复（带异常 <think> 测试）
            step3_content = genai_types.Content(
                role="model",
                parts=[
                    genai_types.Part(text="内部推演：语气要克制低沉", thought=True),
                    genai_types.Part.from_text(text="<think>再确认一下称呼</think>记得多穿一件，巴黎今天降温。"),
                ],
            )

            fake_client = _FakeClient([
                _fake_response(step1_content),
                _fake_response(step2_content),
                _fake_response(step3_content),
            ])
            provider = gp_mod.GeminiProvider(fake_client)

            messages: list[dict] = [
                {"role": "system", "content": "你是测试角色"},
                {"role": "user", "content": "我今天在巴黎喝黑咖啡有点冷"},
            ]

            # 第 1 轮调用
            r1 = provider.chat(messages, model="gemini-3.8-flash")
            self.assertEqual(r1.finish_reason, "tool_use")
            self.assertIsNone(r1.text)
            self.assertEqual(len(r1.tool_calls), 2)
            # 落盘历史绝对不含私有属性
            dumped_history = [dataclasses.asdict(tc) for tc in r1.tool_calls]
            self.assertEqual(set(dumped_history[0].keys()), {"id", "name", "arguments"})

            messages.append({"role": "assistant", "content": r1.text, "tool_calls": r1.tool_calls})
            messages.append({"role": "tool", "_function_name": "record_memory", "content": "ok1"})
            messages.append({"role": "tool", "_function_name": "web_search", "content": "10C"})

            # 第 2 轮调用
            r2 = provider.chat(messages, model="gemini-3.8-flash")
            self.assertEqual(r2.finish_reason, "tool_use")
            self.assertEqual(len(r2.tool_calls), 1)

            sent_step2 = fake_client.models.calls[1]["contents"]
            # 原样回放了 step1_content，签名在 fc1 上且未复制到 fc2
            self.assertIs(sent_step2[1], step1_content)
            self.assertEqual(sent_step2[1].parts[1].thought_signature, sig1)
            self.assertIsNone(sent_step2[1].parts[2].thought_signature)
            # 两个连续 tool 消息合并进了同一个 user Content
            self.assertEqual(sent_step2[2].role, "user")
            self.assertEqual(len(sent_step2[2].parts), 2)

            messages.append({"role": "assistant", "content": r2.text, "tool_calls": r2.tool_calls})
            messages.append({"role": "tool", "_function_name": "record_memory", "content": "ok2"})

            # 第 3 轮最终回复
            r3 = provider.chat(messages, model="gemini-3.8-flash")
            self.assertEqual(r3.finish_reason, "stop")
            self.assertEqual(r3.text, "记得多穿一件，巴黎今天降温。")
            sent_step3 = fake_client.models.calls[2]["contents"]
            self.assertIs(sent_step3[3], step2_content)
            self.assertEqual(sent_step3[3].parts[0].thought_signature, sig2)

            # 停用插件后精确还原且历史 dict 可被原版 ToolCall(**d) 正常反序列化
            plugin.teardown()
            self.assertIs(gp_mod.GeminiProvider.chat, orig_chat)
            reloaded_tc = base_mod.ToolCall(**dumped_history[0])
            self.assertEqual(reloaded_tc.name, "record_memory")
            # 幂等 teardown 不报错
            plugin.teardown()
        finally:
            _restore_modules(saved)

    def test_persisted_history_dict_injects_skip_sentinel_only_for_gemini_3_plus(self):
        saved, gp_mod, _base_mod, api_mod = _make_fake_pawzochat_host(host_version="0.2.4")
        try:
            plugin_mod = _load_plugin_module("test_plugin_mod_2")
            plugin = plugin_mod.create_plugin()
            plugin.setup(_make_ctx(api_mod))

            fake_client = _FakeClient([
                _fake_response(genai_types.Content(role="model", parts=[genai_types.Part.from_text(text="hi3")])),
                _fake_response(genai_types.Content(role="model", parts=[genai_types.Part.from_text(text="hi4")])),
                _fake_response(genai_types.Content(role="model", parts=[genai_types.Part.from_text(text="hi25")])),
            ])
            provider = gp_mod.GeminiProvider(fake_client)
            hist_messages = [
                {"role": "user", "content": "之前帮我记过事"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "h1", "name": "record_memory", "arguments": {"content": "旧记录"}},
                        {"id": "h2", "name": "web_search", "arguments": {"q": "旧查询"}},
                    ],
                },
                {"role": "tool", "_function_name": "record_memory", "content": "已保存"},
                {"role": "tool", "_function_name": "web_search", "content": "结果"},
                {"role": "user", "content": "继续聊"},
            ]

            provider.chat(hist_messages, model="gemini-3.1-pro-preview")
            c3 = fake_client.models.calls[0]["contents"][1]
            wire3 = _common.encode_unserializable_types(c3.model_dump(by_alias=True, exclude_none=True))
            self.assertEqual(wire3["parts"][0]["thoughtSignature"], "skip_thought_signature_validator")
            self.assertNotIn("thoughtSignature", wire3["parts"][1])

            provider.chat(hist_messages, model="gemini-4-pro")
            c4 = fake_client.models.calls[1]["contents"][1]
            wire4 = _common.encode_unserializable_types(c4.model_dump(by_alias=True, exclude_none=True))
            self.assertEqual(wire4["parts"][0]["thoughtSignature"], "skip_thought_signature_validator")

            provider.chat(hist_messages, model="gemini-2.5-pro")
            c25 = fake_client.models.calls[2]["contents"][1]
            self.assertIsNone(c25.parts[0].thought_signature)

            plugin.teardown()
        finally:
            _restore_modules(saved)

    def test_v023_compatibility_and_version_guards(self):
        # 0.2.3 无 tool_image_messages 仍正常生效并合并连续工具返回
        saved, gp_mod, _base_mod, api_mod = _make_fake_pawzochat_host(
            host_version="0.2.3", with_tool_image_messages=False
        )
        try:
            plugin_mod = _load_plugin_module("test_plugin_mod_023")
            plugin = plugin_mod.create_plugin()
            orig_chat = gp_mod.GeminiProvider.chat
            plugin.setup(_make_ctx(api_mod))
            self.assertIsNot(gp_mod.GeminiProvider.chat, orig_chat)

            fake_client = _FakeClient([
                _fake_response(genai_types.Content(role="model", parts=[genai_types.Part.from_text(text="ok")]))
            ])
            provider = gp_mod.GeminiProvider(fake_client)
            provider.chat([
                {"role": "user", "content": "查两个"},
                {"role": "tool", "_function_name": "a", "content": "1"},
                {"role": "tool", "_function_name": "b", "content": "2"},
            ], model="gemini-3.8-flash")
            sent = fake_client.models.calls[0]["contents"]
            self.assertEqual(len(sent[1].parts), 2)
            plugin.teardown()
        finally:
            _restore_modules(saved)

        # 0.2.5 自动退让
        saved, gp_mod, _base_mod, api_mod = _make_fake_pawzochat_host(host_version="0.2.5")
        try:
            plugin_mod = _load_plugin_module("test_plugin_mod_025")
            plugin = plugin_mod.create_plugin()
            orig_chat = gp_mod.GeminiProvider.chat
            plugin.setup(_make_ctx(api_mod))
            self.assertIs(gp_mod.GeminiProvider.chat, orig_chat)
            plugin.teardown()
        finally:
            _restore_modules(saved)

        # ToolCall 已原生含签名字段（定制版 0.2.4）自动退让
        saved, gp_mod, _base_mod, api_mod = _make_fake_pawzochat_host(
            host_version="0.2.4", with_native_signature_field=True
        )
        try:
            plugin_mod = _load_plugin_module("test_plugin_mod_native")
            plugin = plugin_mod.create_plugin()
            orig_chat = gp_mod.GeminiProvider.chat
            plugin.setup(_make_ctx(api_mod))
            self.assertIs(gp_mod.GeminiProvider.chat, orig_chat)
            plugin.teardown()
        finally:
            _restore_modules(saved)

    def test_strip_leaked_think_tags_does_not_corrupt_normal_text(self):
        saved, _gp, _base, _api = _make_fake_pawzochat_host(host_version="0.2.4")
        try:
            plugin_mod = _load_plugin_module("test_plugin_mod_think")
            fn = plugin_mod._strip_leaked_think_tags
            self.assertEqual(fn("普通回复[语音]今晚早点睡"), "普通回复[语音]今晚早点睡")
            self.assertEqual(fn("<think>草稿</think>\n正式回复"), "正式回复")
            self.assertEqual(fn("前文<think>中途思考</think>后文"), "前文后文")
            self.assertEqual(fn("前文<think>未闭合思考"), "前文")
            self.assertEqual(fn("草稿</thought>\n正式回复"), "正式回复")
        finally:
            _restore_modules(saved)

    def test_build_release_outputs_conform_to_official_v024_spec(self):
        env = dict(os.environ)
        env["DOWNLOAD_BASE_URL"] = "https://github.com/qiushendamowang/PawzoChat-Gemini-Fix/releases/download/v1.0.0"
        env["MIN_APP_VERSION"] = "0.2.3"
        env["RELEASE_TAG"] = "v1.0.0"
        env.pop("PLUGIN_SIGNING_KEY", None)

        res = subprocess.run([sys.executable, str(BUILD_SCRIPT)], env=env, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)

        dist = REPO_ROOT / "dist"
        online_zip = dist / "gemini_thought_fix-1.0.0.zip"
        offline_zip = dist / "gemini_thought_fix-offline-1.0.0.zip"
        index_file = dist / "plugin-index.json"

        self.assertTrue(online_zip.exists())
        self.assertTrue(offline_zip.exists())
        self.assertTrue(index_file.exists())

        index = json.loads(index_file.read_text(encoding="utf-8"))
        self.assertEqual(index["pawzochat_plugin_index"], 1)
        self.assertEqual(index["id"], "gemini_thought_fix")
        self.assertEqual(index["version"], "1.0.0")
        self.assertEqual(index["min_app_version"], "0.2.3")
        actual_sha = hashlib.sha256(online_zip.read_bytes()).hexdigest()
        self.assertEqual(index["sha256"], actual_sha)

        with zipfile.ZipFile(online_zip) as zf:
            names = set(zf.namelist())
            self.assertEqual(names, {"plugin.yaml", "plugin.py"})

        with zipfile.ZipFile(offline_zip) as zf:
            names = set(zf.namelist())
            self.assertEqual(
                names,
                {
                    "gemini_thought_fix/plugin.yaml",
                    "gemini_thought_fix/plugin.py",
                    "gemini_thought_fix/config.yaml",
                },
            )
            cfg_text = zf.read("gemini_thought_fix/config.yaml").decode("utf-8")
            self.assertIn("enabled: true", cfg_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
