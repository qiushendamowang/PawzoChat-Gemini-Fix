# PawzoChat-Gemini-Fix

面向 **PawzoChat `v0.2.3` / `v0.2.4`** 官方原包的轻量修复插件，解决使用 **Google 官方 API Key（Google AI Studio 原生接口）** 调用 **Gemini 3 / 3.8 / 4+**（如 `gemini-3.8-flash`、`gemini-3.1-pro-preview` 等）时的两个常见问题：

1. **工具调用报 HTTP 400**（例如开启角色自主记记忆、搜索、生图等工具时，因原版丢弃 `thought_signature` 导致 `Function call is missing a thought_signature in functionCall parts`）。
2. **思考过程泄漏到聊天正文或语音朗读**（原版未过滤 `part.thought=True` 思考摘要块）。

Windows / macOS / Linux 官方原包通用，**无需修改或重装 PawzoChat 主程序**，不改动聊天记录格式，日后官方新版修复后可直接卸载。

---

## 安装方式一：网页一键安装（推荐）

1. 打开本机 PawzoChat 管理面板（默认 `http://127.0.0.1:62000`）。
2. 进入 **设置 → 插件管理 → 添加插件**。
3. 粘贴下方索引链接，点击预览并确认安装：

```text
https://github.com/qiushendamowang/PawzoChat-Gemini-Fix/releases/latest/download/plugin-index.json
```

4. 安装完成后，在插件列表找到 **「Gemini 3+ 思考与工具签名修复」**，点击 **启用**（状态变为已启用即可生效，建议结束后开始新对话测试）。

> 如国内网络直连 GitHub 较慢，可开启系统代理后安装，或改用下方离线安装方式。

---

## 安装方式二：离线手动安装（备用，解压即自动启用）

1. 在本仓库 [Releases](https://github.com/qiushendamowang/PawzoChat-Gemini-Fix/releases/latest) 下载 **`gemini_thought_fix-offline-x.x.x.zip`**。
2. **先完全退出 PawzoChat 主程序**（不只是关网页）。
3. 解压得到 `gemini_thought_fix` 文件夹（确认里面直接能看到 `plugin.yaml`、`plugin.py`、`config.yaml`）。
4. 把 `gemini_thought_fix` 整个文件夹复制到 PawzoChat 安装目录下的 `data/plugins/` 中，最终路径为：
   - Windows：`PawzoChat.exe` 同级的 `data\plugins\gemini_thought_fix\plugin.yaml`
   - macOS：`PawzoChat` 可执行文件同级的 `data/plugins/gemini_thought_fix/plugin.yaml`
5. 重新启动 PawzoChat 即可自动启用（可在「设置 → 插件管理」确认状态为已启用）。

> ⚠️ 仅复制 `gemini_thought_fix` 文件夹到 `data/plugins/`，切勿替换整个 `data` 目录。

---

## 适用范围与注意事项

- **仅作用于「Google 原生」服务商**：请在 PawzoChat 模型设置中选用 **Google**（而非把 Google Key 填入「自定义 OpenAI 兼容接口」）。
- **对 Gemini 2.5 / DeepSeek / OpenAI 等其他模型无副作用**。
- **卸载与升级安全**：本插件不往聊天历史文件写入任何非标准字段，随时可在网页点击停用或卸载，不会破坏旧聊天记录；未来官方升级到 `0.2.5+` 或已内置签名修复的版本时，插件会自动检测并跳过，不会覆盖官方新代码。

---

## 开源协议

基于与 PawzoChat 一致的 [AGPL-3.0-or-later](LICENSE) 协议开源。
