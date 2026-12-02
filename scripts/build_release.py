# PawzoChat-Gemini-Fix 发布打包脚本（遵循 PawzoChat 插件开发指南 §18）
# 用法示例：
#   DOWNLOAD_BASE_URL=https://github.com/qiushendamowang/PawzoChat-Gemini-Fix/releases/download/v1.0.0 \
#   MIN_APP_VERSION=0.2.3 python scripts/build_release.py

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import zipfile
from pathlib import Path
from urllib.parse import quote

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_ROOT = REPO_ROOT / "plugin"
OUT_DIR = REPO_ROOT / "dist"


def _write_deterministic_zip(archive: Path, entries: list[tuple[str, bytes]]) -> None:
    """以固定时间戳写入规范 ZIP，保证产物可复现。"""
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for arcname, data in sorted(entries, key=lambda item: item[0]):
            info = zipfile.ZipInfo(arcname, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)


def main() -> None:
    manifest = yaml.safe_load((PLUGIN_ROOT / "plugin.yaml").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("plugin.yaml 必须是 YAML 对象")

    if "platforms" in manifest:
        platforms = manifest["platforms"]
        if (
            not isinstance(platforms, list)
            or not platforms
            or any(not isinstance(item, str) or item not in {"windows", "macos", "linux"} for item in platforms)
            or len(set(platforms)) != len(platforms)
        ):
            raise ValueError("platforms 必须是不重复的非空数组，可选 windows、macos、linux")

    plugin_id = manifest["id"]
    version = manifest["version"]
    assert isinstance(plugin_id, str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]*", plugin_id), "插件 id 非法"
    assert isinstance(version, str), "manifest.version 必须是字符串"

    tag = os.environ.get("RELEASE_TAG", "v" + version)
    assert tag == "v" + version, f"tag ({tag}) 必须与 manifest.version ({version}) 对应"

    base_url = os.environ["DOWNLOAD_BASE_URL"].rstrip("/")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 官方网页「添加插件」标准在线 ZIP（根目录放 plugin.yaml，不含 config.yaml）
    online_archive = OUT_DIR / f"{plugin_id}-{version}.zip"
    excluded = {"config.yaml", ".install.json", "state", ".git"}
    online_entries: list[tuple[str, bytes]] = []
    for path in sorted(PLUGIN_ROOT.rglob("*")):
        rel = path.relative_to(PLUGIN_ROOT)
        if rel.parts[0] in excluded or "__pycache__" in rel.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        if path.is_symlink():
            raise ValueError(f"不能发布符号链接: {rel}")
        if path.is_file():
            online_entries.append((rel.as_posix(), path.read_bytes()))
    _write_deterministic_zip(online_archive, online_entries)

    with online_archive.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()

    # 2. 离线手动安装 ZIP（顶层为 <plugin_id>/，自带 enabled: true，不包外层 data/ 避免 Mac 误替换）
    offline_archive = OUT_DIR / f"{plugin_id}-offline-{version}.zip"
    offline_entries: list[tuple[str, bytes]] = [
        (f"{plugin_id}/{arcname}", data) for arcname, data in online_entries
    ]
    offline_config = yaml.safe_dump({"enabled": True, "settings": {}}, allow_unicode=True, sort_keys=False)
    offline_entries.append((f"{plugin_id}/config.yaml", offline_config.encode("utf-8")))
    _write_deterministic_zip(offline_archive, offline_entries)

    # 3. 官方标准插件索引 plugin-index.json
    changelog_path = REPO_ROOT / "RELEASE_NOTES.md"
    index: dict = {
        "pawzochat_plugin_index": 1,
        "id": plugin_id,
        "version": version,
        "download_url": base_url + "/" + quote(online_archive.name),
        "sha256": checksum,
        "name": manifest.get("name", plugin_id),
        "description": manifest.get("description", ""),
        "author": manifest.get("author", ""),
        "changelog": changelog_path.read_text(encoding="utf-8").strip() if changelog_path.exists() else "",
    }
    min_app_version = os.environ.get("MIN_APP_VERSION", "").strip()
    if min_app_version:
        index["min_app_version"] = min_app_version
    if "platforms" in manifest:
        index["platforms"] = manifest["platforms"]

    # 未配置密钥时发布无签名索引；配置后使用 Ed25519 对规范字段签名
    if os.environ.get("PLUGIN_SIGNING_KEY"):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        private = Ed25519PrivateKey.from_private_bytes(
            base64.b64decode(os.environ["PLUGIN_SIGNING_KEY"], validate=True)
        )
        index["public_key"] = base64.b64encode(private.public_key().public_bytes_raw()).decode("ascii")
        fields = ("download_url", "id", "min_app_version", "pawzochat_plugin_index", "sha256", "version")
        signed = {k: index.get(k, "") for k in fields}
        if "platforms" in index:
            signed["platforms"] = index["platforms"]
        payload = json.dumps(
            signed, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
        index["signature"] = base64.b64encode(private.sign(payload)).decode("ascii")

    index_path = OUT_DIR / "plugin-index.json"
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已生成 {online_archive.name}、{offline_archive.name} 和 {index_path.name}")
    print(f"SHA-256 ({online_archive.name}): {checksum}")


if __name__ == "__main__":
    main()
