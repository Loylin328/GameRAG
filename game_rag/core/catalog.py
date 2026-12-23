"""游戏/版本书目：从 data/guides 目录解析可用游戏、版本，并按语义排序。"""

import os
import re
from typing import List

from base import Config


def _version_key(version: str):
    nums = [int(x) for x in re.findall(r"\d+", version)]
    return (nums, version)


def get_games() -> List[dict]:
    games = []
    for game_id, name in Config.GAME_NAMES.items():
        versions = get_versions(game_id)
        if versions:
            games.append({"game_id": game_id, "name": name, "versions": versions, "latest": versions[-1]})
    return games


def get_versions(game_id: str) -> List[str]:
    path = os.path.join(Config.GUIDES_DIR, game_id)
    if not os.path.isdir(path):
        return []
    versions = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
    return sorted(versions, key=_version_key)


def resolve_game_version(game_id: str, version: str = None) -> (str, str):
    """校验并补全 game_id/version（未指定版本时默认最新版本）。非法则抛 ValueError。"""
    if not game_id:
        raise ValueError("必须指定 game_id")
    versions = get_versions(game_id)
    if not versions:
        raise ValueError(f"不支持的游戏: {game_id}")
    if version == "all":
        return game_id, "all"
    if not version or version in ("latest", "auto"):
        return game_id, versions[-1]
    if version not in versions:
        raise ValueError(f"游戏 {game_id} 不存在版本 {version}，可用版本: {versions}")
    return game_id, version


def game_name(game_id: str) -> str:
    return Config.GAME_NAMES.get(game_id, game_id)
