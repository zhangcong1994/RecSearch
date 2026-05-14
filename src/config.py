import os
import re
from typing import Any

import yaml


def load_config(config_path: str = "config.yaml") -> dict[str, Any]:
    """加载YAML配置文件并解析环境变量引用"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return _resolve_env_vars(config)


def _resolve_env_vars(obj: Any) -> Any:
    """递归解析配置中的 ${ENV_VAR} 引用"""
    if isinstance(obj, str):
        pattern = re.compile(r"\$\{([^}]+)\}")
        matches = pattern.findall(obj)
        for var_name in matches:
            env_value = os.environ.get(var_name, "")
            obj = obj.replace(f"${{{var_name}}}", env_value)
        return obj
    elif isinstance(obj, dict):
        return {k: _resolve_env_vars(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_resolve_env_vars(item) for item in obj]
    return obj