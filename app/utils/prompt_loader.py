"""
Prompt 模板加载与管理工具。
从 YAML 文件加载 Prompt 模板，支持变量替换和版本管理。
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from functools import lru_cache
import logging

logger = logging.getLogger(__name__)


class PromptLoader:
    """
    Prompt 模板加载器。
    支持从 YAML 文件加载模板，并提供变量替换功能。
    """

    def __init__(self, prompts_file: Optional[str] = None):
        """
        Args:
            prompts_file: Prompt YAML 文件路径。如果为 None，使用默认路径。
        """
        if prompts_file is None:
            # 默认路径：config/prompts.yaml
            self.prompts_file = Path(__file__).parent.parent.parent / "config" / "prompts.yaml"
        else:
            self.prompts_file = Path(prompts_file)

        self._prompts: Optional[Dict[str, Any]] = None
        self._load_prompts()

    def _load_prompts(self):
        """加载 Prompt YAML 文件"""
        if not self.prompts_file.exists():
            raise FileNotFoundError(f"Prompt file not found: {self.prompts_file}")

        try:
            with open(self.prompts_file, 'r', encoding='utf-8') as f:
                self._prompts = yaml.safe_load(f)
            logger.info(f"✅ Loaded prompts from {self.prompts_file}")
        except yaml.YAMLError as e:
            logger.error(f"Failed to parse prompts YAML: {e}")
            raise

    def reload(self):
        """重新加载 Prompt 文件（用于热更新）"""
        logger.info("Reloading prompts...")
        self._load_prompts()

    def get(self, path: str, default: Optional[str] = None) -> Optional[str]:
        """
        根据路径获取 Prompt 模板。

        Args:
            path: 点分隔的路径，如 "query_preprocessor.intent_recognition.system"
            default: 默认值（如果路径不存在）

        Returns:
            Prompt 模板字符串
        """
        if not self._prompts:
            raise RuntimeError("Prompts not loaded")

        keys = path.split('.')
        value = self._prompts

        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                if default is not None:
                    logger.warning(f"Prompt path '{path}' not found, using default")
                    return default
                raise KeyError(f"Prompt path '{path}' not found")

        if not isinstance(value, str):
            raise TypeError(f"Prompt at '{path}' is not a string, got {type(value)}")

        return value

    def format(self, path: str, **kwargs) -> str:
        """
        获取并格式化 Prompt 模板。

        Args:
            path: Prompt 路径
            **kwargs: 格式化参数

        Returns:
            格式化后的 Prompt
        """
        template = self.get(path)

        try:
            return template.format(**kwargs)
        except KeyError as e:
            logger.error(f"Missing format parameter {e} for prompt '{path}'")
            raise

    def get_system_prompt(self, name: str, **kwargs) -> str:
        """获取系统 Prompt"""
        return self.format(f"system.{name}", **kwargs) if kwargs else self.get(f"system.{name}")

    def get_agent_prompt(self, agent: str, prompt_type: str, **kwargs) -> str:
        """获取 Agent Prompt"""
        return self.format(f"{agent}.{prompt_type}", **kwargs) if kwargs else self.get(f"{agent}.{prompt_type}")

    def list_prompts(self) -> list:
        """列出所有可用的 Prompt 路径"""

        def _flatten(d, parent_key='', sep='.'):
            items = []
            for k, v in d.items():
                new_key = f"{parent_key}{sep}{k}" if parent_key else k
                if isinstance(v, dict):
                    items.extend(_flatten(v, new_key, sep=sep))
                else:
                    items.append(new_key)
            return items

        return _flatten(self._prompts)

    def validate_prompts(self) -> list:
        """
        验证 Prompt 模板的完整性。

        Returns:
            错误信息列表
        """
        errors = []

        # 必需的 Prompt 路径
        required_paths = [
            "query_preprocessor.intent_recognition.system",
            "query_preprocessor.intent_recognition.user",
            "query_preprocessor.query_decomposition.system",
            "query_preprocessor.query_decomposition.user",
            "query_preprocessor.query_rewrite.system",
            "query_preprocessor.query_rewrite.user",
            "graders.document_relevance.system",
            "graders.document_relevance.user",
            "graders.hallucination_check.system",
            "graders.hallucination_check.user",
            "graders.answer_utility.system",
            "graders.answer_utility.user",
            "generator.simple_qa.system",
            "generator.simple_qa.user",
            "generator.complex_qa.system",
            "generator.complex_qa.user",
        ]

        for path in required_paths:
            try:
                self.get(path)
            except KeyError:
                errors.append(f"Missing required prompt: {path}")

        return errors


# 全局单例实例
@lru_cache(maxsize=1)
def get_prompt_loader() -> PromptLoader:
    """获取全局 PromptLoader 实例（单例）"""
    return PromptLoader()


# 便捷函数
def get_prompt(path: str, **kwargs) -> str:
    """获取 Prompt 模板（便捷函数）"""
    loader = get_prompt_loader()
    return loader.format(path, **kwargs) if kwargs else loader.get(path)


def reload_prompts():
    """重新加载所有 Prompts"""
    loader = get_prompt_loader()
    loader.reload()
    get_prompt_loader.cache_clear()


# ==================== 自我审核检查 ====================
if __name__ == "__main__":
    # 测试 Prompt 加载
    loader = PromptLoader()

    print("📋 Available Prompts:")
    for path in loader.list_prompts()[:10]:  # 显示前 10 个
        print(f"  - {path}")

    print("\n🧪 Testing Prompt Formatting:")

    # 测试意图识别 Prompt
    intent_prompt = loader.format(
        "query_preprocessor.intent_recognition.user",
        query="公司的年假规定是什么？"
    )
    print(f"Intent Prompt: {intent_prompt[:100]}...")

    # 测试文档相关性 Prompt
    relevance_prompt = loader.format(
        "graders.document_relevance.user",
        question="什么是年假？",
        document="年假是指..."
    )
    print(f"Relevance Prompt: {relevance_prompt[:100]}...")

    # 测试验证
    errors = loader.validate_prompts()
    if errors:
        print(f"\n❌ Validation Errors:")
        for error in errors:
            print(f"  - {error}")
    else:
        print("\n✅ All prompts validated successfully!")

    # 测试便捷函数
    prompt = get_prompt("generator.simple_qa.system")
    print(f"\n✅ get_prompt() works: {prompt[:50]}...")

    print("\n✅ Prompt loader self-check passed!")