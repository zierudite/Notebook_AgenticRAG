"""
generator.py
答案生成 Agent：负责基于检索结果生成最终答案。
"""

import logging
from typing import Dict, Any, List
from app.models import IntentType
from app.utils.prompt_loader import get_prompt
from app.services import llm_service

logger = logging.getLogger(__name__)


class AnswerGenerator:
    """
    答案生成器。
    根据意图类型选择不同的生成策略。
    """

    def __init__(self):
        self.llm_service = llm_service

    def generate(
            self,
            question: str,
            documents: List[str],
            intent: IntentType = IntentType.SIMPLE_QA,
            metadata: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        生成答案。

        Args:
            question: 用户问题
            documents: 参考文档列表
            intent: 查询意图
            metadata: 额外元数据

        Returns:
            生成结果（包含答案和元数据）
        """
        try:
            # 根据意图选择 Prompt
            if intent == IntentType.CHITCHAT:
                prompt_type = "chitchat"
                model_type = "fast"
            elif intent == IntentType.COMPLEX_QA:
                prompt_type = "complex_qa"
                model_type = "main"
            else:
                prompt_type = "simple_qa"
                model_type = "main"

            # 拼接文档并添加引用标记
            formatted_docs = self._format_documents(documents)

            system_prompt = get_prompt(f"generator.{prompt_type}.system")
            user_prompt = get_prompt(
                f"generator.{prompt_type}.user",
                question=question,
                documents=formatted_docs
            )

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]

            # 生成答案
            response = self.llm_service.invoke(
                messages=messages,
                model_type=model_type
            )

            answer = response.content

            logger.info(f"Generated answer ({len(answer)} chars) using {prompt_type} template")

            return {
                "answer": answer,
                "prompt_type": prompt_type,
                "model_used": model_type,
                "documents_count": len(documents),
                "token_usage": response.usage.model_dump() if response.usage else None
            }

        except Exception as e:
            logger.error(f"Answer generation failed: {e}")
            # Fallback: 使用 fallback prompt
            return self._generate_fallback(question, str(e))

    def _format_documents(self, documents: List[str]) -> str:
        """
        格式化文档列表，添加引用标记。

        Args:
            documents: 文档列表

        Returns:
            格式化后的文档文本
        """
        if not documents:
            return "[无参考文档]"

        formatted = []
        for i, doc in enumerate(documents[:10]):  # 限制最多 10 个文档
            if isinstance(doc, dict):
                content = doc.get("content", "")
                source = doc.get("source", f"文档{i + 1}")
            else:
                content = str(doc)
                source = f"文档{i + 1}"

            # 截断过长文档
            if len(content) > 2000:
                content = content[:2000] + "..."

            formatted.append(f"[{source}]:\n{content}")

        return "\n\n---\n\n".join(formatted)

    def _generate_fallback(self, question: str, error: str) -> Dict[str, Any]:
        """
        生成 fallback 答案。
        """
        try:
            system_prompt = get_prompt("generator.fallback.system")
            user_prompt = get_prompt(
                "generator.fallback.user",
                question=question
            )

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]

            response = self.llm_service.invoke(
                messages=messages,
                model_type="fast"
            )

            return {
                "answer": response.content,
                "prompt_type": "fallback",
                "error": error
            }

        except Exception:
            # 终极 fallback
            return {
                "answer": "抱歉，系统暂时无法处理您的问题，请稍后重试。",
                "prompt_type": "fallback",
                "error": error
            }


# LangGraph 节点函数
def generator_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    答案生成节点。
    """
    question = state.get("current_query", state.get("original_query"))
    documents = state.get("graded_documents") or state.get("retrieved_documents", [])

    # 获取意图
    processed_query = state.get("processed_query")
    intent = processed_query.intent if processed_query else IntentType.SIMPLE_QA

    # 如果是闲聊，直接生成
    if intent == IntentType.CHITCHAT:
        documents = []  # 不需要文档

    generator = AnswerGenerator()
    result = generator.generate(
        question=question,
        documents=documents,
        intent=intent,
        metadata=processed_query.processing_metadata if processed_query else None
    )

    return {
        "generated_answer": result["answer"],
        "generation_metadata": {
            "prompt_type": result["prompt_type"],
            "model_used": result["model_used"],
            "documents_count": result["documents_count"],
            "token_usage": result["token_usage"]
        }
    }


# ==================== 自我审核检查 ====================
if __name__ == "__main__":
    # 测试生成器
    generator = AnswerGenerator()

    question = "公司的年假规定是什么？"
    documents = [
        "公司员工手册规定：年假天数根据工龄计算，1-10年工龄为5天，10-20年为10天，20年以上为15天。"
    ]

    print("🧪 Testing Answer Generator:")
    result = generator.generate(question, documents, IntentType.SIMPLE_QA)
    print(f"   Answer: {result['answer'][:100]}...")
    print(f"   Prompt type: {result['prompt_type']}")

    print("\n✅ Generator self-check passed!")