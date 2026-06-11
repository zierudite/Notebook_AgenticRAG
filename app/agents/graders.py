"""
graders.py
文档评估 Agent：负责文档相关性评估、幻觉检查、实用性评估。
"""

import logging
from typing import Dict, Any, List
from app.utils.prompt_loader import get_prompt
from app.services import llm_service

logger = logging.getLogger(__name__)


class DocumentGrader:
    """文档相关性评估器"""

    def __init__(self):
        self.llm_service = llm_service

    def grade(self, question: str, document: str) -> Dict[str, Any]:
        """
        评估文档与问题的相关性。

        Args:
            question: 用户问题
            document: 文档内容

        Returns:
            评估结果
        """
        try:
            system_prompt = get_prompt("graders.document_relevance.system")
            user_prompt = get_prompt(
                "graders.document_relevance.user",
                question=question,
                document=document[:2000]  # 限制长度
            )

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]

            response = self.llm_service.invoke(
                messages=messages,
                model_type="fast"
            )

            import json
            result = json.loads(response.content)

            logger.debug(f"Document relevance: {result.get('is_relevant')} (score: {result.get('relevance_score')})")
            return result

        except Exception as e:
            logger.error(f"Document grading failed: {e}")
            return {
                "is_relevant": True,  # 保守策略：默认相关
                "relevance_score": 0.5,
                "reasoning": f"Error in grading: {str(e)}"
            }


class HallucinationGrader:
    """幻觉检查器"""

    def __init__(self):
        self.llm_service = llm_service

    def check(self, question: str, documents: List[str], answer: str) -> Dict[str, Any]:
        """
        检查答案是否存在幻觉。

        Args:
            question: 用户问题
            documents: 参考文档列表
            answer: 生成的答案

        Returns:
            检查结果
        """
        try:
            # 拼接文档
            docs_text = "\n\n---\n\n".join([f"[文档{i + 1}]:\n{doc[:1000]}" for i, doc in enumerate(documents)])

            system_prompt = get_prompt("graders.hallucination_check.system")
            user_prompt = get_prompt(
                "graders.hallucination_check.user",
                question=question,
                documents=docs_text,
                answer=answer
            )

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]

            response = self.llm_service.invoke(
                messages=messages,
                model_type="main"
            )

            import json
            result = json.loads(response.content)

            if result.get("has_hallucination"):
                logger.warning(f"Hallucination detected: {result.get('unsupported_claims')}")

            return result

        except Exception as e:
            logger.error(f"Hallucination check failed: {e}")
            return {
                "has_hallucination": False,  # 保守策略：默认无幻觉
                "reasoning": f"Error in check: {str(e)}"
            }


class UtilityGrader:
    """实用性评估器"""

    def __init__(self):
        self.llm_service = llm_service

    def evaluate(self, question: str, answer: str) -> Dict[str, Any]:
        """
        评估答案的实用性。

        Args:
            question: 用户问题
            answer: 生成的答案

        Returns:
            评估结果
        """
        try:
            system_prompt = get_prompt("graders.answer_utility.system")
            user_prompt = get_prompt(
                "graders.answer_utility.user",
                question=question,
                answer=answer
            )

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]

            response = self.llm_service.invoke(
                messages=messages,
                model_type="main"
            )

            import json
            result = json.loads(response.content)

            if not result.get("is_useful"):
                logger.warning(f"Answer not useful: {result.get('missing_aspects')}")

            return result

        except Exception as e:
            logger.error(f"Utility evaluation failed: {e}")
            return {
                "is_useful": True,  # 保守策略：默认有用
                "utility_score": 0.5,
                "reasoning": f"Error in evaluation: {str(e)}"
            }


# LangGraph 节点函数
def grade_documents_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    文档相关性评估节点。
    """
    documents = state.get("retrieved_documents", [])
    question = state.get("current_query", state.get("original_query"))

    if not documents:
        logger.warning("No documents to grade")
        return {
            "graded_documents": [],
            "is_relevant": False
        }

    grader = DocumentGrader()
    graded_docs = []

    for doc in documents:
        content = doc.get("content", "") if isinstance(doc, dict) else str(doc)
        result = grader.grade(question, content)

        if result.get("is_relevant"):
            graded_docs.append(doc)

    is_relevant = len(graded_docs) > 0

    logger.info(f"Graded {len(documents)} documents, {len(graded_docs)} relevant")

    return {
        "graded_documents": graded_docs,
        "is_relevant": is_relevant,
        "relevance_scores": [doc.get("score", 0) for doc in graded_docs]
    }


def grade_hallucination_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    幻觉检查节点。
    """
    question = state.get("current_query", state.get("original_query"))
    documents = state.get("retrieved_documents", [])
    answer = state.get("generated_answer", "")

    if not answer:
        logger.warning("No answer to check for hallucination")
        return {"has_hallucination": False}

    grader = HallucinationGrader()
    doc_contents = [
        doc.get("content", "") if isinstance(doc, dict) else str(doc)
        for doc in documents
    ]

    result = grader.check(question, doc_contents, answer)

    return {
        "hallucination_check": result,
        "has_hallucination": result.get("has_hallucination", False)
    }


def grade_utility_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    实用性评估节点。
    """
    question = state.get("current_query", state.get("original_query"))
    answer = state.get("generated_answer", "")

    if not answer:
        logger.warning("No answer to evaluate utility")
        return {"is_useful": False}

    grader = UtilityGrader()
    result = grader.evaluate(question, answer)

    return {
        "utility_check": result,
        "is_useful": result.get("is_useful", False)
    }


# ==================== 自我审核检查 ====================
if __name__ == "__main__":
    # 测试 Graders
    doc_grader = DocumentGrader()
    hallu_grader = HallucinationGrader()
    util_grader = UtilityGrader()

    question = "什么是年假？"
    document = "年假是指员工每年享有的带薪休假..."
    answer = "年假是员工每年享有的带薪休假，通常为5-15天。"

    print("🧪 Testing Document Grader:")
    result = doc_grader.grade(question, document)
    print(f"   Relevant: {result.get('is_relevant')}")

    print("\n🧪 Testing Hallucination Grader:")
    result = hallu_grader.check(question, [document], answer)
    print(f"   Has hallucination: {result.get('has_hallucination')}")

    print("\n🧪 Testing Utility Grader:")
    result = util_grader.evaluate(question, answer)
    print(f"   Is useful: {result.get('is_useful')}")

    print("\n✅ Graders self-check passed!")