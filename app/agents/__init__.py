"""
Agents 层初始化。
提供所有 Agent 节点和工具类。
"""

from app.agents.query_preprocessor import (
    QueryPreprocessor,
    query_preprocessor_node
)

from app.agents.graders import (
    DocumentGrader,
    HallucinationGrader,
    UtilityGrader,
    grade_documents_node,
    grade_hallucination_node,
    grade_utility_node
)

from app.agents.generator import (
    AnswerGenerator,
    generator_node
)

__all__ = [
    # Query Preprocessor
    "QueryPreprocessor",
    "query_preprocessor_node",

    # Graders
    "DocumentGrader",
    "HallucinationGrader",
    "UtilityGrader",
    "grade_documents_node",
    "grade_hallucination_node",
    "grade_utility_node",

    # Generator
    "AnswerGenerator",
    "generator_node",
]


# 快速自检
def _self_check():
    """快速自检所有 Agent 是否可导入"""
    try:
        _ = QueryPreprocessor()
        _ = DocumentGrader()
        _ = HallucinationGrader()
        _ = UtilityGrader()
        _ = AnswerGenerator()
        print("✅ Agents layer self-check passed")
        return True
    except Exception as e:
        print(f"❌ Agents layer self-check failed: {e}")
        return False


if __name__ == "__main__":
    _self_check()