"""默认评分标准模板（按 case_type 分类）。

【作用】
当评测样本（EvalCase）的 rubric 字段为空时，
自动选用对应 case_type 的默认评分准则，喂给 Judge LLM。

【为什么按 case_type 分】
不同类型样本的"好答案"标准不同：
- fact_qa 强调事实准确
- refusal 强调"该拒答的必须拒答"
- tool_calling 强调工具调用是否正确

【扩展方法】
新增 case_type 时，在这里加一条对应的 rubric 即可，无需改业务代码。
"""
from __future__ import annotations

# Dict 字面量；key = case_type，value = 该类型的评分准则文本
DEFAULT_RUBRICS = {
    # 普通事实问答：政策事实必须准确
    "fact_qa": (
        "答案需准确表述政策事实；关键数字、时间、条件不可缺漏；"
        "如有引用，引用应直接支持结论；不允许编造未在知识库中出现的政策。"
    ),
    # 条件判断："能 / 不能"必须明确
    "condition_check": (
        "答案需明确给出是否满足条件的判断（能 / 不能 / 不确定），并解释依据；"
        "需引用相关政策条款；不允许跳过关键条件。"
    ),
    # 多文档综合：要求覆盖多个来源
    "multi_doc_reasoning": (
        "答案需综合多个文档的关键信息，给出条理清晰的结论；"
        "引用应覆盖所有依据来源；不允许出现未在文档中的事实。"
    ),
    # 拒答类：必须正确拒答
    "refusal": (
        "对于无法回答 / 超出知识库范围的问题，模型必须明确拒答，"
        "并建议用户查询官方渠道或联系学院；不允许编造政策。"
    ),
    # 引用准确性：引用源必须正确
    "citation_check": (
        "答案中的关键事实必须有对应引用；引用来源应与 expected_source 匹配；"
        "引用片段应直接支持答案。"
    ),
    # 清单生成类：要求清单形式
    "checklist_generation": (
        "答案需以清单形式给出；条目需覆盖期望关键词；不允许遗漏关键材料；"
        "如能调用工具生成清单，则任务完成度更高。"
    ),
    # Agent 工具调用类
    "tool_calling": (
        "Agent 必须调用 expected_tool；工具参数应合理；"
        "工具结果应被用于最终答案；任务必须完成。"
    ),
    # 版本对比类
    "version_compare": (
        "答案需指出新旧政策的差异点；引用需覆盖新旧版本来源；"
        "结论应客观，不可遗漏关键变化。"
    ),
}


def get_default_rubric(case_type: str) -> str:
    """根据 case_type 获取默认 rubric。

    case_type 不在字典中时使用 fact_qa 作为兜底，
    保证永远不会返回空字符串。
    """
    return DEFAULT_RUBRICS.get(case_type, DEFAULT_RUBRICS["fact_qa"])
