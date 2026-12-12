"""筛选分类和深度分析的 Pydantic 输出模型。通过校验后可作为字典写入主图。"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel, with_config
from typing_extensions import TypedDict

TriageCategory = Literal["ignore", "monitor", "deep_analysis"]


@with_config(ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True, str_min_length=1))
class ContractFields(TypedDict):
    """所有输出对象共用的校验规则，包括嵌套的引用。"""


class TriageFields(ContractFields):
    category: TriageCategory
    confidence: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class EvidenceReference(ContractFields):
    """用材料标识和原文位置定位一条证据。"""

    source_id: str
    locator: str


class CitedFinding(ContractFields):
    statement: str
    references: Annotated[list[EvidenceReference], Field(min_length=1)]


class AnalysisFields(ContractFields):
    """支持因素和不利因素需逐条附上引用，待核实的事项列入证据缺口。"""

    conclusion: str
    supporting_factors: list[CitedFinding]
    adverse_factors: list[CitedFinding]
    evidence_gaps: list[str]


class TriageResult(RootModel[TriageFields]):
    """分类建议及置信度。"""

    model_config = ConfigDict(revalidate_instances="always")


class TriageAssessment(BaseModel):
    """模型输出的公告比对结果，由业务规则换算成初筛分类。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    brief_reason: str = Field(
        min_length=1, description="简述两方标识的字形、读音、含义和指定商品或服务的比对依据。"
    )
    mark_similarity: Literal[
        "exact_or_core_contained",
        "full_pinyin_or_homophone",
        "translation_or_high_similar",
        "single_char_coincidence",
        "unrelated",
    ] = Field(
        description=(
            "标识近似类型，优先识别完整拼音或整体同音不同字。"
            "英文直译和仍易混淆的近音字、形近字变体属于 translation_or_high_similar。"
            "整体音、形、义均完全无关且仅巧合重合一个常见字时才选 single_char_coincidence。"
        )
    )
    goods_relation: Literal[
        "same_or_similar", "cross_class_related", "cross_class_unrelated", "insufficient_info",
    ] = Field(
        description=(
            "优先比较具体商品或服务。仅有尼斯类号时按常规行业边界判断。"
            "跨类有常见上下游、渠道或场景交叉选 cross_class_related，明显无商业交集选 cross_class_unrelated。"
            "确实无法判断时才选 insufficient_info。"
        )
    )
    has_ambiguity_or_conflict: bool = Field(
        description=(
            "只有信息缺失或冲突实质性影响分类结论时为 true。"
            "标识已明确无关或仅单字巧合时，缺少商品清单本身不构成歧义。"
        )
    )


class AnalysisReport(RootModel[AnalysisFields]):
    """分析结论、有出处的支持与不利因素，以及待核事项。"""

    model_config = ConfigDict(revalidate_instances="always")
