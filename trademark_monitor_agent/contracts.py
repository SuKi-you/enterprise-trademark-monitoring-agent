"""筛选分类和深度分析的 Pydantic 输出模型。通过校验后可作为字典写入主图。"""

from typing import Annotated, Literal

from pydantic import ConfigDict, Field, RootModel, with_config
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


class AnalysisReport(RootModel[AnalysisFields]):
    """分析结论、有出处的支持与不利因素，以及待核事项。"""

    model_config = ConfigDict(revalidate_instances="always")
