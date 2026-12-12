"""商标检索工具，包括已授权案卷的工具工厂和单独使用的离线假数据工具。"""

from collections.abc import Iterable, Sequence
from copy import deepcopy
from datetime import date
from typing import Annotated, Self

from langchain_core.tools import BaseTool, tool
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from .mock_db import DAILY_ANNOUNCEMENTS, EXTERNAL_HISTORY, INTERNAL_EVIDENCE, INTERNAL_RIGHTS
from .private_records import CaseRecords


class ToolArguments(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)


Identifier = Annotated[str, Field(min_length=1, max_length=256)]
Query = Annotated[str, Field(min_length=1, max_length=256)]
Limit = Annotated[int, Field(ge=1, le=20)]


def _check_date(value: str) -> str:
    date.fromisoformat(value)
    return value


IsoDate = Annotated[str, Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"), AfterValidator(_check_date)]


class AnnouncementArgs(ToolArguments):
    application_number: Identifier | None = Field(default=None, description="公告记载的申请号，保留前导零。可只传期号。")
    issue: Identifier | None = Field(default=None, description="公告期号，同一申请有多期记录时用它指定一期。")

    @model_validator(mode="after")
    def require_identifier(self) -> Self:
        if self.application_number is None and self.issue is None:
            raise ValueError("请提供申请号、期号或两者")
        return self


class EvidenceSearchArgs(ToolArguments):
    query: Query = Field(description="一个用于匹配的材料关键词，例如服务名称或销售渠道。")
    limit: Limit = Field(default=10, description="最多返回的命中数，范围为 1 至 20。")


class RightsSearchArgs(ToolArguments):
    query: Query = Field(description="商标文字、已登记的别名或商品服务关键词。")
    nice_class: Annotated[int, Field(ge=1, le=45)] | None = Field(
        default=None, description="尼斯类别，1 至 45；省略时在授权范围内跨类检索。"
    )
    limit: Limit = Field(default=10, description="最多返回的命中数，范围为 1 至 20。")


class RecordArgs(ToolArguments):
    registration_number: Identifier | None = Field(default=None, description="企业档案记载的注册号，与申请号选填其一。")
    application_number: Identifier | None = Field(default=None, description="企业档案记载的申请号，与注册号选填其一。")
    as_of: IsoDate = Field(description="拟核对权利状态的日期，使用 YYYY-MM-DD，例如 2026-06-30。")

    @model_validator(mode="after")
    def require_one_number(self) -> Self:
        if (self.registration_number is None) == (self.application_number is None):
            raise ValueError("申请号和注册号应提供其中一个")
        return self


class ExcerptArgs(ToolArguments):
    source_id: Identifier = Field(description="其他案卷工具返回的材料标识，原样传入。")
    locator: Annotated[str, Field(min_length=1, max_length=512)] = Field(
        description="与材料标识配对的原文位置，例如“第3页第2段”，原样传入。"
    )


def create_private_tools(records: CaseRecords, *, mcp_tool_names: Iterable[str]) -> tuple[BaseTool, ...]:
    """绑定经授权的案卷；mcp_tool_names 传入本轮所有第三方 tools/list 页中的原名。"""

    @tool("enterprise_get_announcement", args_schema=AnnouncementArgs)
    def get_announcement(application_number: str | None = None, issue: str | None = None) -> dict:
        """按申请号、公告期号或两者读取本案已入库的初审公告，核对申请人、公告日和指定项目。
        record 为 null 表示没有唯一匹配；如有多期或同一期多件，可同时指定两个编号。
        """
        return {"record": records.announcement(application_number, issue)}

    @tool("enterprise_search_company_prior_rights", args_schema=RightsSearchArgs)
    def search_company_prior_rights(query: str, nice_class: int | None = None, limit: int = 10) -> dict:
        """在本企业授权的权利台账中查找候选引证商标。用品牌、别名或项目关键词检索，
        可指定尼斯类别。matches 给出候选及出处；空列表仅表示本次台账检索无命中。
        """
        return {"matches": records.search_rights(query, nice_class, limit)}

    @tool("enterprise_get_trademark_record", args_schema=RecordArgs)
    def get_trademark_record(
        as_of: str, registration_number: str | None = None, application_number: str | None = None,
    ) -> dict:
        """按申请号或注册号（二选一）核对指定日期的企业档案，返回截至该日最近一份有依据的状态记录、
        权利人、项目和出处。没有该日或更早的记录时 record 为 null。
        """
        record = records.trademark_record(registration_number, date.fromisoformat(as_of), application_number)
        return {"record": record}

    @tool("enterprise_search_case_evidence", args_schema=EvidenceSearchArgs)
    def search_case_evidence(query: str, limit: int = 10) -> dict:
        """在本案授权证据中查找支持或削弱某项事实的材料，例如检索“线下门店”核对销售渠道。
        matches 返回命中线索及原文位置；需要逐字引用时再读取对应摘录。
        """
        return {"matches": records.search_evidence(query, limit)}

    @tool("enterprise_read_source_excerpt", args_schema=ExcerptArgs)
    def read_source_excerpt(source_id: str, locator: str) -> dict:
        """用已有材料标识和原文位置精确读取一段获准引用的原文，并返回相同的引用坐标。
        仅接受本案快照中的坐标；record 为 null 表示该片段不可用。
        """
        return {"record": records.excerpt(source_id, locator)}

    private_tools = (
        get_announcement, search_company_prior_rights, get_trademark_record,
        search_case_evidence, read_source_excerpt,
    )
    duplicates = {t.name for t in private_tools}.intersection(mcp_tool_names)
    if duplicates:
        raise ValueError(f"私有工具与 MCP 工具重名：{', '.join(sorted(duplicates))}")
    return private_tools


# 离线环境直接使用这四个工具，不经过案卷工具工厂或 MCP 目录。
class MockNameArgs(ToolArguments):
    name: Query = Field(description="完整商标名或名称片段，例如“栖川”。")


class MockEvidenceArgs(ToolArguments):
    query: Query = Field(description="要在证据关键词或原文中查找的文字，例如“线下门店”。")


class LocalAnnouncementArgs(ToolArguments):
    name: Query | None = Field(default=None, description="完整商标名或名称片段。")
    application_number: Identifier | None = Field(default=None, description="精确的申请号，保留前导零。")

    @model_validator(mode="after")
    def require_selector(self) -> Self:
        if self.name is None and self.application_number is None:
            raise ValueError("请提供商标名、申请号或两者")
        return self


def _find_mock_marks(rows: Sequence[dict], name: str) -> list[dict]:
    key = name.strip().casefold()
    return deepcopy([row for row in rows if key in row["name"].casefold()])


def _find_local_announcements(
    announcements: Sequence[dict], *, name: str | None = None, application_number: str | None = None,
) -> list[dict]:
    key = name.strip().casefold() if name is not None else None
    matches = []
    for row in announcements:
        number = row.get("application_number")
        mark = row.get("name")
        if type(number) not in (str, int) or not isinstance(mark, str) or not mark.strip():
            continue
        number = str(number).strip()
        if not number or (application_number is not None and application_number != number):
            continue
        if key is not None and key not in mark.casefold():
            continue
        issue = row.get("issue")
        locator = f"初审公告记录（{issue}）" if issue else "初审公告记录"
        matches.append({**row, "source_id": f"ANN-{number}", "locator": locator})
    return deepcopy(matches)


@tool(args_schema=MockNameArgs)
def get_daily_announcement(name: str) -> list[dict]:
    """公有数据（本地模拟公告）。第 1、2 步按名称片段查本批入库公告，返回商标名、类别和申请号；无命中返回空列表。"""
    return _find_local_announcements(DAILY_ANNOUNCEMENTS, name=name)


@tool(args_schema=MockNameArgs)
def search_trademark_registry(name: str) -> list[dict]:
    """公有工具（本地模拟 MCP）。按名称片段检索历史商标，返回商标名、类别和注册状态；无命中返回空列表。"""
    matches = _find_mock_marks(EXTERNAL_HISTORY, name)
    for row in matches:
        row.update(source_id=f"REG-{row['name']}-{row['nice_class']}", locator="外部商标注册库记录")
    return matches


@tool(args_schema=MockNameArgs)
def enterprise_search_company_prior_rights(name: str) -> list[dict]:
    """私有工具（本地模拟企业台账）。按名称片段查自有商标，返回类别及权利起止日期；包含已到期记录，无命中返回空列表。"""
    matches = _find_mock_marks(INTERNAL_RIGHTS, name)
    for row in matches:
        row.update(source_id=f"PRIOR-{row['name']}-{row['nice_class']}", locator="企业自有权利台账")
    return matches


@tool(args_schema=MockEvidenceArgs)
def enterprise_search_case_evidence(query: str) -> list[dict]:
    """私有工具（本地模拟案卷）。在证据关键词和原文中查找文字片段，返回文件 ID、关键词和原文摘录；无命中返回空列表。"""
    key = query.strip().casefold()
    hits = [
        {**row, "source_id": row["file_id"], "locator": "企业内部案卷摘录"}
        for row in INTERNAL_EVIDENCE
        if key in row["excerpt"].casefold() or any(key in word.casefold() for word in row["keywords"])
    ]
    return deepcopy(hits)


def create_local_tools(announcements: Sequence[dict] = DAILY_ANNOUNCEMENTS) -> dict[str, BaseTool]:
    """为一轮分析绑定入库公告批次，并配上其余离线检索工具。"""

    @tool("get_daily_announcement", args_schema=LocalAnnouncementArgs)
    def search_announcements(name: str | None = None, application_number: str | None = None) -> list[dict]:
        """公有数据（本轮入库公告）。按名称片段或精确申请号查询，可同时指定二者。
        命中记录附有可引用的 source_id 和 locator，无命中返回空列表。
        """
        return _find_local_announcements(announcements, name=name, application_number=application_number)

    tools = (search_announcements, search_trademark_registry,
             enterprise_search_company_prior_rights, enterprise_search_case_evidence)
    return {tool.name: tool for tool in tools}
