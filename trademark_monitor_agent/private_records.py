"""企业内网导出的一份已授权案卷快照。授权和选取版本由提供快照的业务服务负责。"""

from collections.abc import Iterable
from datetime import date
from itertools import islice
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator


Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]
Locator = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]
NiceClass = Annotated[int, Field(ge=1, le=45)]
TextList = Annotated[tuple[Text, ...], Field(strict=False)]
ClassList = Annotated[tuple[NiceClass, ...], Field(strict=False)]


class _SnapshotRow(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class _CitedRow(_SnapshotRow):
    source_id: Identifier
    locator: Locator


class Announcement(_CitedRow):
    application_number: Identifier
    issue: Identifier
    mark: Text
    applicant: Text
    published_on: date
    goods_services: TextList


class PriorRight(_CitedRow):
    registration_number: Identifier
    mark: Text
    aliases: TextList = ()
    classes: ClassList
    goods_services: TextList
    owner: Text | None = None


class TrademarkRecord(_CitedRow):
    registration_number: Identifier | None = None
    application_number: Identifier | None = None
    effective_on: date
    mark: Text
    owner: Text
    status: Text
    classes: ClassList
    goods_services: TextList

    @model_validator(mode="after")
    def require_number(self) -> Self:
        if self.application_number is None and self.registration_number is None:
            raise ValueError("商标档案至少需要申请号或注册号之一")
        return self


class SourceExcerpt(_CitedRow):
    """由内网预先切分、可逐字引用的授权片段，保留原有空白字符。"""

    kind: Literal["announcement", "right", "trademark", "evidence"]
    title: Text | None = None
    text: Annotated[str, Field(min_length=1, max_length=4000)]

    @field_validator("text")
    @classmethod
    def require_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("引用片段须包含原文")
        return value


def _contains(query: str, fields: Iterable[str]) -> bool:
    keyword = query.casefold()
    return any(keyword in field.casefold() for field in fields)


class CaseRecords(_SnapshotRow):
    """仅装入本企业、本案、本版本可供模型读取的资料。各记录集合按内网导出顺序排列。"""

    company_id: Text
    case_id: Text
    version: Text
    announcements: tuple[Announcement, ...] = Field(default=(), strict=False)
    prior_rights: tuple[PriorRight, ...] = Field(default=(), strict=False)
    trademark_records: tuple[TrademarkRecord, ...] = Field(default=(), strict=False)
    excerpts: tuple[SourceExcerpt, ...] = Field(default=(), strict=False)

    @model_validator(mode="after")
    def require_unique_sources_and_status_dates(self) -> Self:
        locations = {(row.source_id, row.locator) for row in self.excerpts}
        if len(locations) != len(self.excerpts):
            raise ValueError("每个 source_id、locator 组合只能对应一段原文")
        for field in ("registration_number", "application_number"):
            dates = [(getattr(row, field), row.effective_on) for row in self.trademark_records
                     if getattr(row, field) is not None]
            if len(set(dates)) != len(dates):
                raise ValueError(f"同一 {field} 在同一生效日只能有一份状态快照")
        return self

    def announcement(self, application_number: str | None = None, issue: str | None = None) -> dict | None:
        """按申请号、公告期号或二者的交集查找，条件唯一确定一条记录才返回。"""
        if application_number is None and issue is None:
            raise ValueError("查询公告需要申请号或公告期号")
        matches = [
            row for row in self.announcements
            if (application_number is None or row.application_number == application_number)
            and (issue is None or row.issue == issue)
        ]
        return matches[0].model_dump(mode="json") if len(matches) == 1 else None

    def search_rights(self, query: str, nice_class: int | None, limit: int) -> list[dict]:
        """按商标名、别名、注册号、商品或服务的文字片段匹配，可限定尼斯类别。"""
        matches = (
            row for row in self.prior_rights
            if (nice_class is None or nice_class in row.classes)
            and _contains(query, (row.mark, row.registration_number, *row.aliases, *row.goods_services))
        )
        return [row.model_dump(mode="json") for row in islice(matches, limit)]

    def trademark_record(
        self, registration_number: str | None, as_of: date, application_number: str | None = None,
    ) -> dict | None:
        """返回截至指定日期已生效的最近一条已收录记录，结果保留该记录的生效日。"""
        if registration_number is None and application_number is None:
            raise ValueError("查询商标档案需要申请号或注册号")
        candidates = (
            row for row in self.trademark_records
            if row.effective_on <= as_of
            and (registration_number is None or row.registration_number == registration_number)
            and (application_number is None or row.application_number == application_number)
        )
        latest = max(candidates, key=lambda row: row.effective_on, default=None)
        return latest.model_dump(mode="json") if latest is not None else None

    def search_evidence(self, query: str, limit: int) -> list[dict]:
        """按标题或摘录正文查找企业案卷证据，返回定位信息与不超过 160 字符的预览。"""
        matches = (
            row for row in self.excerpts
            if row.kind == "evidence" and _contains(query, (row.title or "", row.text))
        )
        return [
            {"source_id": row.source_id, "locator": row.locator, "title": row.title, "preview": row.text[:160]}
            for row in islice(matches, limit)
        ]

    def excerpt(self, source_id: str, locator: str) -> dict | None:
        """按完整的来源标识与位置读取一个片段。缺失或超出授权快照的引用均返回空。"""
        for row in self.excerpts:
            if row.source_id == source_id and row.locator == locator:
                return row.model_dump(mode="json")
        return None
