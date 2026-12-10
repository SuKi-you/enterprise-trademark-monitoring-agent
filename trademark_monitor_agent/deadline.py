"""使用法务核准的规则和日历核期。模块没有内置法定期限或节假日数据。"""

from calendar import monthrange
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

from pydantic import JsonValue


CHINA_TIME = timezone(timedelta(hours=8))
DAY = timedelta(days=1)


@dataclass(frozen=True)
class DeadlineRule:
    """本规则适用的公告程序、公告日范围（含两端）及可回查的依据。"""

    procedure: str
    applies_from: date
    applies_through: date
    months: int
    basis: str
    cross_boundary_confirmed: bool = False

    def __post_init__(self):
        if self.months < 1 or self.applies_from > self.applies_through or not self.basis.strip():
            raise ValueError("期限规则需有正整数月数、有效公告日范围及依据")


@dataclass(frozen=True)
class CalendarDay:
    """法定工作日与企业工作时段分别配置。企业休息日传空元组。"""

    legal_workday: bool
    work_periods: tuple[tuple[time, time], ...]

    def __post_init__(self):
        previous_end = None
        for start, end in self.work_periods:
            if start.tzinfo or end.tzinfo or start >= end or (previous_end and previous_end > start):
                raise ValueError("工作时段须使用北京时间，在一天内按先后排列且无交叠")
            previous_end = end


@dataclass(frozen=True)
class DeadlinePolicy:
    rules: tuple[DeadlineRule, ...]
    calendar_version: str
    calendar: Mapping[date, CalendarDay]
    preparation_workdays: int
    alert_days: int

    def __post_init__(self):
        if self.preparation_workdays < 0 or self.alert_days < 0 or not self.calendar_version.strip():
            raise ValueError("请配置日历版本，以及非负的准备工作日和预警天数")

    def day(self, value: date) -> CalendarDay:
        if value not in self.calendar:
            raise _NeedsReview(f"工作日历缺少 {value.isoformat()} 的记录")
        return self.calendar[value]


class _NeedsReview(ValueError):
    """当前案卷的日期或适用规则仍需法务核准。"""


def _pending(reason: str) -> dict[str, JsonValue]:
    return {"status": "pending", "needs_attention": True, "reason": reason,
            "legal_deadline": None, "remaining_days": None,
            "internal_decision_date": None, "remaining_work_hours": None}


def _decision_day(legal: date, policy: DeadlinePolicy) -> date:
    day = legal
    days_to_reserve = policy.preparation_workdays
    while days_to_reserve or not policy.day(day).work_periods:
        day -= DAY
        if days_to_reserve and policy.day(day).work_periods:
            days_to_reserve -= 1
    return day


def _work_hours_until(now: datetime, end: date, policy: DeadlinePolicy) -> float:
    total = timedelta()
    day = now.date()
    while day <= end:
        for start_time, end_time in policy.day(day).work_periods:
            start = max(now, datetime.combine(day, start_time, CHINA_TIME))
            finish = datetime.combine(day, end_time, CHINA_TIME)
            if finish > start:
                total += finish - start
        day += DAY
    return round(total.total_seconds() / 3600, 2)


def compute_deadline(
    trademark_data: Mapping[str, JsonValue], *, now: datetime, policy: DeadlinePolicy | None = None,
) -> dict[str, JsonValue]:
    """输入已核实公告 published_on（YYYY-MM-DD）和 procedure，输出案卷时限或待核理由。

    remaining_days 为法定截止日减北京时间今日的有符号自然日数。
    remaining_work_hours 仅累计到内部决策日最后一段企业工时结束。
    """
    published_on = trademark_data.get("published_on")
    procedure = trademark_data.get("procedure")
    if not isinstance(published_on, str) or not isinstance(procedure, str) or not procedure.strip():
        return _pending("公告日期或公告程序缺失")
    try:
        published = date.fromisoformat(published_on)
        if published.isoformat() != published_on:
            raise ValueError
    except ValueError:
        return _pending("公告日期不是有效的 YYYY-MM-DD")
    if now.utcoffset() is None:
        return _pending("核期时间缺少时区")
    now = now.astimezone(CHINA_TIME)
    if published > now.date():
        return _pending("公告日期晚于核期时间")
    if policy is None:
        return _pending("缺少已核准的期限规则和工作日历")
    applicable = [rule for rule in policy.rules if rule.procedure == procedure
                  and rule.applies_from <= published <= rule.applies_through]
    if len(applicable) != 1:
        return _pending("公告程序与日期未匹配到唯一核准规则")
    rule = applicable[0]
    try:
        year, month_index = divmod(published.year * 12 + published.month - 1 + rule.months, 12)
        month = month_index + 1
        unadjusted = date(year, month, min(published.day, monthrange(year, month)[1]))
        legal = unadjusted
        while not policy.day(legal).legal_workday:
            legal += DAY
        if legal > rule.applies_through and not rule.cross_boundary_confirmed:
            return _pending("届满日跨过规则边界，过渡适用依据待核")
        decision = _decision_day(legal, policy)
        hours = _work_hours_until(now, decision, policy)
    except _NeedsReview as exc:
        return _pending(str(exc))
    except (OverflowError, ValueError):
        return _pending("期限超出可核算的日期范围")
    remaining = (legal - now.date()).days
    return {
        "status": "verified", "published_on": published_on, "procedure": procedure,
        "rule_basis": rule.basis, "calendar_version": policy.calendar_version,
        "unadjusted_deadline": unadjusted.isoformat(), "legal_deadline": legal.isoformat(),
        "remaining_days": remaining, "internal_decision_date": decision.isoformat(),
        "remaining_work_hours": hours, "needs_attention": hours <= 0 or remaining <= policy.alert_days,
    }
