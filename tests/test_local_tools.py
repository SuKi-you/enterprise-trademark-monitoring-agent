import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from langgraph.runtime import Runtime

from trademark_monitor_agent import nodes, tools


@pytest.fixture
def announcement():
    return {"name": "样例白岭回声", "nice_class": 43, "application_number": "00987002"}


@pytest.mark.parametrize(
    ("dataset", "tool_name", "arguments", "record", "source_id", "locator"),
    [
        (
            "DAILY_ANNOUNCEMENTS", "get_daily_announcement", {"name": "白岭"},
            {"name": "样例白岭回声", "nice_class": 43, "application_number": "00987002"},
            "ANN-00987002", "初审公告记录",
        ),
        (
            "EXTERNAL_HISTORY", "search_trademark_registry", {"name": "雾汀"},
            {"name": "样例雾汀", "nice_class": 20, "status": "已注册"},
            "REG-样例雾汀-20", "外部商标注册库记录",
        ),
        (
            "INTERNAL_RIGHTS", "enterprise_search_company_prior_rights", {"name": "紫蒲"},
            {"name": "样例紫蒲", "nice_class": 41, "valid_from": "2020-01-01", "valid_until": "2030-01-01"},
            "PRIOR-样例紫蒲-41", "企业自有权利台账",
        ),
        (
            "INTERNAL_EVIDENCE", "enterprise_search_case_evidence", {"query": "样例海松"},
            {"file_id": "SYNTHETIC-EVIDENCE", "keywords": ["样例海松"], "excerpt": "第 1 页记录样例海松活动。"},
            "SYNTHETIC-EVIDENCE", "企业内部案卷摘录",
        ),
    ],
)
def test_legacy_mock_tools_keep_fields_and_attach_citation(
    monkeypatch, dataset, tool_name, arguments, record, source_id, locator,
):
    monkeypatch.setattr(tools, dataset, [record])
    tool = getattr(tools, tool_name)
    expected = {**record, "source_id": source_id, "locator": locator}

    assert tool.invoke(arguments) == [expected]
    assert tool.invoke(arguments) == [expected]
    assert "source_id" not in record and "locator" not in record


def test_case_announcement_tool_searches_only_injected_records(announcement):
    case_tool = tools.create_local_tools([announcement])["get_daily_announcement"]
    other_case_tool = tools.create_local_tools([
        {"name": "样例石隅海角", "nice_class": 12, "application_number": "00853303"},
    ])["get_daily_announcement"]
    expected = {**announcement, "source_id": "ANN-00987002", "locator": "初审公告记录"}

    assert case_tool.invoke({"name": "白岭"}) == [expected]
    assert case_tool.invoke({"application_number": "00987002"}) == [expected]
    assert case_tool.invoke({"application_number": "987002"}) == []
    assert case_tool.invoke({"name": "石隅"}) == []
    assert other_case_tool.invoke({"application_number": "00987002"}) == []
    assert tools.create_local_tools([])["get_daily_announcement"].invoke({"name": "白岭"}) == []
    assert tools.get_daily_announcement.invoke({"name": "样例白岭回声"}) == []


def test_deep_analysis_binds_selected_announcement_and_provides_source(monkeypatch, announcement):
    report = {
        "conclusion": "已核对模拟公告。",
        "supporting_factors": [],
        "adverse_factors": [],
        "evidence_gaps": [],
    }
    analyzer = AsyncMock(return_value=report)
    monkeypatch.setattr(nodes, "analyze_with_pi", analyzer)
    runtime = Runtime(context=nodes.NodeServices(announcements=[announcement], pi_provider="faux", pi_model="test"))
    state = {"trademark_data": dict(announcement), "case_context": {"case_id": "synthetic-case", "version": "v1"}}

    assert asyncio.run(nodes.deep_analysis(state, runtime)) == {"analysis_report": report}

    analysis_args = analyzer.await_args.kwargs
    case_tool = analysis_args["tools"]["get_daily_announcement"]
    cited_result = case_tool.invoke({"application_number": "00987002"})
    assert cited_result == [{**announcement, "source_id": "ANN-00987002", "locator": "初审公告记录"}]
    source_context = json.dumps(json.loads(analysis_args["user_prompt"])["授权检索上下文"], ensure_ascii=False)
    assert "ANN-00987002" in source_context
    assert "初审公告记录" in source_context
    assert analysis_args["initial_sources"] == (("ANN-00987002", "初审公告记录"),)


def test_deep_analysis_does_not_seed_unverified_announcement_source(monkeypatch, announcement):
    analyzer = AsyncMock(return_value={
        "conclusion": "目标公告尚待核对。",
        "supporting_factors": [],
        "adverse_factors": [],
        "evidence_gaps": ["缺少可核对的目标公告。"],
    })
    monkeypatch.setattr(nodes, "analyze_with_pi", analyzer)
    runtime = Runtime(context=nodes.NodeServices(announcements=[announcement], pi_provider="faux", pi_model="test"))
    state = {
        "trademark_data": {**announcement, "name": "未入库的公告名称"},
        "case_context": {
            "case_id": "synthetic-case", "version": "v1",
            "search_context": {
                "target_announcement_source": {"source_id": "FORGED", "locator": "未核实位置"},
            },
        },
    }

    asyncio.run(nodes.deep_analysis(state, runtime))

    analysis_args = analyzer.await_args.kwargs
    search_context = json.loads(analysis_args["user_prompt"])["授权检索上下文"]
    assert "target_announcement_source" not in search_context
    assert analysis_args["initial_sources"] == ()
