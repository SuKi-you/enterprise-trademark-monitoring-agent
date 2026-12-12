import asyncio
import json
from unittest.mock import Mock

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableLambda
from langgraph.runtime import Runtime
from pydantic import ValidationError

from trademark_monitor_agent import nodes
from trademark_monitor_agent.contracts import TriageAssessment, TriageResult
from trademark_monitor_agent.nodes import NodeServices, derive_triage_result, route_after_triage, triage_announcement
from trademark_monitor_agent.prompts import build_triage_prompt


@pytest.mark.parametrize(
    ("mark_similarity", "category", "confident_score", "ambiguous_score"),
    [
        ("full_pinyin_or_homophone", "deep_analysis", 0.95, 0.70),
        ("single_char_coincidence", "ignore", 0.95, 0.65),
        ("unrelated", "ignore", 0.95, 0.65),
    ],
)
@pytest.mark.parametrize(
    "goods_relation", ["same_or_similar", "cross_class_related", "cross_class_unrelated", "insufficient_info"],
)
@pytest.mark.parametrize("ambiguous", [False, True])
def test_mark_similarity_takes_priority(mark_similarity, category, confident_score, ambiguous_score, goods_relation, ambiguous):
    assessment = TriageAssessment(
        brief_reason="比对标识整体读音和含义",
        mark_similarity=mark_similarity,
        goods_relation=goods_relation,
        has_ambiguity_or_conflict=ambiguous,
    )

    assert derive_triage_result(assessment) == {
        "category": category,
        "confidence": ambiguous_score if ambiguous else confident_score,
    }


@pytest.mark.parametrize("mark_similarity", ["exact_or_core_contained", "translation_or_high_similar"])
@pytest.mark.parametrize(
    ("goods_relation", "category", "confident_score", "ambiguous_score"),
    [
        ("same_or_similar", "deep_analysis", 0.92, 0.70),
        ("cross_class_related", "deep_analysis", 0.92, 0.70),
        ("cross_class_unrelated", "monitor", 0.90, 0.65),
        ("insufficient_info", "deep_analysis", 0.60, 0.60),
    ],
)
@pytest.mark.parametrize("ambiguous", [False, True])
def test_goods_relation_maps_high_similarity(mark_similarity, goods_relation, category, confident_score, ambiguous_score, ambiguous):
    assessment = TriageAssessment(
        brief_reason="存在需要核查的整体近似",
        mark_similarity=mark_similarity,
        goods_relation=goods_relation,
        has_ambiguity_or_conflict=ambiguous,
    )

    result = derive_triage_result(assessment)

    assert result == {"category": category, "confidence": ambiguous_score if ambiguous else confident_score}
    assert TriageResult.model_validate(result).root == result


def test_triage_prompt_uses_assessment_schema_with_reason_first():
    announcement = {"name": "样例远岬", "nice_class": 18}
    prompt = build_triage_prompt({"trademark_data": announcement}, monitoring_context={})
    body, schema_text = prompt.system.split("\n{", 1)
    schema = json.loads("{" + schema_text)

    assert schema == TriageAssessment.model_json_schema()
    assert list(schema["properties"]) == [
        "brief_reason", "mark_similarity", "goods_relation", "has_ambiguity_or_conflict",
    ]
    assert all(field["description"] for field in schema["properties"].values())
    for requirement in ("尼斯类别", "cross_class_related", "cross_class_unrelated", "insufficient_info", "形近", "命令式"):
        assert requirement in body
    assert "样例远岬" in prompt.user
    assert "样例远岬" not in prompt.system


def test_assessment_rejects_blank_reason_and_final_triage_fields():
    values = {
        "brief_reason": "  标识整体读音一致  ",
        "mark_similarity": "full_pinyin_or_homophone",
        "goods_relation": "insufficient_info",
        "has_ambiguity_or_conflict": False,
    }
    assert TriageAssessment.model_validate(values).brief_reason == "标识整体读音一致"
    with pytest.raises(ValidationError):
        TriageAssessment.model_validate({**values, "brief_reason": "   "})
    with pytest.raises(ValidationError):
        TriageAssessment.model_validate({**values, "category": "deep_analysis", "confidence": 1.0})


@pytest.mark.parametrize(
    ("category", "confidence", "route"),
    [
        ("deep_analysis", 0.60, "deep_analysis"),
        ("deep_analysis", 0.54, "confirm_triage"),
        ("monitor", 0.79, "confirm_triage"),
        ("monitor", 0.80, "record_triage_disposition"),
        ("ignore", 0.89, "confirm_triage"),
        ("ignore", 0.90, "record_triage_disposition"),
    ],
)
def test_asymmetric_thresholds_take_precedence(category, confidence, route):
    services = NodeServices(
        confidence_threshold=0.85,
        confidence_thresholds={"ignore": 0.90, "monitor": 0.80, "deep_analysis": 0.55},
    )
    state = {"triage_result": {"category": category, "confidence": confidence}}

    assert route_after_triage(state, Runtime(context=services)) == route


@pytest.mark.parametrize(
    ("category", "route"),
    [("ignore", "record_triage_disposition"), ("monitor", "record_triage_disposition"), ("deep_analysis", "deep_analysis")],
)
def test_legacy_threshold_still_applies(category, route):
    runtime = Runtime(context=NodeServices(confidence_threshold=0.80))
    state = {"triage_result": {"category": category, "confidence": 0.80}}
    low_confidence = {"triage_result": {"category": category, "confidence": 0.79}}

    assert route_after_triage(state, runtime) == route
    assert route_after_triage(low_confidence, runtime) == "confirm_triage"


@pytest.mark.parametrize(
    ("legacy_threshold", "category_thresholds"),
    [(None, None), (0.8, {"monitor": 0.8}), (0.8, {})],
)
def test_missing_threshold_requires_human_confirmation(legacy_threshold, category_thresholds):
    services = NodeServices(confidence_threshold=legacy_threshold, confidence_thresholds=category_thresholds)
    state = {"triage_result": {"category": "deep_analysis", "confidence": 1.0}}

    assert route_after_triage(state, Runtime(context=services)) == "confirm_triage"


def test_missing_result_requires_human_confirmation():
    runtime = Runtime(context=NodeServices(confidence_thresholds={"ignore": 0.90}))

    assert route_after_triage({"triage_result": None}, runtime) == "confirm_triage"


@pytest.fixture
def brand_case():
    return {
        "trademark_data": {"name": "样例远岬航行", "nice_class": 39},
        "case_context": {
            "case_id": "synthetic-brand", "version": "v1",
            "monitoring_context": {"brands": [{"name": "样例远岬", "classes": [9]}]},
        },
    }


def test_brand_hit_blocks_automatic_ignore(brand_case):
    runtime = Runtime(context=NodeServices(confidence_thresholds={"ignore": 0.90}))
    state = {**brand_case, "triage_result": {"category": "ignore", "confidence": 0.99}}

    assert route_after_triage(state, runtime) == "confirm_triage"
    assert route_after_triage({**state, "manual_override": "ignore"}, runtime) == "record_triage_disposition"


def test_manual_override_precedes_model_and_missing_threshold():
    state = {"triage_result": {"category": "ignore", "confidence": 1.0}, "manual_override": "deep_analysis"}

    assert route_after_triage(state, Runtime(context=NodeServices())) == "deep_analysis"


@pytest.mark.parametrize(
    "thresholds",
    [{"ignore": -0.01}, {"monitor": 1.01}, {"deep_analysis": float("nan")}, {"deep_analysis": float("inf")},
     {"invalid": 0.8}, {"ignore": "0.90"}, {"monitor": None}],
)
def test_invalid_thresholds_are_rejected(thresholds):
    with pytest.raises(ValueError):
        NodeServices(confidence_thresholds=thresholds)


def test_thresholds_allow_closed_interval_endpoints():
    runtime = Runtime(context=NodeServices(confidence_thresholds={"deep_analysis": 0, "ignore": 1}))
    bottom = {"triage_result": {"category": "deep_analysis", "confidence": 0.0}}
    top = {"triage_result": {"category": "ignore", "confidence": 1.0}}

    assert route_after_triage(bottom, runtime) == "deep_analysis"
    assert route_after_triage(top, runtime) == "record_triage_disposition"


def test_same_class_brand_hit_bypasses_model(brand_case):
    model = Mock(spec=BaseChatModel)
    runtime = Runtime(context=NodeServices(triage_model=model))
    brand_case["trademark_data"]["nice_class"] = 9

    assert asyncio.run(triage_announcement(brand_case, runtime)) == {
        "triage_result": {"category": "deep_analysis", "confidence": 1.0},
    }
    model.with_structured_output.assert_not_called()


@pytest.fixture
def mock_assessment():
    return {
        "brief_reason": "核心标识含义相近，商品服务渠道无交叉",
        "mark_similarity": "translation_or_high_similar",
        "goods_relation": "cross_class_unrelated",
        "has_ambiguity_or_conflict": False,
    }


def test_triage_maps_model_assessment_to_legacy_contract(brand_case, mock_assessment):
    model = Mock(spec=BaseChatModel)
    model.with_structured_output.return_value = RunnableLambda(
        lambda _messages: TriageAssessment.model_validate(mock_assessment),
    )
    runtime = Runtime(context=NodeServices(triage_model=model, triage_output_method="function_calling"))

    result = asyncio.run(triage_announcement(brand_case, runtime))

    model.with_structured_output.assert_called_once_with(TriageAssessment, method="function_calling")
    assert result == {"triage_result": {"category": "monitor", "confidence": 0.90}}


def test_triage_validates_mapped_result_before_state_write(brand_case, mock_assessment, monkeypatch):
    model = Mock(spec=BaseChatModel)
    model.with_structured_output.return_value = RunnableLambda(lambda _messages: mock_assessment)
    monkeypatch.setattr(nodes, "derive_triage_result", lambda _assessment: {
        "category": "deep_analysis",
        "confidence": "0.7",
    })

    result = asyncio.run(triage_announcement(brand_case, Runtime(context=NodeServices(triage_model=model))))

    assert result == {"triage_result": None}
