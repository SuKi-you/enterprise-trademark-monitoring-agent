import asyncio
from contextlib import asynccontextmanager
from datetime import date, datetime, time, timedelta

import httpx

import api
from trademark_monitor_agent import mock_db, nodes
from trademark_monitor_agent.deadline import CHINA_TIME, CalendarDay, DeadlinePolicy, DeadlineRule
from trademark_monitor_agent.nodes import NodeServices


ANNOUNCEMENT = {"name": "样例舟岑", "nice_class": 18, "application_number": "00184201"}
SECOND_ANNOUNCEMENT = {
    "name": "样例南岭",
    "nice_class": 24,
    "application_number": "00184202",
    "issue": "演示第 17 期",
}


@asynccontextmanager
async def _client(app):
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client


async def _wait_for_status(client, thread_id, status):
    async with asyncio.timeout(5):
        while True:
            response = await client.get(f"/api/task/{thread_id}")
            assert response.status_code == 200, response.text
            detail = response.json()
            if detail["status"] == status:
                return detail
            await asyncio.sleep(0.01)


def _dated_services():
    start = date(2026, 1, 1)
    workday = CalendarDay(legal_workday=True, work_periods=((time(9), time(17)),))
    policy = DeadlinePolicy(
        rules=(DeadlineRule("preliminary", start, date(2026, 12, 31), 3, "固定测试规则"),),
        calendar_version="固定测试日历",
        calendar={start + timedelta(days=offset): workday for offset in range(365)},
        preparation_workdays=1,
        alert_days=7,
    )
    announcements = (
        {**ANNOUNCEMENT, "published_on": "2026-05-01", "procedure": "preliminary"},
        {**SECOND_ANNOUNCEMENT, "published_on": "2026-02-22", "procedure": "preliminary"},
    )
    return NodeServices(
        announcements=announcements,
        deadline_policy=policy,
        now=lambda: datetime(2026, 5, 20, 10, tzinfo=CHINA_TIME),
    )


def test_simulation_passes_monitored_brands_to_deep_analysis():
    initial = api._simulation_input("test-thread", NodeServices(announcements=(ANNOUNCEMENT,)))
    assert initial["trademark_data"]["application_number"] == ANNOUNCEMENT["application_number"]
    case = initial["case_context"]
    brands = case["monitoring_context"]["brands"]
    assert case["search_context"]["monitored_brands"] == brands
    expected = {(right["name"], right["nice_class"]) for right in mock_db.INTERNAL_RIGHTS}
    assert {(brand["name"], category) for brand in brands for category in brand["classes"]} == expected


def test_default_simulate_select_list_and_evidence(tmp_path):
    async def run():
        services = NodeServices(announcements=(ANNOUNCEMENT, SECOND_ANNOUNCEMENT))
        async with _client(api.create_app(tmp_path / "evidence.sqlite", services=services)) as client:
            available = await client.get("/api/announcements")
            assert available.status_code == 200, available.text
            assert [row["application_number"] for row in available.json()] == [
                ANNOUNCEMENT["application_number"], SECOND_ANNOUNCEMENT["application_number"],
            ]
            assert available.json()[1]["issue"] == SECOND_ANNOUNCEMENT["issue"]
            unselected = await client.post("/api/simulate")
            assert unselected.status_code == 201, unselected.text
            assert unselected.json()["status"] == "pending"
            selected = await client.post(
                "/api/simulate", json={"application_number": SECOND_ANNOUNCEMENT["application_number"]},
            )
            assert selected.status_code == 201, selected.text
            detail = selected.json()
            assert detail["thread_id"] != unselected.json()["thread_id"]
            assert detail["trademark_data"] == SECOND_ANNOUNCEMENT
            assert detail["application_number"] == SECOND_ANNOUNCEMENT["application_number"]
            assert detail["nice_class"] == SECOND_ANNOUNCEMENT["nice_class"]
            assert detail["interrupt_type"] == "confirm_triage"

            prior = mock_db.INTERNAL_RIGHTS[0]
            registry = mock_db.EXTERNAL_HISTORY[0]
            case_evidence = mock_db.INTERNAL_EVIDENCE[0]
            sources = [
                (
                    f"ANN-{SECOND_ANNOUNCEMENT['application_number']}",
                    f"初审公告记录（{SECOND_ANNOUNCEMENT['issue']}）",
                    "announcement",
                    SECOND_ANNOUNCEMENT,
                ),
                (f"PRIOR-{prior['name']}-{prior['nice_class']}", "企业自有权利台账", "prior_right", prior),
                (f"REG-{registry['name']}-{registry['nice_class']}", "外部商标注册库记录", "registry", registry),
                (case_evidence["file_id"], "企业内部案卷摘录", "case_evidence", case_evidence),
            ]
            evidence_path = f"/api/task/{detail['thread_id']}/evidence"
            for source_id, locator, category, record in sources:
                response = await client.get(f"{evidence_path}/{source_id}")
                assert response.status_code == 200, response.text
                assert response.json() == {
                    "source_id": source_id, "locator": locator, "category": category, "record": record,
                }
            assert (await client.get(f"{evidence_path}/ANN-{ANNOUNCEMENT['application_number']}")).status_code == 404
            assert (await client.get(f"{evidence_path}/missing-source")).status_code == 404
            assert (await client.get(f"/api/task/missing-thread/evidence/{case_evidence['file_id']}")).status_code == 404
            assert (await client.post("/api/simulate", json={"application_number": "unknown"})).status_code == 404
            assert (await client.post(
                "/api/simulate",
                json={"application_number": "00184201", "trademark_data": SECOND_ANNOUNCEMENT},
            )).status_code == 422

    asyncio.run(run())


def test_async_simulation_visible_before_checkpoint_and_task_list_priorities(tmp_path, monkeypatch):
    async def run():
        services = _dated_services()
        app = api.create_app(tmp_path / "inbox.sqlite", services=services)
        async with _client(app) as client:
            async def simulate(announcement):
                reply = await client.post("/api/simulate", json={"application_number": announcement})
                assert reply.status_code == 201, reply.text
                return reply.json()

            completed = await simulate(ANNOUNCEMENT["application_number"])
            decision = await client.post(
                f"/api/approve/{completed['thread_id']}", json={"category": "ignore"},
            )
            assert decision.status_code == 200 and decision.json()["status"] == "completed", decision.text

            urgent = await simulate(SECOND_ANNOUNCEMENT["application_number"])
            pending = await simulate(ANNOUNCEMENT["application_number"])
            assert urgent["deadline_status"] == "verified" and urgent["remaining_days"] == 2
            assert urgent["needs_attention"] is True
            assert pending["needs_attention"] is False

            graph = app.state.graph
            original_invoke = graph.ainvoke
            started, release = asyncio.Event(), asyncio.Event()

            async def delay_initial_checkpoint(*args, **kwargs):
                started.set()
                await release.wait()
                return await original_invoke(*args, **kwargs)

            monkeypatch.setattr(graph, "ainvoke", delay_initial_checkpoint)
            response = await client.post("/api/simulate?async_run=true", json={
                "application_number": ANNOUNCEMENT["application_number"],
            })
            assert response.status_code == 202, response.text
            running = response.json()
            assert running["status"] == "running"
            assert running["announcement_name"] == ANNOUNCEMENT["name"]
            await asyncio.wait_for(started.wait(), timeout=2)
            never_saved = await graph.aget_state({"configurable": {"thread_id": running["thread_id"]}})
            assert not never_saved.values
            polled = await client.get(f"/api/task/{running['thread_id']}")
            assert polled.status_code == 200 and polled.json()["status"] == "running", polled.text
            assert polled.json()["application_number"] == ANNOUNCEMENT["application_number"]

            listed = (await client.get("/api/tasks")).json()
            ids = [row["thread_id"] for row in listed]
            assert set(ids[:2]) == {running["thread_id"], urgent["thread_id"]}
            assert ids[2:] == [pending["thread_id"], completed["thread_id"]]
            assert [row["thread_id"] for row in (await client.get("/api/tasks?status=running")).json()] == [
                running["thread_id"],
            ]
            assert [row["thread_id"] for row in (await client.get("/api/tasks?status=pending")).json()] == [
                urgent["thread_id"], pending["thread_id"],
            ]
            assert [row["thread_id"] for row in (await client.get("/api/tasks?status=completed")).json()] == [
                completed["thread_id"],
            ]
            assert (await client.get("/api/tasks?status=unknown")).status_code == 422
            legacy_pending = (await client.get("/api/pending_tasks")).json()
            assert {row["thread_id"] for row in legacy_pending} == {pending["thread_id"], urgent["thread_id"]}

            release.set()
            settled = await _wait_for_status(client, running["thread_id"], "pending")
            assert settled["interrupt_type"] == "confirm_triage"
            assert "confirm_triage" in settled["next_nodes"]

    asyncio.run(run())


def test_async_approval_validates_before_resume_and_rejects_repeat(tmp_path, monkeypatch):
    async def run():
        app = api.create_app(tmp_path / "reviews.sqlite", services=NodeServices(announcements=(ANNOUNCEMENT,)))
        async with _client(app) as client:
            simulated = await client.post("/api/simulate")
            detail = simulated.json()
            thread_id = detail["thread_id"]
            approval_url = f"/api/approve/{thread_id}"
            wrong_type = await client.post(f"{approval_url}?async_run=true", json={
                "action": "reject", "disposition": "archive",
            })
            assert wrong_type.status_code == 409, wrong_type.text

            original_invoke = app.state.graph.ainvoke
            started, release = asyncio.Event(), asyncio.Event()

            async def delayed_resume(*args, **kwargs):
                started.set()
                await release.wait()
                return await original_invoke(*args, **kwargs)

            monkeypatch.setattr(app.state.graph, "ainvoke", delayed_resume)
            resumed = await client.post(f"{approval_url}?async_run=true", json={"category": "deep_analysis"})
            assert resumed.status_code == 202 and resumed.json()["status"] == "running", resumed.text
            assert resumed.json()["interrupt"] is None
            await asyncio.wait_for(started.wait(), timeout=2)
            duplicate = await client.post(f"{approval_url}?async_run=true", json={"category": "deep_analysis"})
            assert duplicate.status_code == 409, duplicate.text
            active = await client.get(f"/api/task/{thread_id}")
            assert active.json()["status"] == "running" and active.json()["interrupt"] is None
            assert (await client.get("/api/pending_tasks")).json() == []

            release.set()
            settled = await _wait_for_status(client, thread_id, "pending")
            assert settled["interrupt_type"] == "human_approval"
            assert settled["manual_override"] == "deep_analysis"
            assert settled["triage_confirmation"]["reviewer"]
            assert settled["approval_round"] == 1
            assert settled["approval_card"]["analysis_report"] == settled["analysis_report"]
            assert settled["feedback_history"] == []

            missing_reason = await client.post(f"{approval_url}?async_run=true", json={
                "action": "reject", "disposition": "reanalyze",
            })
            assert missing_reason.status_code == 422
            stale_card = await client.post(f"{approval_url}?async_run=true", json={
                "action": "reject", "disposition": "archive", "revision": "obsolete",
            })
            assert stale_card.status_code == 409
            assert (await client.get(f"/api/task/{thread_id}")).json()["interrupt"] == settled["interrupt"]

            archive = await client.post(
                f"{approval_url}?async_run=true", json={"action": "reject", "disposition": "archive"},
            )
            assert archive.status_code == 202 and archive.json()["status"] == "running", archive.text
            completed = await _wait_for_status(client, thread_id, "completed")
            assert completed["delivery"]["kind"] == "archive"
            assert (await client.get("/api/pending_tasks")).json() == []

    asyncio.run(run())


def test_custom_announcement_isolated_and_available_after_restart(tmp_path, monkeypatch):
    custom = {
        "name": "样例棱岛", "nice_class": 40, "application_number": "00184203",
        "applicant": "本地演示申请人", "issue": "演示第 18 期", "goods_services": ["定制加工"],
    }
    services = NodeServices(announcements=(ANNOUNCEMENT,), pi_provider="faux", pi_model="test")
    database = tmp_path / "custom.sqlite"
    expected_source = f"ANN-{custom['application_number']}"
    locator = f"初审公告记录（{custom['issue']}）"
    seen = []

    async def analyzer(*, tools, initial_sources, **kwargs):
        seen.append((tools["get_daily_announcement"].invoke({
            "application_number": custom["application_number"],
        }), initial_sources))
        return {
            "conclusion": "已查到演示公告",
            "supporting_factors": [], "adverse_factors": [], "evidence_gaps": [],
        }

    monkeypatch.setattr(nodes, "analyze_with_pi", analyzer)

    async def run():
        async with _client(api.create_app(database, services=services)) as client:
            simulated = await client.post("/api/simulate", json={"trademark_data": custom})
            assert simulated.status_code == 201, simulated.text
            thread_id = simulated.json()["thread_id"]
            assert simulated.json()["trademark_data"] == custom
            assert len((await client.get("/api/announcements")).json()) == 1

        async with _client(api.create_app(database, services=services)) as restarted:
            approval_url = f"/api/approve/{thread_id}"
            confirmed = await restarted.post(approval_url, json={"category": "deep_analysis"})
            assert confirmed.status_code == 200, confirmed.text
            report = confirmed.json()
            assert report["status"] == "pending"
            assert report["analysis_report"]["conclusion"] == "已查到演示公告"

            returned = await restarted.post(f"{approval_url}?async_run=true", json={
                "action": "reject", "disposition": "reanalyze", "reason": "补查报告来源",
                "revision": report["interrupt"]["value"]["revision"],
            })
            assert returned.status_code == 202, returned.text
            revised = await _wait_for_status(restarted, thread_id, "pending")
            assert revised["approval_round"] == 2
            assert [entry["comment"] for entry in revised["feedback_history"]] == ["补查报告来源"]
            assert revised["interrupt"]["value"]["revision"] != report["interrupt"]["value"]["revision"]
            evidence = await restarted.get(f"/api/task/{thread_id}/evidence/{expected_source}")
            assert evidence.status_code == 200 and evidence.json()["record"] == custom, evidence.text

    asyncio.run(run())
    assert services.announcements == (ANNOUNCEMENT,)
    expected_hit = {**custom, "source_id": expected_source, "locator": locator}
    assert seen == [([expected_hit], ((expected_source, locator),))] * 2


def test_failure_before_checkpoint_is_sanitized_and_listed(tmp_path, monkeypatch):
    async def run():
        app = api.create_app(tmp_path / "failures.sqlite", services=NodeServices(announcements=(ANNOUNCEMENT,)))
        async with _client(app) as client:
            async def fail_before_checkpoint(*args, **kwargs):
                raise RuntimeError("synthetic-provider-secret-257")

            monkeypatch.setattr(app.state.graph, "ainvoke", fail_before_checkpoint)
            queued = await client.post("/api/simulate?async_run=true")
            assert queued.status_code == 202, queued.text
            thread_id = queued.json()["thread_id"]
            failed = await _wait_for_status(client, thread_id, "failed")
            assert failed["error_message"] and "synthetic-provider-secret-257" not in failed["error_message"]
            assert failed["announcement_name"] == ANNOUNCEMENT["name"]
            listed = await client.get("/api/tasks?status=failed")
            assert [task["thread_id"] for task in listed.json()] == [thread_id]

    asyncio.run(run())


def test_shutdown_cancels_running_tasks(tmp_path, monkeypatch):
    async def run():
        app = api.create_app(tmp_path / "shutdown.sqlite", services=NodeServices(announcements=(ANNOUNCEMENT,)))
        started, cancelled = asyncio.Event(), asyncio.Event()
        async with _client(app) as client:
            async def task_waits_for_shutdown(*args, **kwargs):
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

            monkeypatch.setattr(app.state.graph, "ainvoke", task_waits_for_shutdown)
            queued = await client.post("/api/simulate?async_run=true")
            assert queued.status_code == 202, queued.text
            await asyncio.wait_for(started.wait(), timeout=2)
        assert cancelled.is_set()

    asyncio.run(run())


def test_demo_policy_is_local_and_preserves_missing_dates(tmp_path, monkeypatch, caplog):
    services = NodeServices(
        announcements=(ANNOUNCEMENT,),
        now=lambda: datetime(2026, 5, 20, 10, tzinfo=CHINA_TIME),
    )
    monkeypatch.setattr(api, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(api, "NodeServices", lambda: services)

    async def run():
        app = api.create_app(tmp_path / "demo.sqlite")
        async with _client(app) as client:
            assert app.state.services.deadline_policy is not None
            no_date = (await client.post("/api/simulate")).json()
            assert no_date["deadline_status"] == "pending"
            assert no_date["needs_attention"] is True and no_date["remaining_days"] is None
            cases = (("2026-05-01", "completed"), ("2026-02-22", "pending"))
            for published_on, expected_status in cases:
                response = await client.post("/api/simulate", json={"trademark_data": {
                    **SECOND_ANNOUNCEMENT, "procedure": "preliminary", "published_on": published_on,
                }})
                assert response.status_code == 201, response.text
                scheduled = response.json()
                assert scheduled["deadline_status"] == "verified"
                assert scheduled["needs_attention"] is (expected_status == "pending")
                decision = await client.post(
                    f"/api/approve/{scheduled['thread_id']}", json={"category": "ignore"},
                )
                assert decision.status_code == 200 and decision.json()["status"] == expected_status, decision.text
                if expected_status == "pending":
                    assert decision.json()["interrupt_type"] == "human_approval"

    asyncio.run(run())
    assert services.deadline_policy is None
    assert "未配置 DEEPSEEK_API_KEY" in caplog.text
