import asyncio
import io
from datetime import timedelta
from types import SimpleNamespace

import pytest

from mistralai.workflows.testing import create_test_worker
from worker.workflows import veille
from worker.workflows.veille import VeilleSyntheseWorkflow, collect_feeds, synthesize_topic

WORKFLOW_EXECUTION_TIMEOUT = timedelta(seconds=10)

RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
<item><title>Article A</title><link>https://example.com/a</link>
<pubDate>Mon, 08 Dec 2026 10:00:00 GMT</pubDate>
<description>Resume A</description></item>
<item><title>Article B</title><link>https://example.com/b</link>
<pubDate>Tue, 09 Dec 2026 10:00:00 GMT</pubDate>
<description>Resume B</description></item>
</channel></rss>
""".encode()


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.fixture()
def fake_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        veille.urllib.request,
        "urlopen",
        lambda request, timeout=20: _FakeResponse(RSS_XML),
    )


@pytest.fixture()
def fake_model(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _fake_chat_complete(request):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="SYNTHESE-MOCK"))]
        )

    monkeypatch.setattr(veille, "mistralai_chat_complete", _fake_chat_complete)


async def test_veille_synthese_collecte_et_synthetise(
    temporal_env, fake_network, fake_model
) -> None:
    async with create_test_worker(
        temporal_env,
        workflows=[VeilleSyntheseWorkflow],
        activities=[collect_feeds, synthesize_topic],
    ):
        handle = await temporal_env.client.start_workflow(
            "veille-synthese",
            {"topics": ["ia"], "max_articles": 5, "model": "mistral-small-latest"},
            id="test-veille-synthese",
            task_queue="test-task-queue",
            execution_timeout=WORKFLOW_EXECUTION_TIMEOUT,
        )
        result = await asyncio.wait_for(handle.result(), timeout=15)
        assert result["generated_at"]
        assert len(result["topics"]) == 1
        topic = result["topics"][0]
        assert topic["topic"] == "ia"
        # 6 flux IA mockés renvoient chacun 2 articles, plafonnés à max_articles=5
        assert topic["count"] == 5
        assert topic["synthese"] == "SYNTHESE-MOCK"
        assert topic["articles"][0]["title"] == "Article B"


async def test_veille_synthese_rejette_un_sujet_inconnu(
    temporal_env, fake_network, fake_model
) -> None:
    async with create_test_worker(
        temporal_env,
        workflows=[VeilleSyntheseWorkflow],
        activities=[collect_feeds, synthesize_topic],
    ):
        handle = await temporal_env.client.start_workflow(
            "veille-synthese",
            {"topics": ["inconnu"]},
            id="test-veille-synthese-inconnu",
            task_queue="test-task-queue",
            execution_timeout=WORKFLOW_EXECUTION_TIMEOUT,
        )
        with pytest.raises(Exception):
            await asyncio.wait_for(handle.result(), timeout=15)
