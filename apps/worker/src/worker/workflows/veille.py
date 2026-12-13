import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from html import unescape
from re import sub
from typing import Any

from pydantic import BaseModel, Field

import mistralai.workflows as workflows
from mistralai.workflows.plugins.mistralai import (
    ChatCompletionRequest,
    UserMessage,
    mistralai_chat_complete,
)

FEEDS: dict[str, list[dict[str, str]]] = {
    "ia": [
        {"name": "Mistral AI (releases GitHub)", "url": "https://github.com/mistralai/mistral-common/releases.atom"},
        {"name": "Hugging Face", "url": "https://huggingface.co/blog/feed.xml"},
        {"name": "OpenAI", "url": "https://openai.com/blog/rss.xml"},
        {"name": "Google Research", "url": "https://research.google/blog/rss/"},
        {"name": "MIT Technology Review", "url": "https://www.technologyreview.com/feed/"},
        {"name": "arXiv cs.AI", "url": "https://arxiv.org/rss/cs.AI"},
    ],
    "cybersecurite": [
        {"name": "CERT-FR", "url": "https://www.cert.ssi.gouv.fr/feed/"},
        {"name": "CERT-FR Alertes", "url": "https://www.cert.ssi.gouv.fr/alerte/feed/"},
        {"name": "CISA Alerts", "url": "https://www.cisa.gov/cybersecurity-advisories/all.xml"},
        {"name": "BleepingComputer", "url": "https://www.bleepingcomputer.com/feed/"},
        {"name": "The Hacker News", "url": "https://thehackernews.com/feeds/posts/default"},
        {"name": "Krebs on Security", "url": "https://krebsonsecurity.com/feed/"},
    ],
}

USER_AGENT = "veille-workflow-mistral/1.0"


class VeilleInput(BaseModel):
    topics: list[str] = Field(default_factory=lambda: ["ia", "cybersecurite"])
    max_articles: int = 10
    model: str = "mistral-small-latest"


class Article(BaseModel):
    title: str
    link: str
    source: str
    published: str | None = None
    summary: str = ""


class TopicVeille(BaseModel):
    topic: str
    count: int
    articles: list[Article]
    synthese: str


class VeilleOutput(BaseModel):
    generated_at: str
    topics: list[TopicVeille]


def _strip_html(text: str) -> str:
    if not text:
        return ""
    return unescape(sub(r"\s+", " ", sub(r"<[^>]+>", " ", text))).strip()


def _parse_date(value: str | None) -> str | None:
    if not value:
        return None
    try:
        return parsedate_to_datetime(value).isoformat()
    except (TypeError, ValueError):
        return None


def _parse_feed(xml_bytes: bytes, source: str) -> list[Article]:
    articles: list[Article] = []
    root = ET.fromstring(xml_bytes)
    for item in root.findall("./channel/item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        if title and link:
            articles.append(
                Article(
                    title=title,
                    link=link,
                    source=source,
                    published=_parse_date(item.findtext("pubDate")),
                    summary=_strip_html(item.findtext("description") or ""),
                )
            )
    ns = "{http://www.w3.org/2005/Atom}"
    for entry in root.findall(f"{ns}entry"):
        title = (entry.findtext(f"{ns}title") or "").strip()
        link_el = entry.find(f"{ns}link")
        link = link_el.get("href", "") if link_el is not None else ""
        if title and link:
            articles.append(
                Article(
                    title=title,
                    link=link,
                    source=source,
                    published=_parse_date(entry.findtext(f"{ns}published") or entry.findtext(f"{ns}updated")),
                    summary=_strip_html(entry.findtext(f"{ns}summary") or entry.findtext(f"{ns}content") or ""),
                )
            )
    return articles


@workflows.activity()
async def collect_feeds(topic: str, limit: int) -> list[Article]:
    """Fetch and parse every RSS/Atom feed of a topic; failing feeds are skipped."""
    collected: list[Article] = []
    for feed in FEEDS.get(topic, []):
        try:
            request = urllib.request.Request(feed["url"], headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=20) as response:
                collected.extend(_parse_feed(response.read(), feed["name"]))
        except Exception as exc:
            print(f"[{topic}] feed en erreur (ignoré): {feed['name']}: {exc}")
    collected.sort(key=lambda a: a.published or "", reverse=True)
    return collected[:limit]


@workflows.activity()
async def synthesize_topic(topic: str, articles: list[Article], model: str) -> str:
    """Summarize the collected articles with a Mistral model, in French, as Markdown."""
    listing = "\n".join(
        f"- {a.title} ({a.source}, {a.published or 'date inconnue'}): {a.link}\n  {a.summary[:300]}"
        for a in articles
    )
    prompt = (
        f"Tu es un analyste qui rédige une veille hebdomadaire en français, en Markdown.\n"
        f"Sujet: {topic}. Voici les {len(articles)} articles collectés cette semaine:\n\n{listing}\n\n"
        "Rédige une synthèse courte (5 à 10 puces) des tendances et annonces les plus importantes, "
        "avec pour chaque puce le nom de la source entre parenthèses. Termine par une ligne "
        "'Articles retenus: N'."
    )
    result = await mistralai_chat_complete(
        ChatCompletionRequest(
            model=model,
            messages=[UserMessage(content=prompt)],
        )
    )
    return result.choices[0].message.content or ""


@workflows.workflow.define(name="veille-synthese")
class VeilleSyntheseWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, input: VeilleInput) -> VeilleOutput:
        results: list[TopicVeille] = []
        for topic in input.topics:
            if topic not in FEEDS:
                raise workflows.WorkflowError(f"sujet inconnu: {topic} (attendu: {sorted(FEEDS)})")
            articles = await collect_feeds(topic, input.max_articles)
            synthese = await synthesize_topic(topic, articles, input.model)
            results.append(
                TopicVeille(topic=topic, count=len(articles), articles=articles, synthese=synthese)
            )
        return VeilleOutput(
            generated_at=workflows.workflow.now().isoformat(),
            topics=results,
        )
