"""
agents_common.py - code shared by the PM agent (pm_agent.py) and the Developer agent
(dev_agent.py): environment helpers, the Jira/Confluence client, text conversion and
the LLM call. It holds no agent logic and no credentials of its own; each agent passes
in its own login.
"""

from __future__ import annotations

import html
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any

import requests

log = logging.getLogger("agents")


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #

LLM_PROVIDERS = {
    # provider: (chat-completions URL, default model)
    "groq": (
        "https://api.groq.com/openai/v1/chat/completions",
        "openai/gpt-oss-120b",
    ),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "gemini-2.5-flash",
    ),
}


def env(name: str, default: str = "", required: bool = False) -> str:
    """Read an env var; blank values (unset GitHub secrets arrive as '') use the default."""
    value = (os.environ.get(name) or "").strip()
    if not value:
        if required:
            raise SystemExit(f"Missing required environment variable: {name}")
        return default
    return value


def env_bool(name: str) -> bool:
    return env(name, "false").lower() in ("1", "true", "yes")


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def write_step_summary(text: str) -> None:
    """Append Markdown to the GitHub Actions run summary (no-op outside Actions)."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(text.rstrip() + "\n")


def write_output(name: str, value: str) -> None:
    """Set a step output for later workflow steps (no-op outside Actions)."""
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"{name}={value}\n")


@dataclass
class JiraSettings:
    """Site-wide Jira/Confluence settings that both agents share."""

    base_url: str
    confluence_base_url: str
    project_key: str
    todo_status: str
    failed_label: str
    max_tickets: int


def load_jira_settings() -> JiraSettings:
    base = env("JIRA_BASE_URL", required=True).rstrip("/")
    return JiraSettings(
        base_url=base,
        # Only needs setting when Confluence is on a different Atlassian site from Jira.
        confluence_base_url=env("CONFLUENCE_BASE_URL", f"{base}/wiki").rstrip("/"),
        project_key=env("JIRA_PROJECT_KEY"),
        todo_status=env("JIRA_TODO_STATUS", "To Do"),
        failed_label=env("JIRA_FAILED_LABEL", "ai-failed"),
        max_tickets=int(env("MAX_TICKETS_PER_RUN", "3")),
    )


# --------------------------------------------------------------------------- #
# Atlassian (Jira + Confluence) client
# --------------------------------------------------------------------------- #

class Atlassian:
    """Minimal Jira Cloud v3 / Confluence Cloud v2 REST client, logged in as one agent."""

    ISSUE_FIELDS = ["summary", "description", "issuetype", "labels"]

    def __init__(self, settings: JiraSettings, email: str, api_token: str):
        self.s = settings
        self.email = email
        self.session = requests.Session()
        self.session.auth = (email, api_token)
        self.session.headers.update({"Accept": "application/json"})

    def _request(self, method: str, url: str, **kwargs: Any) -> Any:
        resp = None
        for attempt in range(4):
            resp = self.session.request(method, url, timeout=30, **kwargs)
            if resp.status_code == 429 or resp.status_code >= 500:
                wait = retry_after(resp, default=2 ** (attempt + 1))
                log.warning("%s %s -> %s, retrying in %ss", method, url, resp.status_code, wait)
                time.sleep(wait)
                continue
            break
        if not resp.ok:
            raise RuntimeError(f"{method} {url} -> HTTP {resp.status_code}: {resp.text[:400]}")
        if not resp.content:
            return {}
        try:
            return resp.json()
        except ValueError:
            return {}

    # ---- Jira ---------------------------------------------------------------

    def ticket_url(self, key: str) -> str:
        return f"{self.s.base_url}/browse/{key}"

    def search_tickets(self, label: str) -> list[dict]:
        s = self.s
        clauses = [
            f'status = "{s.todo_status}"',
            f'labels = "{label}"',
            f'(labels IS EMPTY OR labels NOT IN ("{s.failed_label}"))',
        ]
        if s.project_key:
            clauses.insert(0, f'project = "{s.project_key}"')
        jql = " AND ".join(clauses) + " ORDER BY created ASC"
        log.info("JQL: %s", jql)
        data = self._request(
            "POST",
            f"{s.base_url}/rest/api/3/search/jql",
            json={"jql": jql, "fields": self.ISSUE_FIELDS, "maxResults": s.max_tickets},
        )
        return data.get("issues", [])[: s.max_tickets]

    def get_issue(self, key: str) -> dict:
        return self._request(
            "GET",
            f"{self.s.base_url}/rest/api/3/issue/{key}",
            params={"fields": ",".join(self.ISSUE_FIELDS)},
        )

    def create_issue(
        self, project_key: str, summary: str, issue_type: str, labels: list[str], description: dict
    ) -> str:
        data = self._request(
            "POST",
            f"{self.s.base_url}/rest/api/3/issue",
            json={
                "fields": {
                    "project": {"key": project_key},
                    "summary": summary,
                    "issuetype": {"name": issue_type},
                    "labels": labels,
                    "description": description,
                }
            },
        )
        return data["key"]

    def link_issues(self, inward: str, outward: str) -> None:
        self._request(
            "POST",
            f"{self.s.base_url}/rest/api/3/issueLink",
            json={"type": {"name": "Relates"}, "inwardIssue": {"key": inward}, "outwardIssue": {"key": outward}},
        )

    def remote_link_urls(self, key: str) -> list[str]:
        links = self._request("GET", f"{self.s.base_url}/rest/api/3/issue/{key}/remotelink")
        urls = []
        for link in links if isinstance(links, list) else []:
            url = (link.get("object") or {}).get("url")
            if url:
                urls.append(url)
        return urls

    def add_comment(self, key: str, text: str, link_url: str = "") -> None:
        content: list[dict] = [{"type": "text", "text": text}]
        if link_url:
            content.append({"type": "text", "text": " "})
            content.append(adf_text(link_url, link_url))
        body = {"body": {"type": "doc", "version": 1, "content": [{"type": "paragraph", "content": content}]}}
        self._request("POST", f"{self.s.base_url}/rest/api/3/issue/{key}/comment", json=body)

    def add_label(self, key: str, label: str) -> None:
        self._request(
            "PUT",
            f"{self.s.base_url}/rest/api/3/issue/{key}",
            json={"update": {"labels": [{"add": label}]}},
        )

    def transition(self, key: str, target_status: str) -> None:
        url = f"{self.s.base_url}/rest/api/3/issue/{key}/transitions"
        transitions = self._request("GET", url).get("transitions", [])
        wanted = target_status.lower()
        chosen = None
        for t in transitions:
            names = {(t.get("name") or "").lower(), ((t.get("to") or {}).get("name") or "").lower()}
            if wanted in names:
                chosen = t
                break
        if chosen is None:  # fall back to any transition landing in the "done" status category
            for t in transitions:
                if (((t.get("to") or {}).get("statusCategory") or {}).get("key")) == "done":
                    chosen = t
                    break
        if chosen is None:
            available = ", ".join(t.get("name", "?") for t in transitions) or "none"
            raise RuntimeError(f"No transition to '{target_status}' for {key} (available: {available})")
        self._request("POST", url, json={"transition": {"id": chosen["id"]}})

    def record_failure(self, key: str, reason: str, link_url: str = "") -> None:
        """Comment and label a failed ticket so the next run does not burn quota on it again."""
        try:
            self.add_comment(
                key,
                f"AI agent run failed: {reason[:500]} - labelled '{self.s.failed_label}'. "
                "Remove that label to retry.",
                link_url,
            )
            self.add_label(key, self.s.failed_label)
        except Exception:
            log.exception("%s: could not record the failure on the ticket", key)

    # ---- Confluence ---------------------------------------------------------

    def confluence_page_id(self, url: str) -> str | None:
        host_base = self.s.confluence_base_url
        if not (url.startswith(host_base) or "/wiki/" in url):
            return None
        match = re.search(r"/pages/(\d+)", url) or re.search(r"[?&]pageId=(\d+)", url)
        if match:
            return match.group(1)
        if "/wiki/x/" in url and url.startswith(host_base):  # tiny link: follow the redirect
            try:
                resp = self.session.get(url, timeout=30, allow_redirects=True)
                match = re.search(r"/pages/(\d+)", resp.url) or re.search(r"[?&]pageId=(\d+)", resp.url)
                return match.group(1) if match else None
            except requests.RequestException:
                return None
        return None

    def confluence_page_data(self, page_id: str) -> dict:
        return self._request(
            "GET",
            f"{self.s.confluence_base_url}/api/v2/pages/{page_id}",
            params={"body-format": "storage"},
        )

    def confluence_page(self, page_id: str) -> tuple[str, str]:
        data = self.confluence_page_data(page_id)
        storage = ((data.get("body") or {}).get("storage") or {}).get("value", "")
        return data.get("title", f"Page {page_id}"), html_to_text(storage)

    def create_confluence_page(self, parent_id: str, title: str, storage_html: str) -> str:
        """Create a page under `parent_id` (same space) and return its URL."""
        space_id = self.confluence_page_data(parent_id).get("spaceId")
        if not space_id:
            raise RuntimeError(f"Could not read the Confluence space of parent page {parent_id}")
        url = f"{self.s.confluence_base_url}/api/v2/pages"
        body = {
            "spaceId": space_id,
            "status": "current",
            "title": title,
            "parentId": parent_id,
            "body": {"representation": "storage", "value": storage_html},
        }
        try:
            data = self._request("POST", url, json=body)
        except RuntimeError as exc:
            if "title" not in str(exc).lower():
                raise
            # Titles are unique per space: a retried ticket gets a timestamped title.
            body["title"] = f"{title[:220]} ({time.strftime('%Y-%m-%d %H%M')})"
            data = self._request("POST", url, json=body)
        return f"{self.s.confluence_base_url}{(data.get('_links') or {}).get('webui', '')}"


def retry_after(resp: requests.Response, default: float) -> float:
    try:
        return min(float(resp.headers.get("Retry-After", default)), 90.0)
    except (TypeError, ValueError):
        return float(default)


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #

_BLOCK_NODES = {
    "paragraph", "heading", "listItem", "codeBlock", "blockquote", "tableRow",
    "rule", "panel", "mediaSingle", "taskItem", "decisionItem",
}
_URL_RE = r"https?://[^\s<>\"')\]]+"


def adf_to_text(node: Any, urls: list[str] | None = None) -> str:
    """Flatten an Atlassian Document Format tree to plain text, collecting link URLs."""
    if urls is None:
        urls = []
    if node is None:
        return ""
    if isinstance(node, str):  # some instances return plain strings
        urls.extend(re.findall(_URL_RE, node))
        return node
    if isinstance(node, list):
        return "".join(adf_to_text(n, urls) for n in node)
    if not isinstance(node, dict):
        return ""

    ntype = node.get("type", "")
    attrs = node.get("attrs") or {}
    if ntype == "text":
        text = node.get("text", "")
        urls.extend(re.findall(_URL_RE, text))
        for mark in node.get("marks") or []:
            href = (mark.get("attrs") or {}).get("href")
            if mark.get("type") == "link" and href:
                urls.append(href)
                if href not in text:
                    text += f" ({href})"
        return text
    if ntype == "hardBreak":
        return "\n"
    if ntype in ("inlineCard", "blockCard", "embedCard"):
        url = attrs.get("url", "")
        if url:
            urls.append(url)
        return url
    if ntype in ("mention", "emoji", "status", "date"):
        return str(attrs.get("text") or attrs.get("shortName") or attrs.get("timestamp") or "")

    text = adf_to_text(node.get("content") or [], urls)
    if ntype == "listItem":
        text = "- " + text.lstrip()
    if ntype in ("tableCell", "tableHeader"):
        text = text.strip() + " | "
    if ntype in _BLOCK_NODES and not text.endswith("\n"):
        text += "\n"
    return text


def adf_text(text: str, href: str = "") -> dict:
    node: dict = {"type": "text", "text": text}
    if href:
        node["marks"] = [{"type": "link", "attrs": {"href": href}}]
    return node


def adf_para(*nodes: dict) -> dict:
    return {"type": "paragraph", "content": list(nodes)}


def html_to_text(markup: str) -> str:
    """Crude but dependency-free conversion of Confluence storage format to text."""
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", "", markup or "")
    text = re.sub(r"(?i)<br\s*/?>|</(p|div|li|h[1-6]|tr|pre|blockquote|table)>", "\n", text)
    text = re.sub(r"(?i)</t[dh]>", " | ", text)
    text = re.sub(r"(?i)<li[^>]*>", "- ", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


def _inline_md(text: str) -> str:
    text = html.escape(text, quote=False)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)


def md_to_storage(markdown: str) -> str:
    """Small Markdown subset (headings, lists, code fences, paragraphs) -> Confluence storage."""
    out: list[str] = []
    code: list[str] = []
    list_kind = ""
    in_code = False

    def close_list() -> None:
        nonlocal list_kind
        if list_kind:
            out.append(f"</{list_kind}>")
            list_kind = ""

    for line in markdown.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            if in_code:
                out.append("<pre>" + html.escape("\n".join(code), quote=False) + "</pre>")
                code = []
            else:
                close_list()
            in_code = not in_code
            continue
        if in_code:
            code.append(line)
            continue
        if not stripped:
            close_list()
            continue
        heading = re.match(r"(#{1,6})\s+(.*)", stripped)
        if heading:
            close_list()
            level = len(heading.group(1))
            out.append(f"<h{level}>{_inline_md(heading.group(2))}</h{level}>")
            continue
        item = re.match(r"(?:[-*+]|\d+[.)])\s+(.*)", stripped)
        if item:
            kind = "ol" if stripped[0].isdigit() else "ul"
            if list_kind != kind:
                close_list()
                out.append(f"<{kind}>")
                list_kind = kind
            out.append(f"<li>{_inline_md(item.group(1))}</li>")
            continue
        close_list()
        out.append(f"<p>{_inline_md(stripped)}</p>")
    if in_code and code:
        out.append("<pre>" + html.escape("\n".join(code), quote=False) + "</pre>")
    close_list()
    return "".join(out)


def slugify(text: str, fallback: str = "general") -> str:
    """Lower-case folder-safe name: letters, digits and single hyphens only."""
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")[:50].strip("-")
    return slug or fallback


def field_line(text: str, name: str) -> str:
    """Value of a 'Name: value' line in ticket text, or ''."""
    match = re.search(rf"(?im)^\s*{re.escape(name)}\s*:\s*(.+?)\s*$", text or "")
    return match.group(1) if match else ""


def repo_folder(description: str, key: str, summary: str) -> str:
    """<project>/<use-case> for a ticket; every segment is re-slugged so ticket text cannot escape it."""
    stated = field_line(description, "Repository folder")
    if stated:
        parts = [slugify(p, "") for p in stated.replace("\\", "/").split("/")]
        parts = [p for p in parts if p][:4]
        if parts:
            return "/".join(parts)
    project = field_line(description, "Project") or key.rsplit("-", 1)[0]
    use_case = field_line(description, "Use case") or re.sub(r"^\[DEV\]\s*", "", summary)
    return f"{slugify(project)}/{slugify(use_case, slugify(key))}"


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n\n[... truncated to fit the model's free-tier token budget ...]"


TICKET_KEY_RE = re.compile(r"[A-Z][A-Z0-9_]*-\d+")


# --------------------------------------------------------------------------- #
# LLM
# --------------------------------------------------------------------------- #

@dataclass
class LLM:
    url: str
    model: str
    api_key: str
    max_output_tokens: int = 4000


def chat(llm: LLM, system: str, user: str) -> str:
    """One OpenAI-compatible chat-completions call with rate-limit aware retries."""
    payload = {
        "model": llm.model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0.2,
        "max_tokens": llm.max_output_tokens,
    }
    headers = {"Authorization": f"Bearer {llm.api_key}", "Content-Type": "application/json"}
    last_error = ""
    for attempt in range(6):
        try:
            resp = requests.post(llm.url, headers=headers, json=payload, timeout=180)
        except requests.RequestException as exc:
            last_error = str(exc)
            time.sleep(5 * (attempt + 1))
            continue
        if resp.status_code == 429 or resp.status_code >= 500:
            wait = retry_after(resp, default=20 * (attempt + 1))
            last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
            log.warning("LLM %s, retrying in %ss", resp.status_code, wait)
            time.sleep(wait)
            continue
        if resp.status_code == 413:
            raise RuntimeError(
                "LLM request exceeds the free-tier tokens-per-minute limit. "
                f"Lower MAX_CONTEXT_CHARS / LLM_MAX_OUTPUT_TOKENS. Response: {resp.text[:300]}"
            )
        if not resp.ok:
            raise RuntimeError(f"LLM call failed (model '{llm.model}'): HTTP {resp.status_code}: {resp.text[:400]}")
        choices = resp.json().get("choices") or []
        content = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
        if not content.strip():
            last_error = "empty completion"
            time.sleep(5)
            continue
        return content.strip()
    raise RuntimeError(f"LLM call failed after retries: {last_error}")
