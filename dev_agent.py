#!/usr/bin/env python3
"""
dev_agent.py - the Developer agent.

Runs in its own workflow (.github/workflows/dev_agent.yml), which starts automatically
when the PM agent's workflow finishes (or on demand). It logs in to Jira as the
Developer account and to GitHub with the Developer's token, and never sees the PM
agent's credentials. For every developer ticket in "To Do" labelled "ai-ready" it:

  1. Comments that work has started.
  2. Builds the deliverable from the specification in the ticket, inside the
     "Repository folder:" the PM agent wrote (<project>/<use-case>, optionally below OUTPUT_ROOT).
  3. Opens a pull request on a branch named after the ticket.
  4. Comments the PR link and moves the ticket to Done.

Developer switch (DEVELOPER_ENGINE):
  gemini (default)  Steps 2-4 run here, with the Developer on the free tier.
  claude            Step 2 only writes each specification to HANDOFF_DIR. The workflow's
                    Claude Developer job then implements it in the target repo, opens the PR
                    and calls this script again with AGENT_PHASE=finalize (or =fail) to update Jira.

Environment:
  JIRA_BASE_URL                        Atlassian site, e.g. https://yourcompany.atlassian.net
  DEV_JIRA_EMAIL, DEV_JIRA_API_TOKEN   the Developer account (fallback: JIRA_EMAIL / JIRA_API_TOKEN)
  DEV_GH_PAT                           the Developer's GitHub token (fallback: GH_MACHINE_PAT)
  TARGET_REPO                          owner/repo that receives the pull requests
  GEMINI_API_KEY                       free-tier Developer (fallback: LLM_API_KEY with LLM_PROVIDER)
  Optional: DEVELOPER_ENGINE, DEVELOPER_MODEL, JIRA_LABEL (ai-ready), JIRA_DONE_STATUS (Done),
            BASE_BRANCH, OUTPUT_ROOT, TICKET_KEYS (comma-separated tickets to work even if Jira
            search has not indexed them yet), JIRA_PROJECT_KEY, MAX_TICKETS_PER_RUN, HANDOFF_DIR, DRY_RUN
  Finalize/fail phases: AGENT_PHASE, TICKET_KEY, PR_URL, FAILURE_REASON, FAILURE_URL
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from typing import Any

from github import Auth, Github, GithubException, InputGitTreeElement

from agents_common import (
    LLM,
    LLM_PROVIDERS,
    TICKET_KEY_RE,
    Atlassian,
    JiraSettings,
    adf_to_text,
    chat,
    env,
    env_bool,
    load_jira_settings,
    repo_folder,
    setup_logging,
    truncate,
    write_output,
    write_step_summary,
)

log = logging.getLogger("dev_agent")

DEVELOPER_ENGINES = ("gemini", "claude")
PHASES = ("run", "finalize", "fail")  # finalize/fail only update Jira for one ticket


@dataclass
class DevConfig:
    jira: JiraSettings
    email: str
    api_token: str
    label: str
    done_status: str
    engine: str
    llm: LLM | None
    github_token: str
    target_repo: str
    base_branch: str
    output_root: str
    ticket_keys: list[str]
    phase: str
    handoff_dir: str
    dry_run: bool


def _developer_llm(required: bool) -> LLM | None:
    """Gemini free tier when GEMINI_API_KEY is set, otherwise the shared LLM_* settings."""
    max_tokens = int(env("LLM_MAX_OUTPUT_TOKENS", "4000"))
    if env("GEMINI_API_KEY"):
        url, model = LLM_PROVIDERS["gemini"]
        return LLM(url, env("DEVELOPER_MODEL", model), env("GEMINI_API_KEY"), max_tokens)
    provider = env("LLM_PROVIDER", "groq").lower()
    if provider not in LLM_PROVIDERS:
        raise SystemExit(f"LLM_PROVIDER must be one of {sorted(LLM_PROVIDERS)}, got '{provider}'")
    url, model = LLM_PROVIDERS[provider]
    key = env("LLM_API_KEY")
    if not key:
        if required:
            raise SystemExit("Missing the Developer's LLM key: set GEMINI_API_KEY")
        return None
    if required and provider != "gemini":
        log.warning("No GEMINI_API_KEY is set; the Developer falls back to '%s'.", provider)
    return LLM(env("LLM_BASE_URL", url), env("DEVELOPER_MODEL", env("LLM_MODEL", model)), key, max_tokens)


def load_config() -> DevConfig:
    engine = env("DEVELOPER_ENGINE", "gemini").lower()
    if engine not in DEVELOPER_ENGINES:
        raise SystemExit(f"DEVELOPER_ENGINE must be one of {list(DEVELOPER_ENGINES)}, got '{engine}'")
    phase = env("AGENT_PHASE", "run").lower()
    if phase not in PHASES:
        raise SystemExit(f"AGENT_PHASE must be one of {list(PHASES)}, got '{phase}'")
    working = phase == "run"  # the Jira-only phases need no LLM or GitHub credentials

    email = env("DEV_JIRA_EMAIL", env("JIRA_EMAIL"))
    token = env("DEV_JIRA_API_TOKEN", env("JIRA_API_TOKEN"))
    if not (email and token):
        raise SystemExit("Missing the Developer's Jira login: set DEV_JIRA_EMAIL and DEV_JIRA_API_TOKEN")
    dry_run = env_bool("DRY_RUN")
    github_token = env("DEV_GH_PAT", env("GH_MACHINE_PAT"))
    if working and not dry_run and not github_token:
        raise SystemExit("Missing the Developer's GitHub token: set DEV_GH_PAT")

    keys = [k.strip().upper() for k in re.split(r"[,\s]+", env("TICKET_KEYS")) if k.strip()]
    bad = [k for k in keys if not TICKET_KEY_RE.fullmatch(k)]
    if bad:
        raise SystemExit(f"TICKET_KEYS has invalid ticket keys: {', '.join(bad)}")

    output_root = env("OUTPUT_ROOT").strip("/")
    return DevConfig(
        jira=load_jira_settings(),
        email=email,
        api_token=token,
        label=env("JIRA_LABEL", "ai-ready"),
        done_status=env("JIRA_DONE_STATUS", "Done"),
        engine=engine,
        llm=_developer_llm(required=working and engine == "gemini"),
        github_token=github_token,
        target_repo=env("TARGET_REPO", required=working and not dry_run),
        base_branch=env("BASE_BRANCH"),
        output_root="" if output_root == "." else output_root,
        ticket_keys=keys,
        phase=phase,
        handoff_dir=env("HANDOFF_DIR", "handoff"),
        dry_run=dry_run,
    )


DEVELOPER_SYSTEM = """You are the Developer on a small software team.
You receive a technical specification. Produce the complete deliverable: working code, a proof of
concept, or documentation, exactly as the specification asks.

Output format - follow it exactly, with no text before the first block:

=== FILE: relative/path/to/file.ext ===
<full file content, no Markdown fences around it>
=== END FILE ===

Repeat that block for every file. Then finish with:

=== SUMMARY ===
<2-5 sentences describing what you built and how to run or read it>

Rules:
- Relative paths only. Never write under .github/ or .git/.
- Files must be complete - no placeholders, no "TODO: implement".
- Include a README.md explaining usage whenever you produce code.
- Prefer a few small files over one huge one; keep total output compact."""


def safe_repo_path(path: str) -> str | None:
    """Normalise a model-supplied path; reject traversal and CI/git internals."""
    parts = [p for p in path.strip().strip("`'\"").replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts or ".." in parts:
        return None
    if parts[0].lower() in (".github", ".git"):
        return None
    if any(len(p) > 120 or re.search(r"[\x00-\x1f:*?<>|]", p) for p in parts):
        return None
    return "/".join(parts)


_FILE_BLOCK = re.compile(
    r"^=== FILE:\s*(?P<path>.+?)\s*===[ \t]*\n(?P<body>.*?)(?=^=== END FILE ===|^=== FILE:|^=== SUMMARY ===|\Z)",
    re.S | re.M,
)


def parse_developer_output(raw: str, key: str) -> tuple[dict[str, str], str]:
    files: dict[str, str] = {}
    for match in _FILE_BLOCK.finditer(raw):
        path = safe_repo_path(match.group("path"))
        if not path:
            log.warning("Skipping unsafe or invalid path from Developer: %r", match.group("path"))
            continue
        body = match.group("body")
        fenced = re.match(r"\A\s*```[^\n]*\n(.*?)\n```\s*\Z", body, re.S)  # strip a wrapping fence
        if fenced:
            body = fenced.group(1)
        files[path] = body.strip("\n") + "\n"

    summary_match = re.search(r"^=== SUMMARY ===[ \t]*\n(.*)\Z", raw, re.S | re.M)
    summary = summary_match.group(1).strip() if summary_match else ""

    if not files:  # model ignored the format: keep its answer as a single document
        files[f"{key}.md"] = raw.strip() + "\n"
        summary = summary or "Developer output did not follow the file format; saved as one document."
    return files, summary or "Deliverable generated from the technical specification."


def build_deliverable(cfg: DevConfig, key: str, spec: str) -> tuple[dict[str, str], str]:
    raw = chat(cfg.llm, DEVELOPER_SYSTEM, f"Ticket: {key}\n\n{spec}\n\nProduce the deliverable now.")
    return parse_developer_output(raw, key)


# --------------------------------------------------------------------------- #
# GitHub
# --------------------------------------------------------------------------- #

def find_open_pr(repo: Any, branch: str) -> str | None:
    for pr in repo.get_pulls(state="open", head=f"{repo.owner.login}:{branch}"):
        return pr.html_url
    return None


def publish_pull_request(
    cfg: DevConfig, repo: Any, key: str, title: str, files: dict[str, str], pr_body: str
) -> str:
    """Create branch <key> from the base branch with one commit, then open a PR."""
    base = cfg.base_branch or repo.default_branch
    base_commit = repo.get_git_commit(repo.get_branch(base).commit.sha)

    elements = [
        InputGitTreeElement(path=path, mode="100644", type="blob", content=content)
        for path, content in sorted(files.items())
    ]
    tree = repo.create_git_tree(elements, base_tree=base_commit.tree)
    commit = repo.create_git_commit(f"{key}: {title}"[:72], tree, [base_commit])

    try:
        repo.create_git_ref(ref=f"refs/heads/{key}", sha=commit.sha)
    except GithubException as exc:
        if exc.status != 422:
            raise
        log.info("Branch %s already exists; moving it to the new commit", key)
        repo.get_git_ref(f"heads/{key}").edit(sha=commit.sha, force=True)

    pr = repo.create_pull(title=f"[{key}] {title}"[:250], body=pr_body, base=base, head=key)
    return pr.html_url


# --------------------------------------------------------------------------- #
# Claude hand-off
# --------------------------------------------------------------------------- #

def write_handoff(cfg: DevConfig, dev: Atlassian, key: str, summary: str, spec: str, repo_dir: str) -> None:
    """Save the specification for the workflow's Claude Developer job."""
    if not TICKET_KEY_RE.fullmatch(key):  # the key becomes a branch name and a path
        raise RuntimeError(f"Unexpected ticket key format: {key!r}")
    out_dir = os.path.join(cfg.handoff_dir, key)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "SPEC.md"), "w", encoding="utf-8") as fh:
        fh.write(spec.strip() + "\n")
    meta = {"key": key, "summary": summary, "ticket_url": dev.ticket_url(key), "folder": repo_dir}
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh)


def finish_ticket(cfg: DevConfig, dev: Atlassian) -> int:
    """AGENT_PHASE=finalize|fail: record the Claude Developer job's result on one ticket."""
    key = env("TICKET_KEY", required=True)
    if cfg.phase == "finalize":
        pr_url = env("PR_URL", required=True)
        dev.add_comment(key, "Developer agent (Claude) opened a pull request for this ticket:", pr_url)
        dev.transition(key, cfg.done_status)
        log.info("%s: commented and transitioned to %s", key, cfg.done_status)
    else:
        dev.record_failure(key, env("FAILURE_REASON", "The Claude Developer job failed."), env("FAILURE_URL"))
        log.info("%s: recorded the failure", key)
    return 0


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def process_ticket(cfg: DevConfig, dev: Atlassian, repo: Any, issue: dict, handoff: list[str]) -> str:
    """Developer ticket -> pull request; all Jira activity as the Developer."""
    key = issue["key"]
    fields = issue.get("fields") or {}
    summary = (fields.get("summary") or key).strip()
    log.info("=== Developer: %s: %s ===", key, summary)

    # A previous run may have opened the PR but failed to close the ticket: just finish the job.
    pr_url = None if cfg.dry_run else find_open_pr(repo, key)
    if pr_url:
        log.info("%s: open PR already exists (%s); skipping generation", key, pr_url)
    else:
        spec = adf_to_text(fields.get("description")).strip()
        if not spec:
            raise RuntimeError("The ticket has no description, so there is nothing to build.")
        folder = repo_folder(spec, key, summary)
        prefix = "/".join(part for part in (cfg.output_root, folder) if part)
        spec = truncate(spec, 30000)
        log.info("%s: repository folder %s/", key, prefix)
        engine = "Claude" if cfg.engine == "claude" else "free tier"

        if not cfg.dry_run:
            try:
                dev.add_comment(key, f"Developer agent: picked up this ticket and started work ({engine}).")
            except Exception as exc:  # traceability only; never fail the ticket over it
                log.warning("%s: could not post the start comment: %s", key, exc)

        if cfg.engine == "claude":
            if cfg.dry_run:
                print(f"\n----- {key} SPEC (Claude Developer would implement this) -----\n{spec}\n")
                return "(dry run - nothing written)"
            write_handoff(cfg, dev, key, summary, spec, prefix)
            handoff.append(key)
            log.info("%s: specification handed off to the Claude Developer job", key)
            return "(handed off)"

        files, dev_summary = build_deliverable(cfg, key, spec)
        log.info("%s: Developer produced %d file(s): %s", key, len(files), ", ".join(files))

        repo_files = {f"{prefix}/{p}": c for p, c in files.items()}
        repo_files[f"{prefix}/specs/{key}.md"] = spec.strip() + "\n"

        if cfg.dry_run:
            log.info("DRY_RUN: would commit %s", sorted(repo_files))
            for path, content in sorted(files.items()):
                print(f"----- {key} FILE {path} -----\n{content}")
            return "(dry run - nothing written)"

        file_list = "\n".join(f"- `{p}`" for p in sorted(repo_files))
        pr_body = (
            f"Automated change for [{key}]({dev.ticket_url(key)}): **{summary}**\n\n"
            f"### Summary\n{dev_summary}\n\n### Files\n{file_list}\n\n"
            "---\n_Generated by the PM and Developer agents. "
            "This code has not been run or reviewed by a human - review before merging._"
        )
        pr_url = publish_pull_request(cfg, repo, key, summary, repo_files, pr_body)
        log.info("%s: opened %s", key, pr_url)

    dev.add_comment(key, "Developer agent opened a pull request for this ticket:", pr_url)
    dev.transition(key, cfg.done_status)
    log.info("%s: commented and transitioned to %s", key, cfg.done_status)
    write_step_summary(f"- {key}: {pr_url}")
    return pr_url


def collect_tickets(cfg: DevConfig, dev: Atlassian) -> list[dict]:
    issues = dev.search_tickets(cfg.label)
    known = {i.get("key") for i in issues}
    for key in cfg.ticket_keys:  # named tickets are fetched directly: Jira search can lag behind creation
        if key in known:
            continue
        try:
            issue = dev.get_issue(key)
        except Exception as exc:
            log.warning("%s: could not read the ticket: %s", key, exc)
            continue
        labels = (issue.get("fields") or {}).get("labels") or []
        if cfg.label not in labels or cfg.jira.failed_label in labels:
            log.warning("%s: skipped - it needs the '%s' label and not '%s'", key, cfg.label, cfg.jira.failed_label)
            continue
        issues.append(issue)
        known.add(key)
    return issues[: cfg.jira.max_tickets]


def main() -> int:
    setup_logging()
    cfg = load_config()
    dev = Atlassian(cfg.jira, cfg.email, cfg.api_token)
    if cfg.phase != "run":
        return finish_ticket(cfg, dev)

    log.info("Developer logs in to Jira as %s", dev.email)
    log.info(
        "Developer engine: %s",
        "claude (workflow job)" if cfg.engine == "claude" else f"free tier, model {cfg.llm.model}",
    )

    issues = collect_tickets(cfg, dev)
    log.info("%d ticket(s) labelled '%s'", len(issues), cfg.label)

    repo = None
    if issues and not cfg.dry_run:
        repo = Github(auth=Auth.Token(cfg.github_token)).get_repo(cfg.target_repo)

    handoff: list[str] = []
    failures = 0
    for issue in issues:
        key = issue.get("key", "?")
        try:
            process_ticket(cfg, dev, repo, issue, handoff)
        except Exception as exc:
            failures += 1
            log.exception("%s: failed", key)
            write_step_summary(f"- {key}: failed - {str(exc)[:200]}")
            if not cfg.dry_run:
                dev.record_failure(key, str(exc))

    write_output("tickets", json.dumps(handoff))
    log.info("Developer run finished: %d ticket(s) processed, %d failed", len(issues) - failures, failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
