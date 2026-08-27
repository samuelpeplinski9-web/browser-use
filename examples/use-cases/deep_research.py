"""
Deep research: Google search → top-N sources in parallel → cookie banners → report.

This is not "open one page and summarize it". It is a three-stage pipeline:

  1. Scout  — search Google, dismiss consent dialogs, collect organic result URLs
  2. Swarm  — open the top 5 links at the same time in isolated browsers, dismiss
              cookie banners on each site, and extract source notes
  3. Synth  — merge the notes into a cited markdown research report

Cookie handling is layered:
  - BrowserProfile.enable_default_extensions already loads "I still don't care
    about cookies"
  - A custom `dismiss_cookie_banners` action covers OneTrust, Cookiebot, Google
    consent, and generic Accept / Agree buttons (including shadow DOM)

Setup:
  1. Get an API key from https://cloud.browser-use.com/new-api-key
  2. export BROWSER_USE_API_KEY="your-key"

Usage:
  python examples/use-cases/deep_research.py
  python examples/use-cases/deep_research.py "impact of AI agents on software engineering"
  python examples/use-cases/deep_research.py --query "browser automation 2026" --sources 5 --headless
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from dotenv import load_dotenv

load_dotenv()

from pydantic import BaseModel, Field

from browser_use import ActionResult, Agent, BrowserSession, ChatBrowserUse, Tools
from browser_use.llm.messages import SystemMessage, UserMessage

# ---------------------------------------------------------------------------
# JavaScript helpers run inside the page via CDP
# ---------------------------------------------------------------------------

DISMISS_COOKIE_BANNERS_JS = r"""
(function () {
  const clicked = [];
  const TEXT_RE = /^\s*(accept( all)?( cookies)?|agree( to all)?|allow all|i agree|i accept|got it|ok|okay|continue|consent|alle akzeptieren|akzeptieren|zustimmen|einverstanden|tout accepter|j['’]accepte|aceptar( todo)?|accetta( tutto)?|aceitar( todos)?)\s*$/i;
  const SELECTORS = [
    '#onetrust-accept-btn-handler',
    '.onetrust-accept-btn-handler',
    '#CybotCookiebotDialogBodyLevelButtonLevelOptinAllowAll',
    '#CybotCookiebotDialogBodyButtonAccept',
    '#L2AGLb',
    'button[id*="accept-all" i]',
    'button[id*="acceptAll" i]',
    'button[data-testid*="accept" i]',
    'button[aria-label*="Accept all" i]',
    'button[aria-label*="Accept" i]',
    'button[aria-label*="Agree" i]',
    '.cc-allow',
    '.cc-dismiss',
    '[id*="cookie"] button',
    '[class*="cookie"] button',
    '[id*="consent"] button',
    'form[action*="consent"] button',
  ];

  function visible(el) {
    if (!el || !(el instanceof Element)) return false;
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || Number(style.opacity) === 0) return false;
    const r = el.getBoundingClientRect();
    return r.width > 8 && r.height > 8;
  }

  function clickEl(el, how) {
    if (!visible(el) || clicked.includes(el)) return false;
    try {
      el.click();
      clicked.push((el.innerText || el.getAttribute('aria-label') || how || 'button').trim().slice(0, 80));
      return true;
    } catch (e) {
      return false;
    }
  }

  function walk(root) {
    for (const sel of SELECTORS) {
      try {
        root.querySelectorAll(sel).forEach((el) => clickEl(el, sel));
      } catch (e) {}
    }
    const candidates = root.querySelectorAll('button, [role="button"], input[type="button"], input[type="submit"], a');
    candidates.forEach((el) => {
      const label = (el.innerText || el.value || el.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim();
      if (label && TEXT_RE.test(label)) clickEl(el, label);
    });
    root.querySelectorAll('*').forEach((el) => {
      if (el.shadowRoot) walk(el.shadowRoot);
    });
  }

  walk(document);
  return { dismissed: clicked.length, labels: clicked.slice(0, 8) };
})()
"""

EXTRACT_GOOGLE_ORGANIC_JS = r"""
(function (limit) {
  const SKIP_HOST = /(^|\.)(google|youtube|gstatic|googleusercontent|googleadservices|g\.page)\./i;
  const SKIP_PATH = /\/(search|imgres|preferences|setprefs|sorry)/i;
  const out = [];
  const seen = new Set();

  function unwrap(href) {
    try {
      const u = new URL(href, location.href);
      if (u.pathname === '/url') {
        const q = u.searchParams.get('q') || u.searchParams.get('url');
        if (q) return q;
      }
      return u.href;
    } catch (e) {
      return null;
    }
  }

  function add(href, title) {
    const clean = unwrap(href);
    if (!clean || !clean.startsWith('http')) return;
    let host, path;
    try {
      const u = new URL(clean);
      host = u.hostname.replace(/^www\./, '');
      path = u.pathname || '/';
    } catch (e) {
      return;
    }
    if (SKIP_HOST.test(host) || SKIP_PATH.test(path)) return;
    const key = host + path;
    if (seen.has(key)) return;
    seen.add(key);
    out.push({ title: (title || host).trim().slice(0, 200), url: clean, host: host });
  }

  const blocks = document.querySelectorAll('#search .g, #rso .g, #search [data-sokoban-container], #rso a h3');
  blocks.forEach((block) => {
    if (out.length >= limit) return;
    const heading = block.tagName === 'H3' ? block : block.querySelector('h3');
    const anchor = heading ? heading.closest('a') : block.querySelector('a[href]');
    if (!anchor) return;
    add(anchor.href, heading ? heading.innerText : anchor.innerText);
  });

  if (out.length < limit) {
    document.querySelectorAll('#search a[href^="http"], #rso a[href^="http"]').forEach((a) => {
      if (out.length >= limit) return;
      const heading = a.querySelector('h3');
      if (!heading && !a.closest('.g')) return;
      add(a.href, heading ? heading.innerText : a.innerText);
    });
  }

  return out.slice(0, limit);
})(LIMIT_PLACEHOLDER)
"""


# ---------------------------------------------------------------------------
# Structured models
# ---------------------------------------------------------------------------


class OrganicResult(BaseModel):
	title: str
	url: str
	host: str | None = None


class SearchHits(BaseModel):
	query: str
	results: list[OrganicResult] = Field(default_factory=list)


class SourceNotes(BaseModel):
	url: str
	title: str
	publisher: str | None = None
	published: str | None = None
	summary: str = Field(description='5-10 sentence synthesis of the page, not a dump')
	key_claims: list[str] = Field(default_factory=list)
	evidence: list[str] = Field(default_factory=list, description='Numbers, quotes, named studies')
	limitations: list[str] = Field(default_factory=list, description='Paywall, bias, thin content, age')
	cookie_banner_handled: bool = False


class ResearchReport(BaseModel):
	title: str
	executive_summary: str
	report_markdown: str
	open_questions: list[str] = Field(default_factory=list)
	sources_used: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Custom tools
# ---------------------------------------------------------------------------


async def _cdp_evaluate(browser_session: BrowserSession, expression: str):
	cdp_session = await browser_session.get_or_create_cdp_session()
	result = await cdp_session.cdp_client.send.Runtime.evaluate(
		params={'expression': expression, 'returnByValue': True, 'awaitPromise': True},
		session_id=cdp_session.session_id,
	)
	if result.get('exceptionDetails'):
		text = result['exceptionDetails'].get('text', 'JavaScript error')
		raise RuntimeError(text)
	return result.get('result', {}).get('value')


def build_tools(output_model: type[BaseModel]) -> Tools:
	"""Tools instance with cookie + SERP helpers and a structured `done` action."""
	tools = Tools(output_model=output_model)

	@tools.action(
		'Dismiss cookie / consent / GDPR banners on the current page. '
		'Call this as soon as a cookie dialog, "Accept all", or Google consent screen appears. '
		'Safe to call even if no banner is visible.'
	)
	async def dismiss_cookie_banners(browser_session: BrowserSession):
		try:
			data = await _cdp_evaluate(browser_session, DISMISS_COOKIE_BANNERS_JS)
		except Exception as e:
			return ActionResult(error=f'Cookie banner script failed: {e}')
		dismissed = (data or {}).get('dismissed', 0)
		labels = (data or {}).get('labels') or []
		if dismissed:
			msg = f'Dismissed {dismissed} cookie/consent control(s): {labels}'
		else:
			msg = 'No cookie/consent banner found (or it was already gone).'
		return ActionResult(extracted_content=msg, long_term_memory=msg)

	@tools.registry.action(
		'Extract the top organic Google result URLs from the current SERP. '
		'Skips ads, Google properties, and duplicate hosts. Call after the results page is visible.',
		domains=['google.com', '*.google.com'],
	)
	async def extract_google_organic_results(browser_session: BrowserSession, limit: int = 5):
		limit = max(1, min(int(limit), 10))
		expression = EXTRACT_GOOGLE_ORGANIC_JS.replace('LIMIT_PLACEHOLDER', str(limit))
		try:
			data = await _cdp_evaluate(browser_session, expression)
		except Exception as e:
			return ActionResult(error=f'Failed to parse Google results: {e}')
		results = data if isinstance(data, list) else []
		payload = json.dumps(results, ensure_ascii=False)
		memory = f'Extracted {len(results)} organic Google result(s).'
		return ActionResult(
			extracted_content=payload,
			long_term_memory=memory,
			include_extracted_content_only_once=True,
		)

	return tools


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------


def make_llm(model: str) -> ChatBrowserUse:
	return ChatBrowserUse(model=model)


def make_browser(headless: bool, profile_dir: str | None = None) -> BrowserSession:
	kwargs: dict = {
		'headless': headless,
		'keep_alive': False,
		# Loads uBlock + "I still don't care about cookies" as a first line of defense
		'enable_default_extensions': True,
	}
	if profile_dir:
		kwargs['user_data_dir'] = profile_dir
	return BrowserSession(**kwargs)


async def scout_google(query: str, n_sources: int, llm, headless: bool) -> list[OrganicResult]:
	"""Search Google and return the top organic result URLs."""
	print(f'\n🔎 Scout: searching Google for {query!r}')
	tools = build_tools(SearchHits)
	profile_dir = tempfile.mkdtemp(prefix='bu-scout-')
	browser = make_browser(headless=headless, profile_dir=profile_dir)

	task = f"""
You are the scout for a deep-research pipeline.

1. Search Google for: {query}
   Use the search action with engine="google". Prefer the web results view.
2. If a cookie / consent / "Before you continue" dialog appears (Google or otherwise),
   immediately call dismiss_cookie_banners. Repeat once if it comes back.
3. Call extract_google_organic_results with limit={n_sources}.
   If you get fewer than {n_sources} URLs, scroll down once and call it again.
4. Call done with query={query!r} and the organic results (title + url).
   Do not open the result links yourself — other agents will do that in parallel.
""".strip()

	agent = Agent(
		task=task,
		llm=llm,
		browser=browser,
		tools=tools,
		output_model_schema=SearchHits,
		use_judge=False,
		directly_open_url=False,
	)

	try:
		history = await agent.run(max_steps=18)
	finally:
		try:
			await browser.kill()
		except Exception:
			pass

	hits = history.structured_output
	if hits and hits.results:
		return hits.results[:n_sources]

	# Fallback: parse any JSON the scout dumped via the extract tool
	for chunk in history.extracted_content():
		try:
			parsed = json.loads(chunk)
		except Exception:
			continue
		if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict) and 'url' in parsed[0]:
			return [OrganicResult.model_validate(item) for item in parsed][:n_sources]

	raise RuntimeError('Scout finished without organic result URLs. Try a different query or disable headless.')


async def research_source(
	index: int,
	hit: OrganicResult,
	query: str,
	llm,
	headless: bool,
) -> SourceNotes:
	"""Open one source in its own browser, dismiss cookies, extract notes."""
	print(f'  🌐 Researcher {index + 1}: {hit.url}')
	tools = build_tools(SourceNotes)
	profile_dir = tempfile.mkdtemp(prefix=f'bu-source-{index}-')
	browser = make_browser(headless=headless, profile_dir=profile_dir)

	task = f"""
Research question: {query}

Open this source (and only this source): {hit.url}

Workflow:
1. As soon as the page loads, call dismiss_cookie_banners. If a paywall, newsletter,
   or cookie overlay returns, dismiss it again and continue with whatever content is visible.
2. Scroll through the main article / docs / report. Skip nav, ads, and related-link farms.
3. Extract substance, not chrome:
   - title, publisher, date if shown
   - a tight 5-10 sentence summary
   - key claims
   - concrete evidence (numbers, quotes, named studies)
   - limitations (paywall, opinion, marketing, outdated)
4. Call done with SourceNotes. Set cookie_banner_handled=true if you dismissed a banner
   or none was present. Do not write the final multi-source report.
""".strip()

	agent = Agent(
		task=task,
		llm=llm,
		browser=browser,
		tools=tools,
		output_model_schema=SourceNotes,
		use_judge=False,
		max_actions_per_step=6,
	)

	try:
		history = await asyncio.wait_for(agent.run(max_steps=22), timeout=360)
	except TimeoutError:
		return SourceNotes(
			url=hit.url,
			title=hit.title,
			summary='Timed out while reading this source.',
			limitations=['Researcher timed out after 6 minutes'],
		)
	except Exception as e:
		return SourceNotes(
			url=hit.url,
			title=hit.title,
			summary=f'Failed to research this source: {type(e).__name__}: {e}',
			limitations=[str(e)],
		)
	finally:
		try:
			await browser.kill()
		except Exception:
			pass

	notes = history.structured_output
	if notes:
		if not notes.url:
			notes.url = hit.url
		return notes

	fallback = history.final_result() or 'No structured notes returned.'
	return SourceNotes(url=hit.url, title=hit.title, summary=str(fallback)[:4000], limitations=['Unstructured fallback'])


async def synthesize_report(query: str, notes: list[SourceNotes], llm) -> str:
	"""Turn parallel source notes into a cited markdown report."""
	print('\n🧠 Synth: writing the research report')
	bundle = json.dumps([n.model_dump() for n in notes], indent=2, ensure_ascii=False)
	prompt = f"""
You are a research analyst. Write a deep research report from the source notes below.

Research question: {query}

Rules:
- Synthesize. Do not concatenate the notes.
- Compare sources: where they agree, where they conflict, what is missing.
- Cite with markdown links using the source URLs.
- Flag weak or single-source claims.
- Include: title, executive summary, themed body sections, limitations, open questions, source list.
- Output markdown only.

Source notes (JSON):
{bundle}
""".strip()

	try:
		response = await llm.ainvoke(
			[
				SystemMessage(content='You write rigorous, cited research reports in markdown.'),
				UserMessage(content=prompt),
			],
			output_format=ResearchReport,
		)
		report: ResearchReport = response.completion  # type: ignore[assignment]
		return report.report_markdown if report.report_markdown else _fallback_markdown(query, notes)
	except Exception as e:
		print(f'  ⚠️ Structured synthesis failed ({type(e).__name__}: {e}); writing a local fallback report.')
		return _fallback_markdown(query, notes)


def _fallback_markdown(query: str, notes: list[SourceNotes]) -> str:
	lines = [
		f'# Deep research: {query}',
		'',
		f'_Generated {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")} from {len(notes)} parallel sources._',
		'',
		'## Executive summary',
		'',
		'Automated synthesis was unavailable; the notes from each source are compiled below.',
		'',
	]
	for i, n in enumerate(notes, 1):
		lines += [
			f'## {i}. {n.title}',
			'',
			f'Source: [{n.url}]({n.url})',
			'',
			n.summary,
			'',
		]
		if n.key_claims:
			lines.append('**Claims**')
			lines.extend(f'- {c}' for c in n.key_claims)
			lines.append('')
		if n.evidence:
			lines.append('**Evidence**')
			lines.extend(f'- {e}' for e in n.evidence)
			lines.append('')
		if n.limitations:
			lines.append('**Limitations**')
			lines.extend(f'- {lim}' for lim in n.limitations)
			lines.append('')
	lines += ['## Sources', '']
	lines.extend(f'- [{n.title}]({n.url})' for n in notes)
	lines.append('')
	return '\n'.join(lines)


def slugify(text: str) -> str:
	slug = re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')
	return slug[:60] or 'research'


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description='Parallel Google deep-research agent')
	parser.add_argument('query', nargs='*', help='Research question')
	parser.add_argument('--query', dest='query_flag', default=None, help='Research question (alternative to positional)')
	parser.add_argument('--sources', type=int, default=5, help='How many top Google links to open in parallel (default: 5)')
	parser.add_argument('--headless', action='store_true', help='Run browsers headless')
	parser.add_argument('--model', default='bu-2-0-mini-preview', help='ChatBrowserUse model id')
	parser.add_argument('--output', default=None, help='Markdown report path (default: ./tmp/deep_research/<slug>.md)')
	return parser.parse_args()


async def run(query: str, n_sources: int, headless: bool, model: str, output: Path) -> Path:
	n_sources = max(1, min(n_sources, 8))
	llm = make_llm(model)

	hits = await scout_google(query, n_sources, llm, headless)
	if not hits:
		raise RuntimeError('No organic results to research.')

	print('\n📋 Top sources:')
	for i, hit in enumerate(hits, 1):
		print(f'  {i}. {hit.title}\n     {hit.url}')

	print(f'\n🚀 Opening {len(hits)} sources simultaneously (isolated browsers)...')
	gathered = await asyncio.gather(
		*[research_source(i, hit, query, llm, headless) for i, hit in enumerate(hits)],
		return_exceptions=True,
	)

	notes: list[SourceNotes] = []
	for hit, item in zip(hits, gathered):
		if isinstance(item, SourceNotes):
			notes.append(item)
		elif isinstance(item, Exception):
			notes.append(
				SourceNotes(
					url=hit.url,
					title=hit.title,
					summary=f'Researcher crashed: {type(item).__name__}: {item}',
					limitations=['Parallel researcher exception'],
				)
			)
		else:
			notes.append(SourceNotes(url=hit.url, title=hit.title, summary=str(item)))

	report = await synthesize_report(query, notes, llm)
	output.parent.mkdir(parents=True, exist_ok=True)
	output.write_text(report, encoding='utf-8')

	notes_path = output.with_suffix('.sources.json')
	notes_path.write_text(
		json.dumps(
			{
				'query': query,
				'generated_at': datetime.now(timezone.utc).isoformat(),
				'sources': [n.model_dump() for n in notes],
			},
			indent=2,
			ensure_ascii=False,
		),
		encoding='utf-8',
	)

	print(f'\n✅ Report written to {output}')
	print(f'🗂️  Source notes: {notes_path}')
	print('\n' + '=' * 72 + '\n')
	print(report)
	return output


def main() -> None:
	args = parse_args()
	query = args.query_flag or ' '.join(args.query).strip()
	if not query:
		query = 'state of AI browser agents in 2026'
		print(f'No query given — using default: {query!r}')

	if not os.getenv('BROWSER_USE_API_KEY'):
		print('BROWSER_USE_API_KEY is not set. Get a key at https://cloud.browser-use.com/new-api-key')
		sys.exit(1)

	output = Path(args.output) if args.output else Path('tmp') / 'deep_research' / f'{slugify(query)}.md'
	# Host is only used to keep the default filename short; query itself is the real input
	_ = urlparse
	_ = parse_qs

	asyncio.run(run(query, args.sources, args.headless, args.model, output))


if __name__ == '__main__':
	main()
