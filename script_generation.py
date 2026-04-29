import os
import time
import logging
import json
from jsonschema import validate, ValidationError
import textwrap
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlencode
from requests.adapters import HTTPAdapter, Retry
import re
import unicodedata
import math
import time
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lex_rank import LexRankSummarizer
import numpy as np
import base64
import faiss
import importlib
from typing import Pattern, Match
from dotenv import load_dotenv
# optionally accept relaxed JSON (trailing commas, single quotes) if available
try:
    import json5  # pip install json5
except Exception:
    json5 = None


# Load environment variables
load_dotenv()
# Optional readability parser for HTML
try:
    from readability import Document  # pip install readability-lxml
    HAVE_READABILITY = True
except Exception:
    HAVE_READABILITY = False

# Optional docx writer
try:
    from docx import Document as DocxDocument  # pip install python-docx
    HAVE_DOCX = True
except Exception:
    HAVE_DOCX = False


GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_CX = os.getenv("GOOGLE_CX")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# embeddings client will be initialized per-use with API key via OpenAI()
ENDPOINT = os.getenv("ENDPOINT", "https://api.groq.com/openai/v1/chat/completions")
MODEL = os.getenv("MODEL", "llama-3.1-8b-instant")
USER_AGENT = os.getenv("USER_AGENT", "prof-scraper-bot/1.0 (+https://example.com)")
DEFAULT_TIMEOUT = float(os.getenv("REQUESTS_TIMEOUT", "20"))
SLEEP_BETWEEN_REQUESTS = float(os.getenv("SLEEP_BETWEEN_REQUESTS", "1.2"))
RETRY = int(os.getenv("RETRY", "3"))
MAX_RESULTS = 5
MAX_AGG_CHARS = 11000  # keep aggregated text reasonably sized for LLM call
# ----------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})
retries = Retry(total=3, backoff_factor=0.5, status_forcelist=[429, 502, 503, 504])
session.mount("https://", HTTPAdapter(max_retries=retries))
session.mount("http://", HTTPAdapter(max_retries=retries))


def _parse_retry_seconds(resp):
    """
    Try to extract a wait time (seconds) from:
      - HTTP Retry-After header (int or float)
      - JSON error message text like "Please try again in 37.719s"
    Returns seconds (float) or None.
    """
    try:
        if 'Retry-After' in resp.headers:
            val = resp.headers.get('Retry-After')
            # Retry-After can be seconds or HTTP-date; try numeric parse first
            try:
                return float(val)
            except Exception:
                pass
        # try to parse JSON body message
        text = resp.text or ""
        # try regex looking for "in XXs" or "in XX seconds"
        m = re.search(r"in\s+([0-9]+(?:\.[0-9]+)?)\s*s", text, re.IGNORECASE)
        if m:
            return float(m.group(1))
        m2 = re.search(r"in\s+([0-9]+(?:\.[0-9]+)?)\s+seconds", text, re.IGNORECASE)
        if m2:
            return float(m2.group(1))
    except Exception:
        pass
    return None

# --- robust string-literal escaper: forcibly escape control chars inside JSON string literals ---
def _escape_control_chars_in_strings(json_like: str) -> str:
    """
    Find JSON string literals and replace raw control characters inside them:
      - \r, \n, \t => \\r, \\n, \\t
      - any other C0 controls => \\u00XX hex escapes
    This preserves valid backslash escapes already present.
    """
    string_re = re.compile(r'"([^"\\]*(?:\\.[^"\\]*)*)"', flags=re.DOTALL)
    def _repl(m):
        inner = m.group(1)
        # Replace raw CR/LF/TAB with explicit escape sequences
        inner2 = inner.replace('\r', '\\r').replace('\n', '\\n').replace('\t', '\\t')
        # Any remaining C0 control characters -> \u00xx
        def esc_ctrl(match):
            ch = match.group(0)
            return '\\u%04x' % ord(ch)
        inner3 = re.sub(r'[\x00-\x1f]', esc_ctrl, inner2)
        return '"' + inner3 + '"'
    return string_re.sub(_repl, json_like)
 
# helper functions for JSON sanitize
def _normalize_unicode(s: str) -> str:
    return unicodedata.normalize('NFC', s)

def _replace_nbsp(s: str) -> str:
    return s.replace('\u00A0', ' ')

def _remove_c0_controls(s: str) -> str:
    return re.sub(r'[\x00-\x1f]', '', s)

def _escape_lone_backslashes(s: str) -> str:
    return re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', s)

def _escape_newlines_inside_strings(s: str) -> str:
    return s.replace('\n', '\\n')

def sanitize_for_json_parse(s: str) -> str:
    s = _normalize_unicode(s)
    s = _replace_nbsp(s)
    s = _remove_c0_controls(s)
    s = _escape_lone_backslashes(s)
    # NEW: escape control chars inside string literals (stronger than previous)
    s = _escape_control_chars_in_strings(s)
    # also preserve previous attempt to escape newlines inside strings if present
    s = _escape_newlines_inside_strings(s)
    # remove stray unescaped quotes followed by commas before bullet items (e.g. ",\n* )
    s = re.sub(r'"\s*,\s*\n\s*\*', '\n*', s)
    return s

# -------------------------
# Robust JSON parsing helper
# -------------------------
_trailing_comma_re = re.compile(r',\s*(?P<closer>[\]\}])')

def _remove_trailing_commas(s: str) -> str:
    prev = None
    out = s
    # iteratively remove trailing commas before ] or }
    while prev != out:
        prev = out
        out = _trailing_comma_re.sub(r'\g<closer>', out)
    return out

def _extract_balanced_json_snippet(text: str):
    """
    Return the first balanced {...} or [...] substring found, or None.
    Uses a stack scan so nested braces are handled correctly.
    """
    starts = [m.start() for m in re.finditer(r'[\{\[]', text)]
    for start in starts:
        stack = []
        for i in range(start, len(text)):
            ch = text[i]
            if ch in '{[':
                stack.append(ch)
            elif ch in '}]':
                if not stack:
                    break
                top = stack.pop()
                if (top == '{' and ch != '}') or (top == '[' and ch != ']'):
                    # mismatched
                    break
                if not stack:
                    return text[start:i+1]
    return None

def robust_parse_json(text: str, schema: dict = None, logger=logging.getLogger(__name__)):
    """
    Try progressively more robust strategies to parse JSON from noisy LLM output.
    Returns parsed Python object or raises ValueError/JSONDecodeError.
    """
    raw = text
    # quick sanity normalize using existing sanitizer (keeps our earlier escaping logic)
    try_text = sanitize_for_json_parse(text)

    # small helper: replace certain unquoted tokens (inf/NaN/etc.) outside of quoted strings
    def _replace_unquoted_special_numbers(s: str) -> str:
        # tokens to quote when unquoted
        toks = ["-Infinity", "Infinity", "-inf", "inf", "NaN", "nan"]
        # We'll walk the string and only perform replacements outside of string literals.
        out = []
        i = 0
        in_str = False
        esc = False
        while i < len(s):
            ch = s[i]
            if in_str:
                out.append(ch)
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                i += 1
                continue
            else:
                if ch == '"':
                    in_str = True
                    out.append(ch)
                    i += 1
                    continue
                # try to match any token here
                matched = None
                for tok in toks:
                    if s.startswith(tok, i):
                        # ensure token boundaries (basic)
                        prev_ok = (i == 0) or (not re.match(r'[A-Za-z0-9_+\-]', s[i-1]))
                        j = i + len(tok)
                        next_ok = (j == len(s)) or (not re.match(r'[A-Za-z0-9_+\-]', s[j]))
                        if prev_ok and next_ok:
                            matched = tok
                            break
                if matched:
                    # wrap with quotes so JSON parser treats it as string
                    out.append('"' + matched + '"')
                    i += len(matched)
                    continue
                else:
                    out.append(ch)
                    i += 1
                    continue
        return "".join(out)

    # 1) fenced ```json``` block first (most reliable)
    fence = re.search(r'```(?:json)?\s*(.*?)\s*```', try_text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        candidate = fence.group(1).strip()
        try:
            parsed = json.loads(candidate)
            if schema:
                validate(instance=parsed, schema=schema)
            return parsed
        except Exception:
            # fall through to other strategies using candidate as base
            try_text = candidate

    # 2) direct json.loads
    try:
        parsed = json.loads(try_text)
        if schema:
            validate(instance=parsed, schema=schema)
        return parsed
    except Exception:
        pass

    # 3) JSONDecoder.raw_decode to find first valid JSON value
    try:
        decoder = json.JSONDecoder()
        obj, idx = decoder.raw_decode(try_text)
        if isinstance(obj, (dict, list)):
            if schema:
                validate(instance=obj, schema=schema)
            return obj
    except Exception:
        pass

    # 4) balanced-brace snippet
    snippet = _extract_balanced_json_snippet(try_text)
    if snippet:
        try:
            parsed = json.loads(snippet)
            if schema:
                validate(instance=parsed, schema=schema)
            return parsed
        except Exception:
            # attempt conservative repairs below on snippet
            try_text = snippet

    # 5) Conservative repairs:
    #  - normalize unicode
    #  - escape control chars in string literals (we already have helper)
    #  - escape lone backslashes
    #  - remove trailing commas
    s = _normalize_unicode(try_text)
    s = _remove_c0_controls(s)   # remove embedded C0 controls
    s = _escape_control_chars_in_strings(s)
    s = _escape_lone_backslashes(s)
    s = _remove_trailing_commas(s)

    # 5.a) NEW: replace unquoted special numeric tokens (inf, NaN, Infinity) with strings
    try:
        s = _replace_unquoted_special_numbers(s)
    except Exception:
        # conservative: if our replacer fails for some reason, continue without it
        logger.debug("Special-number replacer failed; continuing without it.", exc_info=True)

    # 5.b) try json5 if available (accepts single quotes/trailing commas)
    if json5 is not None:
        try:
            parsed = json5.loads(s)
            if schema:
                validate(instance=parsed, schema=schema)
            return parsed
        except Exception:
            pass

    # 5.c) extra final pass: make sure no invalid backslash escapes remain
    # Convert any '\' not followed by a valid escape char into '\\'
    try:
        s = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', s)
    except Exception:
        # if regex fails for unusual reason, ignore and proceed
        logger.debug("Final backslash-escape regex failed; continuing.", exc_info=True)

    # try strict json.loads on repaired string
    try:
        parsed = json.loads(s)
        if schema:
            validate(instance=parsed, schema=schema)
        return parsed
    except Exception:
        pass

    # 6) LAST RESORT: conservative single-quote -> double-quote for string literals (heuristic)
    try:
        # only replace simple single-quoted strings that are not multi-line
        sq_re = re.compile(r"(?P<pre>[:\s,\{\[])\s*'(?P<body>[^'\n\r]*)'\s*(?P<post>[:\s,\}\]\,])")
        candidate_sq = sq_re.sub(lambda m: f'{m.group("pre")}"{m.group("body").replace("\"","\\\"")}"{m.group("post")}', " " + s + " ")
        candidate_sq = _remove_trailing_commas(candidate_sq)
        parsed = json.loads(candidate_sq)
        if schema:
            validate(instance=parsed, schema=schema)
        return parsed
    except Exception:
        pass

    # If we get here, we failed. Raise with helpful debugging info.
    raise ValueError({
        "message": "robust_parse_json failed",
        "raw_head": raw[:2000],
        "attempt_head": s[:2000] if 's' in locals() else try_text[:2000]
    })




def google_custom_search(query, max_results=MAX_RESULTS):
    """Use Google Custom Search JSON API. Returns list of URLs."""
    if not GOOGLE_API_KEY or not GOOGLE_CX:
        logging.info("Google API key / CX missing; skipping Google Custom Search.")
        return []
    params = {
        "key": GOOGLE_API_KEY,
        "cx": GOOGLE_CX,
        "q": query,
        "num": max_results
    }
    url = "https://www.googleapis.com/customsearch/v1?" + urlencode(params)
    try:
        r = session.get(url, timeout=DEFAULT_TIMEOUT)
        r.raise_for_status()
        data = r.json()
        items = data.get("items", [])
        results = []
        for it in items:
            link = it.get("link")
            if link:
                results.append(link)
        logging.info("Google Custom Search returned %d results.", len(results))
        return results[:max_results]
    except Exception as e:
        logging.warning("Google Custom Search failed: %s", e)
        return []


def duckduckgo_html_search(query, max_results=MAX_RESULTS):
    """Lightweight DuckDuckGo HTML search fallback (scrapes)."""
    results = []
    try:
        dd_url = "https://html.duckduckgo.com/html/"
        r = session.post(dd_url, data={"q": query}, timeout=DEFAULT_TIMEOUT)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for a in soup.select("a.result__a, a[data-testid='result-title-a']"):
            href = a.get("href")
            if href:
                results.append(href)
                if len(results) >= max_results:
                    break
    except Exception as e:
        logging.debug("DuckDuckGo fallback failed: %s", e)
    # de-duplicate
    uniq = []
    for u in results:
        if u not in uniq:
            uniq.append(u)
        if len(uniq) >= max_results:
            break
    logging.info("DuckDuckGo returned %d results.", len(uniq))
    return uniq[:max_results]


def fetch_page(url):
    """Fetch a page and return response text or None."""
    try:
        r = session.get(url, timeout=DEFAULT_TIMEOUT)
        r.raise_for_status()
        time.sleep(SLEEP_BETWEEN_REQUESTS)
        return r.text
    except Exception as e:
        logging.warning("Failed to fetch %s : %s", url, e)
        return None


def extract_text(html, url=None):
    """Extract readable main text from HTML. Prefer readability library if available."""
    if not html:
        return ""
    try:
        if HAVE_READABILITY:
            doc = Document(html)
            content_html = doc.summary()
            soup = BeautifulSoup(content_html, "html.parser")
            text = soup.get_text(separator="\n")
            return text.strip()
    except Exception:
        pass
    # fallback: basic cleanup
    soup = BeautifulSoup(html, "html.parser")
    for s in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
        s.decompose()
    text = soup.get_text(separator="\n")
    # collapse whitespace lines
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    full_text = "\n".join(lines)
    return full_text


def aggregate_pages(urls):
    """Fetch and extract full text from each page; return aggregated content and list of source dicts."""
    aggregated = []
    sources = []
    for url in urls:
        logging.info("Fetching: %s", url)
        html = fetch_page(url)
        text = extract_text(html, url=url)
        if not text:
            continue
        snippet = text.strip()
        if snippet:
            aggregated.append(f"SOURCE_URL: {url}\n\n{snippet}")
            sources.append({"url": url, "excerpt": snippet})
    agg_text = "\n\n----\n\n".join(aggregated)
    return agg_text, sources


def call_llm_summarize(text, topic, max_tokens=1200, temperature=0.0):
    """
    Use the same endpoint to ask the model for a short faithful condensation
    (not an explanatory summary) so that the final compile step uses fewer tokens.
    This uses a short, strict prompt.
    """
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set in environment.")

    system = "You are a strict compressor. Produce a faithful condensation of the input preserving key factual content and code blocks. DO NOT add new facts."
    user = f"Topic: {topic}\n\nInput (raw):\n{text}\n\nReturn a compact version (keep code blocks and LaTeX verbatim)."

    payload = {
        "model": os.getenv("SUMMARIZE_MODEL", MODEL),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}

    # Retry/backoff for rate limits or transient errors
    attempt = 0
    backoff = 1.0
    while attempt < RETRY:
        attempt += 1
        try:
            r = session.post(ENDPOINT, json=payload, headers=headers, timeout=DEFAULT_TIMEOUT)
        except Exception as e:
            logging.warning("Summarize connection failed: %s (attempt %s/%s)", e, attempt, RETRY)
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)
            continue
        if r.status_code == 200:
            try:
                data = r.json()
                content = None
                if "choices" in data and data["choices"]:
                    content = data["choices"][0].get("message", {}).get("content") or data["choices"][0].get("text")
                if not content:
                    logging.warning("Summarize returned empty; retrying...")
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 60)
                    continue
                return content.strip()
            except Exception as e:
                logging.warning("Summarize parse failed: %s; raw: %s", e, r.text)
                return text[:MAX_AGG_CHARS]
        elif r.status_code == 429:
            wait = _parse_retry_seconds(r) or backoff
            logging.warning("Rate limited on summarize (429); retrying after %.1fs", wait)
            time.sleep(wait)
            backoff = min(backoff * 2, 60)
            continue
        else:
            logging.warning("Summarize call returned %s; aborting.", r.status_code)
            break
    # fallback
    return text[:MAX_AGG_CHARS]

def call_llm_compile_script(aggregated_text, topic, max_tokens=3000, temperature=0.0):
    """
    Improved wrapper with stronger fallbacks for noisy LLM responses:
    - tries robust_parse_json first (strict)
    - if that fails, tries balanced-snippet extraction
    - if that fails, uses regex heuristics to extract title/base64/references
    - attempts to decode the longest base64-like token found; if decoding fails,
      falls back to using a cleaned plaintext extraction as the markdown body.
    Returns a dict with keys: title, teaching_script_md, references
    (or raises RuntimeError after exhausting retries).
    """
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set in environment.")

    fallback_model = os.getenv("FALLBACK_MODEL")
    model_choices = [os.getenv("MODEL", MODEL)]
    if fallback_model:
        model_choices.append(fallback_model)

    if len(aggregated_text) > MAX_AGG_CHARS:
        logging.info(
            "Aggregated text %d chars > MAX_AGG_CHARS (%d). Pre-summarizing...",
            len(aggregated_text),
            MAX_AGG_CHARS,
        )
        try:
            aggregated_text = call_llm_summarize(aggregated_text, topic, max_tokens=1200)
        except Exception:
            aggregated_text = aggregated_text[:MAX_AGG_CHARS]

    system_prompt = (
        "You are an expert teacher and curriculum designer. YOU MUST OUTPUT ONLY ONE OF TWO THINGS (nothing else):\n"
        "1) A single valid JSON object (no surrounding text) EXACTLY matching the schema below, OR\n"
        "2) The single token RETRY_JSON (uppercase, no quotes) if you cannot produce valid JSON that matches the schema.\n\n"
        "SCHEMA (exact keys required):\n"
        "{\n"
        "  \"title\": string,\n"
        "  \"teaching_script_md_b64\": string,\n"
        "  \"references\": [string, ...]\n"
        "}\n\n"
        "STRICT FORMATTING RULES (MUST FOLLOW):\n"
        "- Output exactly the JSON object and nothing else (no explanations, no notes, no metadata).\n"
        "- You may optionally put the JSON inside a single ```json code fence and nothing else.\n"
        "- All string values must be double-quoted.\n"
        "- teaching_script_md_b64 MUST be a base64 string (ASCII chars only).\n"
        "- If you cannot produce valid JSON that obeys these rules, output exactly RETRY_JSON (uppercase).\n\n"
    )

    user_prompt = f"Topic: {topic}\n\nUse the following page contents as source material. Synthesize a teaching script as requested above.\n\n{aggregated_text}"

    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}

    max_attempts = 5
    base_backoff = 1.0

    parse_schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "teaching_script_md_b64": {"type": "string"},
            "references": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["title", "teaching_script_md_b64", "references"],
    }

    output_schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "teaching_script_md": {"type": "string"},
            "references": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["title", "teaching_script_md", "references"],
    }

    def _find_longest_b64_like(s: str):
        # find long base64-like runs (>= 64 chars) and return the longest
        cand = re.findall(r"[A-Za-z0-9+/=]{64,}", s)
        if not cand:
            # try shorter threshold
            cand = re.findall(r"[A-Za-z0-9+/=]{48,}", s)
        if not cand:
            return None
        return max(cand, key=len)

    def _clean_b64_token(tok: str):
        # remove whitespace and non-base64 chars
        return re.sub(r"[^A-Za-z0-9+/=]", "", tok or "")

    for model in model_choices:
        attempt = 0
        max_tokens_mod = int(max_tokens)
        if model != os.getenv("MODEL", MODEL):
            max_tokens_mod = max(800, int(max_tokens / 2))
        backoff = base_backoff

        while attempt < max_attempts:
            attempt += 1
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens_mod,
            }

            try:
                r = session.post(ENDPOINT, json=payload, headers=headers, timeout=DEFAULT_TIMEOUT)
            except Exception as e:
                logging.warning("LLM connection error: %s (attempt %s/%s)", e, attempt, max_attempts)
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue

            if r.status_code == 429:
                wait = _parse_retry_seconds(r) or backoff
                logging.warning("Rate limited on compile (429); retrying after %.1fs", wait)
                time.sleep(wait)
                backoff = min(backoff * 2, 60)
                continue

            if r.status_code != 200:
                logging.warning("Compile call returned %s; aborting attempt.", r.status_code)
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue

            # Try to extract assistant content
            try:
                resp = r.json()
            except Exception:
                resp = None

            if isinstance(resp, dict):
                if "choices" in resp and resp["choices"]:
                    content = resp["choices"][0].get("message", {}).get("content") or resp["choices"][0].get("text") or ""
                else:
                    content = resp.get("content") or resp.get("output") or json.dumps(resp)
            else:
                # fallback to raw text
                content = r.text or ""

            text = (content or "").strip()
            logging.debug("LLM compile reply preview (first 2000 chars): %s", text[:2000])

            if text.upper() == "RETRY_JSON":
                logging.warning("Assistant returned RETRY_JSON; retrying (attempt %s/%s)", attempt, max_attempts)
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue

            # remove surrounding fences if present
            if text.startswith("```"):
                lines = text.splitlines()
                lines = lines[1:]
                if lines and lines[-1].strip().startswith("```"):
                    lines = lines[:-1]
                text = "\n".join(lines).strip()

            parsed = None

            # 1) Strict robust JSON parse using parse_schema
            try:
                parsed = robust_parse_json(text, schema=parse_schema)
                logging.debug("robust_parse_json succeeded.")
            except Exception as e_parse:
                logging.debug("robust_parse_json failed: %s", e_parse)

            # 2) Try balanced-snippet extraction + json.loads
            if parsed is None:
                try_text = sanitize_for_json_parse(text)
                snippet = _extract_balanced_json_snippet(try_text)
                if snippet:
                    try:
                        candidate = json.loads(snippet)
                        # if candidate looks like parse_schema, accept
                        if isinstance(candidate, dict) and all(k in candidate for k in ("title", "teaching_script_md_b64")):
                            parsed = candidate
                            logging.debug("Extracted JSON snippet via balanced-snippet.")
                    except Exception as e_snip:
                        logging.debug("Balanced snippet json.loads failed: %s", e_snip)

            # 3) Heuristic extraction (regex) fallback
            if parsed is None:
                logging.debug("Attempting regex heuristics to extract fields from noisy response.")
                title_m = re.search(r'"title"\s*:\s*"([^"]{1,2000})"', text)
                title = title_m.group(1).strip() if title_m else None

                # find longest base64-like token in the whole text
                b64_tok = _find_longest_b64_like(text)
                if not b64_tok:
                    # also try to find base64 token that might be inside a quoted value with escapes
                    m = re.search(r'"teaching_script_md_b64"\s*:\s*"(.*?)"', text, flags=re.DOTALL)
                    if m:
                        candidate_raw = m.group(1)
                        # remove common LLM-introduced escapes/newlines and pick longest run
                        b64_tok = _find_longest_b64_like(candidate_raw) or candidate_raw

                # references: find http(s) URLs
                refs = re.findall(r'https?://[^\s"\'<>)]+', text)
                # dedupe and keep order
                seen = set()
                refs_filtered = []
                for u in refs:
                    if u not in seen:
                        seen.add(u)
                        refs_filtered.append(u)

                if title or b64_tok or refs_filtered:
                    parsed = {
                        "title": title or topic,
                        "teaching_script_md_b64": b64_tok or "",
                        "references": refs_filtered or [],
                    }
                    logging.debug("Heuristic parsed object created: title found=%s, b64_found=%s, refs=%d",
                                  bool(title), bool(b64_tok), len(refs_filtered))

            if parsed is None:
                logging.error("No JSON snippet found in compile content; raw text head: %s", text[:1000])
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue

            # Now attempt to decode teaching_script_md_b64 into teaching_script_md
            if "teaching_script_md_b64" in parsed:
                raw_b64 = parsed.get("teaching_script_md_b64") or ""
                decoded_text = None

                if raw_b64:
                    # try a few decoding strategies
                    attempts_b64 = []
                    # 1) clean token and decode
                    cleaned = _clean_b64_token(raw_b64)
                    attempts_b64.append(cleaned)
                    # 2) if raw_b64 contains multiple long tokens, try to decode the longest chunk
                    tokens = re.findall(r"[A-Za-z0-9+/=]{48,}", raw_b64)
                    if tokens:
                        attempts_b64.extend(tokens)
                    # 3) also search the whole 'text' for the longest b64
                    global_longest = _find_longest_b64_like(text)
                    if global_longest:
                        attempts_b64.append(_clean_b64_token(global_longest))

                    for cand in attempts_b64:
                        if not cand:
                            continue
                        try:
                            md_bytes = base64.b64decode(cand)
                            decoded_text = md_bytes.decode("utf-8")
                            logging.debug("Successfully base64-decoded teaching_script_md_b64 (len=%d).", len(decoded_text))
                            break
                        except Exception as e_b64:
                            logging.debug("base64 decode attempt failed (%s): %s", cand[:64], e_b64)
                            continue

                if not decoded_text:
                    # Final fallback: if there's no decodable b64, try to extract a markdown-like block
                    # Try fenced code block with markdown between triple backticks
                    md_from_fence = None
                    fence_match = re.search(r"```(?:md|markdown)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
                    if fence_match:
                        md_from_fence = fence_match.group(1).strip()
                    else:
                        # Try to extract the largest contiguous plain-text section (strip JSON-like keys)
                        # Remove the opening JSON object part if present, keep remainder
                        # Fallback to using the entire assistant text as markdown
                        md_from_fence = text

                    if md_from_fence:
                        decoded_text = md_from_fence

                parsed["teaching_script_md"] = decoded_text or ""
                # remove b64 field if present to avoid confusion downstream
                parsed.pop("teaching_script_md_b64", None)
            else:
                logging.warning("Parsed response missing 'teaching_script_md_b64' key; skipping.")
                parsed["teaching_script_md"] = ""

            # Ensure references is a list
            if not isinstance(parsed.get("references"), list):
                parsed["references"] = parsed.get("references") or []

            # Final validation: try to validate against output_schema
            try:
                validate(instance=parsed, schema=output_schema)
            except ValidationError as ve:
                logging.warning("Decoded output failed validation: %s. Parsed keys: %s", ve, list(parsed.keys()))
                # If validation fails but we have useful content, return it anyway as a last-ditch result
                # (This reduces hard failures when LLM is noisy.)
                # Only accept this if at least teaching_script_md is non-empty.
                if parsed.get("teaching_script_md"):
                    logging.info("Returning partially-validated parsed result (teaching_script_md present).")
                    return parsed
                logging.debug("Will retry after backoff; attempt=%s", attempt)
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue

            # success
            return parsed

        logging.info("Exhausted attempts for model %s; trying next if available.", model)

    # final failure
    raise RuntimeError("LLM compile script failed after all retries.")


# New: LLM call to clean raw aggregated text
# ---- Replace the existing call_llm_clean_text with this version ----
def call_llm_clean_text(raw_text, topic, max_tokens=4000, temperature=0.0):
    """Send raw aggregated content to LLM to clean and return **plain text only** (no JSON).
       If the model returns nothing or something clearly wrong, fall back to local_clean_text.
    """
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set in environment.")

    system_prompt = (
        "You are a strict text cleaning assistant. DO NOT SUMMARIZE OR REMOVE SUBSTANTIVE CONTENT. "
        "Only perform the following: remove HTML artifacts, duplicate navigation headers/footers, "
        "boilerplate like 'Continue reading', obvious tracking/ad labels, and inline noise. Preserve original "
        "meaning, order, code blocks and LaTeX verbatim. RETURN THE CLEANED TEXT ONLY — plain text, no JSON, "
        "no explanations, no headings, no extra commentary. If the input is too long, return the portion you can, "
        "but do not summarize."
    )
    user_prompt = f"Topic: {topic}\n\nRaw content:\n{raw_text}"

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}

    attempt = 0
    backoff = 1.0
    while attempt < RETRY:
        attempt += 1
        try:
            r = session.post(ENDPOINT, json=payload, headers=headers, timeout=DEFAULT_TIMEOUT)
        except Exception as e:
            logging.warning("LLM cleaning connection failed: %s (attempt %s/%s)", e, attempt, RETRY)
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)
            continue

        if r.status_code != 200:
            logging.warning("LLM cleaning returned status %s; retry %s/%s. Body preview: %s",
                            r.status_code, attempt, RETRY, (r.text[:500] if r.text else "<empty>"))
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)
            continue

        # Try to extract plain text response (OpenAI/GROQ style)
        try:
            data = r.json()
            if "choices" in data and data["choices"]:
                content = data["choices"][0].get("message", {}).get("content") or data["choices"][0].get("text")
            else:
                # fallback: some APIs place text differently
                content = data.get("content") or data.get("output") or json.dumps(data)
        except Exception:
            content = r.text

        if not content:
            logging.warning("LLM cleaning returned empty content; retrying...")
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)
            continue

        content = content.strip()

        # If the model accidentally returned JSON-like structure, try to extract largest string value.
        # But prefer to return content as-is (plain text).
        if content.startswith("{") or content.startswith("["):
            try:
                parsed = json.loads(content)
                # collect all string leaves and pick the longest (best-effort)
                def collect_strings(obj):
                    strings = []
                    if isinstance(obj, str):
                        strings.append(obj)
                    elif isinstance(obj, dict):
                        for v in obj.values():
                            strings.extend(collect_strings(v))
                    elif isinstance(obj, list):
                        for v in obj:
                            strings.extend(collect_strings(v))
                    return strings
                leaves = collect_strings(parsed)
                if leaves:
                    longest = max(leaves, key=len)
                    longest = longest.strip()
                    if longest:
                        return longest
                # fallback to raw text
            except Exception:
                # not valid JSON or parsing failed -> continue to return raw text
                pass

        # Return the cleaned plain-text result
        return content

    # final fallback
    raise RuntimeError("LLM cleaning failed after retries.")

# New: LLM call to dedupe repetitive content in teaching script
def call_llm_dedupe_script(raw_md, topic, max_tokens=2000, temperature=0.0):
    """Use LLM to remove repetitive or redundant content from the final teaching script markdown."""
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set in environment.")
    system_prompt = (
        "You are an expert content editor. Remove repetitive or redundant sentences and sections from the teaching script, "
        "preserving formatting, headings, code blocks, and references. Do not summarize or add new content; only dedupe redundancies. "
        "Return the cleaned markdown only."
    )
    user_prompt = f"Topic: {topic}\n\nFinal teaching script markdown:\n{raw_md}"
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    r = session.post(ENDPOINT, json=payload, headers=headers, timeout=DEFAULT_TIMEOUT)
    r.raise_for_status()
    data = r.json()
    if "choices" in data and data["choices"]:
        return data["choices"][0].get("message", {}).get("content") or data["choices"][0].get("text", "").strip()
    return r.text.strip()






# New: local text cleaner to pre-clean before LLM
def local_clean_text(text):
    """Perform local cleanup: collapse blank lines, strip whitespace, dedupe lines."""
    # collapse multiple blank lines
    cleaned = re.sub(r"\n\s*\n+", "\n\n", text)
    # strip each line and remove duplicates
    seen = set()
    out = []
    for line in cleaned.splitlines():
        line_stripped = line.strip()
        if not line_stripped:
            continue
        if line_stripped in seen:
            continue
        seen.add(line_stripped)
        out.append(line_stripped)
    return "\n".join(out)


def chunk_text(text, max_chars=7000):
    """Split text into chunks of ~max_chars at paragraph boundaries."""
    paras = text.split("\n\n")
    chunks = []
    current = ""
    for p in paras:
        segment = p.strip()
        if not segment:
            continue
        # if single paragraph longer than max_chars, split it further by sentences
        if len(segment) > max_chars:
            # naive sentence split to avoid huge paragraphs
            sents = re.split(r'(?<=[.!?])\s+', segment)
            for s in sents:
                if len(current) + len(s) + 1 <= max_chars:
                    current += (s + " ")
                else:
                    if current.strip():
                        chunks.append(current.strip())
                    current = s + " "
            current = current.strip() + "\n\n"
            continue

        if len(current) + len(segment) + 2 <= max_chars:
            current += segment + "\n\n"
        else:
            if current:
                chunks.append(current.strip())
            current = segment + "\n\n"
    if current.strip():
        chunks.append(current.strip())
    return chunks

def write_outputs(topic, result_json):
    """Write markdown and docx files."""
    safe_topic = "".join(c if c.isalnum() or c in " _-" else "_" for c in topic)[:120].strip()
    md_name = f"{safe_topic}_teaching_script.md"
    docx_name = f"{safe_topic}_teaching_script.docx"

    # If LLM returned raw (non-json) content, write that
    if "raw" in result_json:
        content_md = result_json["raw"]
        title = topic
        references = []
    else:
        title = result_json.get("title") or topic
        content_md = result_json.get("teaching_script_md") or ""
        references = result_json.get("references") or []

    # write md
    with open(md_name, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")
        f.write(content_md)
        f.write("\n\n")
        if references:
            f.write("## References\n")
            for r in references:
                f.write(f"- {r}\n")

    logging.info("Wrote Markdown to %s", md_name)

    # write docx (simple: raw markdown lines as paragraphs)
    if HAVE_DOCX:
        doc = DocxDocument()
        doc.add_heading(title, level=1)
        # write as preformatted block to preserve LaTeX and markdown semantics
        for line in content_md.splitlines():
            if line.strip() == "":
                doc.add_paragraph("")  # blank line
            else:
                # keep long lines wrapped by docx
                doc.add_paragraph(line)
        if references:
            doc.add_heading("References", level=2)
            for r in references:
                doc.add_paragraph(r)
        doc.save(docx_name)
        logging.info("Wrote docx to %s", docx_name)
    else:
        logging.info("python-docx not installed; skipped docx output. Install with: pip install python-docx")

    return {"md": md_name, "docx": docx_name if HAVE_DOCX else None}

# New function to post-clean final teaching script
def post_clean_final_script(md_path, topic):
    """Clean final teaching script for repetitive content via LLM and overwrite markdown file."""
    try:
        with open(md_path, 'r', encoding='utf-8') as f:
            content = f.read()
        logging.info("Deduplicating final teaching script via LLM")
        cleaned = call_llm_dedupe_script(content, topic)
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write(cleaned)
        print("Cleaned final teaching script file:", md_path)
    except Exception as e:
        logging.error("Post-clean final teaching script failed: %s", e)


def main():
    print("Tutor script generator. Enter the topic you want to teach:")
    topic = input("> ").strip()
    if not topic:
        print("No topic provided. Exiting.")
        return

    # 1) search
    urls = []
    # try google API search first
    urls = google_custom_search(topic, max_results=MAX_RESULTS)
    if len(urls) < MAX_RESULTS:
        # fill with DuckDuckGo fallback
        dd = duckduckgo_html_search(topic, max_results=MAX_RESULTS)
        for u in dd:
            if u not in urls:
                urls.append(u)
            if len(urls) >= MAX_RESULTS:
                break

    urls = urls[:MAX_RESULTS]
    if not urls:
        print("No search results found. Exiting.")
        return

    # 2) fetch and aggregate pages
    agg_text, sources = aggregate_pages(urls)
    # write raw fetched data to a separate Markdown file
    safe_topic = "".join(c if c.isalnum() or c in " _-" else "_" for c in topic)[:120].strip()
    raw_md_name = f"{safe_topic}_raw_fetched.md"
    with open(raw_md_name, "w", encoding="utf-8") as f:
        f.write(f"# Raw fetched content for topic: {topic}\n\n")
        f.write(agg_text)
    print("Raw fetched Markdown file:", raw_md_name)

    # Now locally clean before LLM
    local_cleaned = local_clean_text(agg_text)
    local_md = f"{safe_topic}_local_cleaned.md"
    with open(local_md, 'w', encoding='utf-8') as f:
        f.write(f"# Locally cleaned content for topic: {topic}\n\n")
        f.write(local_cleaned)
    print("Locally cleaned Markdown file:", local_md)

    
    # 3) clean locally cleaned text in parts via LLM (collect all cleaned text into ONE file, plain text)
    parts = chunk_text(local_cleaned)
    cleaned_parts = []

    # prepare single output file for LLM-cleaned aggregate (overwrite any existing)
    llm_cleaned_md = f"{safe_topic}_llm_cleaned.md"
    with open(llm_cleaned_md, 'w', encoding='utf-8') as agg_f:
        agg_f.write(f"# LLM-cleaned aggregated content for topic: {topic}\n\n")

        for idx, part in enumerate(parts, start=1):
            try:
                logging.info(f"Cleaning part {idx}/{len(parts)} with LLM. input_chars={len(part)}")
                cleaned_part = call_llm_clean_text(part, f"{topic} (part {idx}/{len(parts)})")
                # safety fallback: if model returned nothing or suspiciously short, use local cleaner
                if not cleaned_part or len(cleaned_part) < len(part) * 0.7:
                    logging.warning(
                        "LLM returned empty or much shorter output for part %s; falling back to local_clean_text()", idx
                    )
                    cleaned_part = local_clean_text(part)
            except Exception as e:
                logging.error(f"LLM cleaning failed on part {idx}: {e}. Falling back to local_clean_text()", exc_info=True)
                cleaned_part = local_clean_text(part)

            cleaned_part = cleaned_part.strip()
            logging.info("Cleaned part %s lengths: input=%s output=%s", idx, len(part), len(cleaned_part))
            # respect delay between LLM cleaning calls
            time.sleep(SLEEP_BETWEEN_REQUESTS)

            # append cleaned plain text directly to the single file (no JSON, no part headers)
            agg_f.write(cleaned_part)
            agg_f.write("\n\n")  # separator between parts

            # also keep in memory to pass to synthesis step
            cleaned_parts.append(cleaned_part)

    logging.info("Wrote aggregated LLM-cleaned content to %s", llm_cleaned_md)
    print("LLM-cleaned aggregated Markdown file:", llm_cleaned_md)

    # Deduplicate cleaned_parts semantically to remove near-duplicate chunks
    model_dedup = SentenceTransformer(os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2'))
    embs = model_dedup.encode(cleaned_parts, show_progress_bar=False)
    embs = np.array(embs)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs = embs / np.clip(norms, 1e-10, None)
    dedup_parts = []
    dedup_embs = []
    dup_threshold = float(os.getenv('DUP_THRESHOLD', '0.9'))
    for idx, emb in enumerate(embs):
        if not dedup_embs:
            dedup_parts.append(cleaned_parts[idx])
            dedup_embs.append(emb)
        else:
            sims = np.dot(dedup_embs, emb)
            if np.max(sims) < dup_threshold:
                dedup_parts.append(cleaned_parts[idx])
                dedup_embs.append(emb)
    cleaned_parts = dedup_parts
    # assemble all cleaned parts into one string for the synthesis step
    cleaned_text = "\n\n".join(cleaned_parts)

    # NEW: write the concatenated LLM-cleaned text into one single file (no part1/part2)
    llm_cleaned_md = f"{safe_topic}_llm_cleaned.md"
    with open(llm_cleaned_md, 'w', encoding='utf-8') as f:
        f.write(f"# LLM-cleaned aggregated content for topic: {topic}\n\n")
        f.write(cleaned_text)
    logging.info("Wrote aggregated LLM-cleaned content to %s", llm_cleaned_md)
    print("LLM-cleaned aggregated Markdown file:", llm_cleaned_md)

    def call_llm_plaintext(prompt, max_tokens=1500, temperature=0.0, model=None):
        """Simple helper to call LLM and return raw text content (best-effort)."""
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is not set in environment.")
        model = model or os.getenv("SYNTH_MODEL", MODEL)
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant who returns plain text output."},
                {"role": "user", "content": prompt}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
        attempt = 0
        backoff = 1.0
        while attempt < RETRY:
            attempt += 1
            try:
                r = session.post(ENDPOINT, json=payload, headers=headers, timeout=DEFAULT_TIMEOUT)
            except Exception as e:
                logging.warning("LLM plaintext call failed: %s (attempt %s/%s)", e, attempt, RETRY)
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue
            if r.status_code == 200:
                try:
                    data = r.json()
                    content = None
                    if "choices" in data and data["choices"]:
                        content = data["choices"][0].get("message", {}).get("content") or data["choices"][0].get("text")
                    else:
                        content = data.get("content") or data.get("output") or r.text
                except Exception:
                    content = r.text
                if content:
                    return content.strip()
                else:
                    logging.warning("Empty content from LLM plaintext call; retrying...")
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 60)
                    continue
            elif r.status_code == 429:
                wait = _parse_retry_seconds(r) or backoff
                logging.warning("Rate limited (429); retrying after %.1fs", wait)
                time.sleep(wait)
                backoff = min(backoff * 2, 60)
                continue
            else:
                logging.warning("LLM plaintext call returned %s; body preview: %s", r.status_code, (r.text[:400] if r.text else "<empty>"))
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue
        raise RuntimeError("LLM plaintext call failed after retries.")

    def select_context_for_section(section_title, cleaned_parts, max_chars=7000, similarity_threshold=0.3, top_k=5):
        """Semantic retrieval context selector using embeddings and FAISS."""
        # Build FAISS index on first call
        if not hasattr(select_context_for_section, "faiss_index"):
            # Initialize embedding model and index
            select_context_for_section.model = SentenceTransformer(os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2'))
            # Compute embeddings for all parts
            embeddings = select_context_for_section.model.encode(cleaned_parts, show_progress_bar=False)
            embeddings = np.array(embeddings)
            # Normalize for cosine similarity
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / np.clip(norms, 1e-10, None)
            # Create FAISS index
            dim = embeddings.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(embeddings)
            select_context_for_section.faiss_index = index
        # Embed the section title
        query_emb = select_context_for_section.model.encode([section_title], show_progress_bar=False)
        query_emb = np.array(query_emb)
        query_emb = query_emb / np.linalg.norm(query_emb, axis=1, keepdims=True)
        # Retrieve top-k most similar parts
        D, I = select_context_for_section.faiss_index.search(query_emb, top_k)
        assembled = ""
        for idx, score in zip(I[0], D[0]):
            if score < similarity_threshold:
                continue
            part = cleaned_parts[idx].strip()
            if len(assembled) + len(part) + 200 >= max_chars:
                break
            assembled += part + "\n\n"
        # Fallback to substring-based if no semantic matches
        if not assembled:
            title_tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9\-_]+", section_title) if len(t) > 2]
            scored = []
            for idx, p in enumerate(cleaned_parts):
                text_lower = p.lower()
                score = sum(1 for tk in title_tokens if tk in text_lower)
                if section_title.lower() in text_lower:
                    score += 2
                if score > 0:
                    scored.append((score, len(p), idx))
            scored.sort(key=lambda x: (-x[0], x[1]))
            for _, _, idx in scored:
                part = cleaned_parts[idx].strip()
                if len(assembled) + len(part) + 200 >= max_chars:
                    break
                assembled += part + "\n\n"
        return assembled.strip()

    # Ask the model for a detailed outline using a manageable context slice
    logging.info("Requesting detailed outline from LLM")
    outline_prompt = (
        "Produce a detailed, multi-level teaching outline for the topic below. "
        "Include section titles and brief 1-2 sentence descriptions for each section. "
        "Format as a numbered outline (1., 1.1, 1.2, 2., ...). "
        "Do NOT write the full lesson; we will expand each outline item individually.\n\n"
        f"Topic: {topic}\n\n"
        "Source material (use as reference when useful; do NOT invent facts):\n"
        f"{cleaned_text[:9000]}\n\n"
        "Return only the outline (numbered)."
    )
    try:
        outline_text = call_llm_plaintext(outline_prompt, max_tokens=900, temperature=0.0)
    except Exception as e:
        logging.warning("Outline generation failed: %s; falling back to a simple default outline", e)
        outline_text = (
            "1. Overview: brief intro\n"
            "2. Problem statement and formal definition\n"
            "3. Algorithm intuition\n"
            "4. Pseudocode and implementation details\n"
            "5. Complexity analysis\n"
            "6. Examples and worked problems\n"
            "7. Variants, limitations, and related algorithms\n"
            "8. References\n"
        )

    # Parse the outline into top-level items (we will expand top-level numbered items like '1.' '2.' etc.)
    top_items = []
    for line in outline_text.splitlines():
        m = re.match(r'^\s*(\d+(\.\d+)*)\s+(.+)$', line)
        if m:
            num = m.group(1)
            title = m.group(3).strip()
            # treat only top-level (no dots) and also accept 1.1 as separate sections if desired
            if '.' not in num.strip('.') or num.count('.') == 1:
                top_items.append(title)
        else:
            # allow fallback parsing: lines that look like headers
            stripped = line.strip()
            if stripped and len(top_items) < 12 and len(stripped.split()) <= 6:
                top_items.append(stripped)

    # If parsing found nothing, fall back to a small default set
    if not top_items:
        top_items = [
            "Overview",
            "Formal problem statement",
            "Algorithm intuition",
            "Pseudocode and code examples",
            "Complexity analysis",
            "Worked examples",
            "Variants and limitations",
            "References",
        ]

    # Expand each top-level item
    logging.info("Expanding %d outline sections", len(top_items))
    section_contents = []
    for idx, sec in enumerate(top_items, start=1):
        logging.info("Expanding section %s: %s", idx, sec)
        context = select_context_for_section(sec, cleaned_parts, max_chars=7000)
        expand_prompt = (
            "You are an expert teacher. Produce a well-written Markdown section (including equations, "
            "pseudocode, and short runnable code examples where relevant) for the given section title. "
            "Use the provided source material as the factual basis — DO NOT make up facts. "
            "Keep the tone explanatory and include at least one concrete example or exercise if applicable.\n\n"
            f"Section title: {sec}\n\n"
            "Source material (only use this for factual support):\n"
            f"{context}\n\n"
            "Return the complete Markdown for this section (no extra commentary)."
        )
        try:
            section_md = call_llm_plaintext(expand_prompt, max_tokens=1400, temperature=0.0)
            # safety: if LLM returned ridiculously short text, retry once with more permissive context
            if not section_md or len(section_md) < 80:
                logging.warning("Section expansion for '%s' produced very short output; retrying with broader context.", sec)
                broader_context = "\n\n".join(cleaned_parts[:min(6, len(cleaned_parts))])
                section_md = call_llm_plaintext(expand_prompt.replace(context, broader_context), max_tokens=1600, temperature=0.0)
        except Exception as e:
            logging.error("Expansion failed for section '%s': %s", sec, e)
            section_md = f"## {sec}\n\n_Expansion failed — see source material in the references._\n"

        # Ensure the section starts with a heading we can easily assemble
        if not re.search(r'^\s*#{1,3}\s+', section_md, flags=re.MULTILINE):
            section_md = f"## {sec}\n\n" + section_md.strip()

        section_contents.append((sec, section_md.strip()))
        # polite pause between LLM calls
        time.sleep(SLEEP_BETWEEN_REQUESTS)

    # Assemble final markdown
    final_md = f"# {topic}\n\n"
    for sec, md in section_contents:
        final_md += md + "\n\n"

    # Append a short summary and references section if not present
    if not re.search(r'(^|\n)##\s+Summary', final_md, flags=re.IGNORECASE):
        # ask LLM for a short 3-5 sentence summary based on assembled content
        try:
            summary_prompt = (
                "Write a short 3-5 sentence summary of the following assembled teaching material. "
                "Do not introduce new facts; just summarize.\n\n" + final_md[:9000]
            )
            summary_text = call_llm_plaintext(summary_prompt, max_tokens=200, temperature=0.0)
            final_md += "## Summary\n\n" + summary_text.strip() + "\n\n"
        except Exception:
            pass

    # Post-process final_md to remove duplicate paragraphs semantically
    paras = [p.strip() for p in final_md.split("\n\n") if p.strip()]
    # Compute embeddings for paragraphs
    para_embs = model_dedup.encode(paras, show_progress_bar=False)
    para_embs = np.array(para_embs)
    norms = np.linalg.norm(para_embs, axis=1, keepdims=True)
    para_embs = para_embs / np.clip(norms, 1e-10, None)
    para_threshold = float(os.getenv('PARA_DUP_THRESHOLD', '0.8'))
    kept_paras = []
    kept_embs = []
    for idx, emb in enumerate(para_embs):
        if not kept_embs:
            kept_paras.append(paras[idx])
            kept_embs.append(emb)
        else:
            sims = np.dot(kept_embs, emb)
            if np.max(sims) < para_threshold:
                kept_paras.append(paras[idx])
                kept_embs.append(emb)
    final_md = "\n\n".join(kept_paras)
    # Ensure references: use LLM-provided list if any seen in cleaned_text, else use source urls
    refs = re.findall(r'https?://[^\s"\'<>)]+', cleaned_text)
    refs = list(dict.fromkeys(refs))  # dedupe preserving order
    if not refs:
        refs = [s["url"] for s in sources]

    final_md += "## References\n"
    for r in refs:
        final_md += f"- {r}\n"

    llm_result = {
        "title": topic,
        "teaching_script_md": final_md,
        "references": refs,
    }


    # 5) ensure references exist; if not, populate from sources
    if isinstance(llm_result, dict) and "references" in llm_result and llm_result.get("references"):
        # keep as is
        pass
    else:
        # add source urls to result
        urls_list = [s["url"] for s in sources]
        if isinstance(llm_result, dict):
            llm_result["references"] = urls_list
        else:
            llm_result = {"raw": str(llm_result), "references": urls_list}

    # 6) write outputs
    out = write_outputs(topic, llm_result)
    print("\nDone.")
    print("Markdown file:", out["md"])
    if out["docx"]:
        print("Docx file:", out["docx"])
    else:
        print("Docx not generated (python-docx not installed).")

    # 7) Post-clean final teaching script via standalone function
    post_clean_final_script(out["md"], topic)

if __name__ == "__main__":
    main()
