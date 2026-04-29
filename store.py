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
import math
import time
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lex_rank import LexRankSummarizer
import numpy as np
import faiss
import importlib
from dotenv import load_dotenv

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
MODEL = os.getenv("MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")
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
    Improved wrapper:
    - honors Retry-After or server message seconds
    - attempts a small number of retries with exponential backoff
    - switches to a fallback/smaller model if TPM limits persist
    - optionally pre-summarizes input to reduce token usage
    """
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set in environment.")

    # Conservative safety defaults; allow override from environment
    fallback_model = os.getenv("FALLBACK_MODEL")  # e.g. "meta-llama/llama-4-scout-7b-instruct"
    model_choices = [os.getenv("MODEL", MODEL)]
    if fallback_model:
        model_choices.append(fallback_model)

    # If aggregated_text is huge, pre-compress it so we don't request huge TPM
    if len(aggregated_text) > MAX_AGG_CHARS:
        logging.info("Aggregated text %d chars > MAX_AGG_CHARS (%d). Pre-summarizing...", len(aggregated_text), MAX_AGG_CHARS)
        try:
            aggregated_text = call_llm_summarize(aggregated_text, topic, max_tokens=1200)
        except Exception:
            aggregated_text = aggregated_text[:MAX_AGG_CHARS]

    system_prompt = (
        "You are an expert teacher and curriculum designer. "
        "Given multiple source texts and URLs, produce a complete, well-structured teaching script for students on the requested topic. "
        "Explain everything in detail so that first time reader can also understand"
        "The teaching script MUST include: title, estimated prerequisites, learning objectives, a step-by-step explanation of concepts, numbered examples/problems with solutions, "
        "important equations formatted in LaTeX (use $$...$$ for display equations and \\(...\\) or $...$ for inline where appropriate), short code examples if relevant, a short summary, and a References section listing source URLs. "
        "Use clear headings (Markdown style). Aim for clarity and correctness. When you are unsure, mark assumptions explicitly. "
        "Return valid JSON ONLY with these keys: 'title' (string), 'teaching_script_md' (string containing the full script as Markdown), 'references' (array of source URLs). "
        "Do NOT include any additional keys or explanation outside the JSON."
    )

    user_prompt = f"Topic: {topic}\n\nUse the following page contents as source material. Synthesize a teaching script as requested above.\n\n{aggregated_text}"

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    # Configurable retry/backoff
    max_attempts = 5
    base_backoff = 1.0

    # Retry/backoff + JSON schema validation
    schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "teaching_script_md": {"type": "string"},
            "references": {"type": "array", "items": {"type": "string"}}
        },
        "required": ["title", "teaching_script_md", "references"]
    }
    for model in model_choices:
        attempt = 0
        max_tokens_mod = int(max_tokens)
        if model != os.getenv("MODEL", MODEL):
            max_tokens_mod = max(800, int(max_tokens / 2))
        backoff = base_backoff
        while attempt < max_attempts:
            attempt += 1
            payload = {"model": model, "messages": [{"role":"system","content":system_prompt},{"role":"user","content":user_prompt}],"temperature":temperature,"max_tokens":max_tokens_mod}
            try:
                r = session.post(ENDPOINT, json=payload, headers=headers, timeout=DEFAULT_TIMEOUT)
            except Exception as e:
                logging.warning("LLM connection error: %s (attempt %s/%s)", e, attempt, max_attempts)
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue
            if r.status_code == 200:
                # robust extract and parse JSON response
                try:
                    resp = r.json()
                except Exception as e:
                    logging.warning("Compile response is not valid JSON wrapper: %s; raw: %s", e, r.text[:1000])
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 60)
                    continue
                # extract assistant content
                if isinstance(resp, dict):
                    if "choices" in resp and resp["choices"]:
                        content = resp["choices"][0].get("message", {}).get("content") or resp["choices"][0].get("text") or ""
                    else:
                        content = resp.get("content") or resp.get("output") or json.dumps(resp)
                else:
                    content = str(resp)
                text = content.strip()
                # drop triple-backtick fences
                if text.startswith("```"):
                    lines = text.splitlines()
                    lines = lines[1:]
                    if lines and lines[-1].strip().startswith("```"):
                        lines = lines[:-1]
                    text = "\n".join(lines).strip()
                # attempt normal JSON parse
                try:
                    parsed = json.loads(text)
                except Exception as e_inner:
                    logging.warning("JSON load failed (first attempt): %s; attempting safe escape fix.", e_inner)
                    # fix lone backslashes
                    text_fixed = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', text)
                    try:
                        parsed = json.loads(text_fixed)
                    except Exception as e_fixed:
                        logging.warning("JSON load failed after backslash-escaping: %s; trying substring extraction.", e_fixed)
                        start = text_fixed.find("{")
                        end = text_fixed.rfind("}")
                        if start != -1 and end != -1 and end > start:
                            candidate = text_fixed[start:end+1]
                            try:
                                parsed = json.loads(candidate)
                            except Exception as e_candidate:
                                logging.error("JSON load still failed on candidate substring: %s", e_candidate)
                                logging.debug("Candidate snippet: %s", candidate[:2000])
                                time.sleep(backoff)
                                backoff = min(backoff * 2, 60)
                                continue
                        else:
                            logging.error("No JSON object delimiters found in compile content; raw text head: %s", text[:1000])
                            time.sleep(backoff)
                            backoff = min(backoff * 2, 60)
                            continue
                # Attempt to ensure 'references' present: extract from Markdown if missing
                if not isinstance(parsed.get('references'), list):
                    md_content = parsed.get('teaching_script_md', '')
                    refs = []
                    in_refs = False
                    for line in md_content.splitlines():
                        if in_refs:
                            if line.strip().startswith('- '):
                                refs.append(line.strip()[2:].strip())
                            elif line.strip() == '':
                                continue
                            else:
                                break
                        elif line.strip().lower().startswith('## references'):
                            in_refs = True
                    if refs:
                        parsed['references'] = refs
                # Validate final schema
                if not isinstance(parsed.get('references'), list):
                    logging.warning("Response missing 'references'; retrying...")
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 60)
                    continue
                try:
                    validate(instance=parsed, schema=schema)
                except ValidationError as ve:
                    logging.warning("Response schema invalid: %s; parsed keys: %s", ve, list(parsed.keys()))
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 60)
                    continue
                return parsed
            elif r.status_code == 429:
                wait = _parse_retry_seconds(r) or backoff
                logging.warning("Rate limited on compile (429); retrying after %.1fs", wait)
                time.sleep(wait)
                backoff = min(backoff * 2, 60)
                continue
            else:
                logging.warning("Compile call returned %s; aborting.", r.status_code)
                break
        logging.info("Exhausted attempts for model %s; trying next if available.", model)

    # final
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

    # assemble all cleaned parts into one string for the synthesis step
    cleaned_text = "\n\n".join(cleaned_parts)

    # NEW: write the concatenated LLM-cleaned text into one single file (no part1/part2)
    llm_cleaned_md = f"{safe_topic}_llm_cleaned.md"
    with open(llm_cleaned_md, 'w', encoding='utf-8') as f:
        f.write(f"# LLM-cleaned aggregated content for topic: {topic}\n\n")
        f.write(cleaned_text)
    logging.info("Wrote aggregated LLM-cleaned content to %s", llm_cleaned_md)
    print("LLM-cleaned aggregated Markdown file:", llm_cleaned_md)

    # 4) One-shot synthesis: local summarize with Sumy, then send to LLM
    try:
        logging.info("Locally summarizing cleaned text with Sumy before LLM")
        if len(cleaned_text) > MAX_AGG_CHARS:
            # determine number of sentences proportional to allowed size
            sentence_count = max(3, int(len(cleaned_text) * 5 / MAX_AGG_CHARS))
            try:
                parser = PlaintextParser.from_string(cleaned_text, Tokenizer("english"))
                summarizer = LexRankSummarizer()
                summary_sentences = summarizer(parser.document, sentence_count)
                summary_text = "\n".join(str(s) for s in summary_sentences)
            except Exception as e:
                logging.warning("Sumy summarization failed: %s; using full cleaned text", e)
                summary_text = cleaned_text
        else:
            summary_text = cleaned_text
        logging.info("Synthesizing teaching script in one shot")
        llm_res = call_llm_compile_script(summary_text, topic)
        llm_result = {
            "title": llm_res.get("title", topic),
            "teaching_script_md": llm_res.get("teaching_script_md", llm_res.get("raw", "")),
            "references": llm_res.get("references", [])
        }
    except Exception as e:
        logging.error("One-shot synthesis failed: %s", e)
        return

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

if __name__ == "__main__":
    main()
