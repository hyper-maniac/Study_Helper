#!/usr/bin/env python3
"""
Create PPTX + CSV (Robust Text Fitting).
Implements safe text clearing, long-token splitting, and a custom
font-shrinking loop to ensure content fits without relying solely on unstable auto-size.
Updated to use Groq API.
"""

import os
import re
import csv
import logging
import time
from pptx import Presentation
from pptx.util import Pt, Inches
from pptx.enum.text import MSO_AUTO_SIZE, PP_ALIGN
from pptx.dml.color import RGBColor
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()

# ----------------- CONFIGURATION -----------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MODEL_ID = os.getenv("MODEL", "llama-3.1-8b-instant")

# Validation
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY environment variable is not set.")

client = OpenAI(
    base_url=GROQ_BASE_URL,
    api_key=GROQ_API_KEY,
    timeout=60.0
)

# ----------------- LOGGING -----------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# ----------------- TEXT HANDLING HELPERS -----------------

def force_break_long_words(text, limit=40):
    """
    Injects a space into very long distinct tokens (like URLs or code strings)
    to force the rendering engine to wrap them.
    """
    if not text:
        return ""
    
    # Regex to find consecutive non-whitespace characters longer than 'limit'
    # We replace them by inserting a space every 'limit' chars.
    def chunker(match):
        s = match.group(0)
        return " ".join([s[i:i+limit] for i in range(0, len(s), limit)])

    return re.sub(r'\S{40,}', chunker, text)

def chunk_bullets_by_size(bullets, max_chars=600, max_lines=8):
    """
    Splits bullets preventing overflow.
    """
    chunks = []
    current_chunk = []
    current_char_count = 0
    
    for bullet in bullets:
        # Pre-process bullet for long words to get accurate length estimation
        safe_bullet = force_break_long_words(bullet)
        bullet_len = len(safe_bullet)
        
        # Check limits
        if (len(current_chunk) + 1 > max_lines) or \
           (current_char_count + bullet_len > max_chars):
            
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = [safe_bullet]
            current_char_count = bullet_len
        else:
            current_chunk.append(safe_bullet)
            current_char_count += bullet_len
            
    if current_chunk:
        chunks.append(current_chunk)
    return chunks

def apply_formatting_and_fit(text_frame, bullets, max_size=16):
    """
    A robust custom 'fit_text' implementation.
    1. Sets safe margins and wrapping.
    2. Clears text safely.
    3. Calculates text density to choose a font size (Logic Loop).
    4. Writes text with the calculated size.
    """
    
    # 1. Formatting Setup
    text_frame.word_wrap = True
    text_frame.margin_left = Inches(0.1)
    text_frame.margin_right = Inches(0.1)
    text_frame.margin_top = Inches(0.1)
    text_frame.margin_bottom = Inches(0.1)

    # 2. Safe Clear (tf.clear() can be missing in some versions)
    text_frame.text = "" 

    # 3. Density Calculation (The "Shrink Loop" Heuristic)
    # We can't render to check height in pure Python, so we estimate.
    total_chars = sum(len(b) for b in bullets)
    num_lines = len(bullets)
    
    # Heuristic: Start at max_size (16), reduce if density is high
    chosen_size = max_size
    
    if total_chars > 800 or num_lines > 12:
        chosen_size = 12
    elif total_chars > 600 or num_lines > 10:
        chosen_size = 14
    elif total_chars > 400 or num_lines > 8:
        chosen_size = 15
    
    # 4. Apply Text
    # Access the first empty paragraph created by .text = ""
    p = text_frame.paragraphs[0]
    p.text = bullets[0]
    p.font.size = Pt(chosen_size)
    p.font.name = "Arial"
    p.level = 0
    
    # Add remaining bullets
    for line in bullets[1:]:
        p = text_frame.add_paragraph()
        p.text = line
        p.font.size = Pt(chosen_size)
        p.font.name = "Arial"
        p.level = 0
        p.space_after = Pt(6) # Small breathing room

    # 5. Final Safety Net
    # If we really hammered it with text, turn on PPT's native auto-fit
    # explicitly as a fallback for the "Shrink Loop".
    if total_chars > 900:
        text_frame.auto_size = MSO_AUTO_SIZE.TEXT_TO_FIT_SHAPE
    else:
        # Important: Set to None to respect our manual font sizing
        text_frame.auto_size = None

# ----------------- LLM FUNCTION -----------------
def call_llm_for_slide(title, bullets=None):
    if bullets:
        context = "\n".join(bullets)
        prompt = (
            f"The slide title is '{title}'. The bullet points are:\n{context}\n\n"
            "Write a natural, spoken, conversational explanation of these bullet points for a lecture. "
            "Do NOT use markdown formatting. Keep it under 100 words."
        )
    else:
        prompt = (
            f"This is a title slide named '{title}'. "
            "Write a short, energetic welcome sentence to start the presentation."
        )

    try:
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=[
                {"role": "system", "content": "You are an expert presenter. Output only the spoken text."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logging.error(f"LLM Error: {e}")
        return "[Error generating notes.]"

# ----------------- MARKDOWN PARSER -----------------
def parse_markdown(md_text):
    slides = []
    current = None
    lines = md_text.splitlines()
    for raw in lines:
        line = raw.strip()
        if not line: continue

        if line.startswith("# ") or line.startswith("## "):
            if current: slides.append(current)
            text = line.lstrip("#").strip()
            slide_type = "title" if line.startswith("# ") else "content"
            current = {'title': text, 'content': [], 'type': slide_type}

        elif line.startswith("- ") or line.startswith("* "):
            if current:
                item = re.sub(r"^[-*]\s+", "", line)
                current['content'].append(item)
        else:
            if current:
                current['content'].append(line)

    if current: slides.append(current)
    return slides

# ----------------- MAIN GENERATOR -----------------
def create_pptx_and_collect(slides, output_ppt="lecture_groq.pptx", output_csv="lecture_groq.csv"):
    if not slides:
        logging.warning("No slides found to generate!")
        return None, [], []

    prs = Presentation()
    LAYOUT_TITLE = prs.slide_layouts[0]
    LAYOUT_BULLET = prs.slide_layouts[1]

    csv_rows = []
    pending_slides = []
    counter = 0

    for slide in slides:
        base_title = slide['title']
        content = slide['content']
        slide_type = slide['type']

        # 1. Use Smart Chunking
        if content:
            chunks = chunk_bullets_by_size(content, max_chars=750, max_lines=10)
        else:
            chunks = [[]]

        for i, chunk in enumerate(chunks):
            counter += 1
            current_title = base_title
            if i > 0:
                current_title = f"{base_title} (Cont.)"

            # Create Slide
            if slide_type == "title" and i == 0:
                s = prs.slides.add_slide(LAYOUT_TITLE)
                s.shapes.title.text = current_title
            else:
                s = prs.slides.add_slide(LAYOUT_BULLET)
                s.shapes.title.text = current_title
                
                # Robust Placeholder Retrieval
                tf = None
                # Try standard index 1 (body)
                try:
                    if len(s.shapes.placeholders) > 1:
                        tf = s.shapes.placeholders[1].text_frame
                except Exception:
                    pass
                
                # Fallback: Find first shape with text_frame that isn't title
                if tf is None:
                    for shape in s.shapes:
                        if shape.has_text_frame and shape != s.shapes.title:
                            tf = shape.text_frame
                            break

                if tf is not None and chunk:
                    # 2. Apply Formatting & Fit Logic
                    apply_formatting_and_fit(tf, chunk, max_size=16)

            # Initialize notes
            if s.has_notes_slide:
                s.notes_slide.notes_text_frame.text = ""

            pending_slides.append({
                "slide_index": counter,
                "title": current_title,
                "bullets": chunk
            })

            csv_rows.append({
                "slide_index": counter,
                "title": current_title,
                "script": "",
                "bullets": " | ".join(chunk)
            })

    try:
        prs.save(output_ppt)
        logging.info(f"Saved initial PPTX: {output_ppt}")
    except Exception as e:
        logging.error(f"Error saving PPTX: {e}")

    try:
        with open(output_csv, "w", encoding="utf-8", newline="") as f:
            fieldnames = ["slide_index", "title", "script", "bullets"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in csv_rows:
                writer.writerow(row)
    except Exception as e:
        logging.error(f"Error saving CSV: {e}")

    return prs, pending_slides, csv_rows

# ----------------- CSV HELPER -----------------
def write_full_csv_rows(output_csv, rows):
    fieldnames = ["slide_index", "title", "script", "bullets"]
    try:
        with open(output_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
    except Exception as e:
        logging.error(f"Error writing CSV: {e}")

# ----------------- LLM RUNNER -----------------
def run_llm_and_update(prs, pending_slides, csv_rows, output_ppt="lecture_groq.pptx", output_csv="lecture_groq.csv"):
    if not prs or not pending_slides: return

    for r in csv_rows: r["slide_index"] = int(r["slide_index"])
    csv_rows.sort(key=lambda x: x["slide_index"])

    for item in pending_slides:
        idx = int(item["slide_index"])
        title = item["title"]
        bullets = item["bullets"]

        script = call_llm_for_slide(title, bullets=bullets)

        try:
            slide_obj = prs.slides[idx - 1]
            if slide_obj.has_notes_slide:
                slide_obj.notes_slide.notes_text_frame.text = script
            logging.info(f"Updated notes for slide {idx}: {title}")
        except Exception as e:
            logging.error(f"Error updating notes for slide {idx}: {e}")

        for r in csv_rows:
            if int(r["slide_index"]) == idx:
                r["script"] = script
                break
        
        write_full_csv_rows(output_csv, csv_rows)
        try:
            prs.save(output_ppt)
        except Exception:
            pass
        time.sleep(0.05)

# ----------------- MAIN -----------------
if __name__ == "__main__":
    md_filename = "q.md"
    default_md = """
# Robust Code Handling
## Edge Cases
- Handling verylongstringswithoutanybreakscanbreaklayoutsandcauseoverflowissuesinpowerpointrenderingengineswhichisbad.
- Standard text works fine.
- Code snippets like `function(var1, var2, var3, var4, var5, var6)` might need wrapping.
## Visual Logic
- Ensure margins are set.
- Check font legibility.
- Split content if > 10 lines.
    """

    if os.path.exists(md_filename):
        logging.info(f"Reading from {md_filename}")
        with open(md_filename, "r", encoding="utf-8") as f:
            md_content = f.read()
    else:
        logging.warning("Using default example data.")
        md_content = default_md

    parsed_slides = parse_markdown(md_content)

    prs, pending_slides, csv_rows = create_pptx_and_collect(parsed_slides)
    run_llm_and_update(prs, pending_slides, csv_rows)

    try:
        prs.save("lecture_groq_final.pptx")
        logging.info("Saved final PPTX.")
    except Exception:
        pass