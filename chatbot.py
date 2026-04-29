import os
import logging
import csv
import json
import re
import subprocess
import threading
import time
import webbrowser
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ----------------- CONFIGURATION -----------------
# Groq API uses the OpenAI client structure
GROQ_API_KEY_2 = os.getenv("GROQ_API_KEY_2")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MODEL_ID = os.getenv("MODEL", "llama-3.1-8b-instant")

# Check if API Key is present
if not GROQ_API_KEY_2:
    raise ValueError("GROQ_API_KEY environment variable is not set.")

client = OpenAI(
    base_url=GROQ_BASE_URL,
    api_key=GROQ_API_KEY_2,
    timeout=60.0
)

# ----------------- FILES -----------------
CONTEXT_FILE = "context.txt"
SUMMARY_FILE = "conversation_history.txt"
BEHAVIOR_CSV = "user_behavior_analysis.csv"

# ----------------- LOGGING -----------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# ----------------- GLOBAL MEMORY -----------------
conversation_history = [] 

def read_file(filepath):
    if not os.path.exists(filepath):
        return ""
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()

def append_to_summary(user_text, bot_text):
    """Writes the latest interaction to the summary file."""
    with open(SUMMARY_FILE, "a", encoding="utf-8") as f:
        f.write(f"User: {user_text}\n")
        f.write(f"Bot: {bot_text}\n")
        f.write("-" * 20 + "\n")

def generate_presentation_from_conversation():
    """Generate PPT from conversation history"""
    try:
        # Read conversation history
        conversation = read_file(SUMMARY_FILE)
        if not conversation.strip():
            print("No conversation history available to generate presentation.")
            return False

        # Parse conversation and extract structured content
        slides_content = parse_conversation_for_slides(conversation)

        # Create markdown for PPT generation
        md_content = "# Chatbot Conversation Presentation\n\n"

        for slide_data in slides_content:
            md_content += f"## {slide_data['title']}\n"

            for bullet in slide_data['bullets']:
                # Clean up the bullet text
                bullet = bullet.strip()
                if bullet:
                    md_content += f"- {bullet}\n"

            md_content += "\n"

        # Write to q.md for PPT generation
        with open("q.md", "w", encoding="utf-8") as f:
            f.write(md_content)

        print(f"Generated markdown with {len(slides_content)} slides")
        print("Markdown preview:")
        print(md_content[:500] + "..." if len(md_content) > 500 else md_content)

        # Run PPT generation
        print("Generating presentation from conversation...")
        result = subprocess.run(["C:/Users/HP/AppData/Local/Programs/Python/Python313/python.exe", "pptcsv.py"],
                              capture_output=True, text=True, cwd=os.getcwd())

        if result.returncode == 0:
            print("Presentation generated successfully!")
            return True
        else:
            print(f"Error generating presentation: {result.stderr}")
            return False

    except Exception as e:
        print(f"Error generating presentation: {e}")
        return False

def parse_conversation_for_slides(conversation):
    """Parse conversation and extract structured slides"""
    slides = []

    # Split conversation into user/bot exchanges
    exchanges = []
    current_exchange = []

    lines = conversation.split('\n')
    for line in lines:
        line = line.strip()
        if line.startswith('User:') or line.startswith('Bot:'):
            if current_exchange:
                exchanges.append(current_exchange)
                current_exchange = []
            current_exchange.append(line)
        elif line and not line.startswith('-' * 10):  # Skip separators
            current_exchange.append(line)

    if current_exchange:
        exchanges.append(current_exchange)

    # Process each exchange
    for exchange in exchanges:
        if not exchange:
            continue

        # Find the bot's response
        bot_response = []
        in_bot_response = False

        for line in exchange:
            if line.startswith('Bot:'):
                in_bot_response = True
                # Remove the "Bot:" prefix and any markdown formatting
                line = re.sub(r'^Bot:\s*\*\*', '', line)
                bot_response.append(line)
            elif in_bot_response and line.strip():
                bot_response.append(line)

        if not bot_response:
            continue

        # Join the bot response with newlines to preserve structure
        full_response = '\n'.join(bot_response)

        # Parse structured content from bot response
        slides.extend(parse_structured_content(full_response))

    return slides

def parse_structured_content(text):
    """Parse structured content with headers and lists"""
    slides = []

    # Clean up the text first
    text = re.sub(r'^Bot:\s*', '', text)  # Remove "Bot:" prefix
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)  # Remove markdown bold formatting

    # Define specific section headers we want to recognize
    section_headers = [
        r'Types?\s*(?:of\s+)?(?:Regression|Machine Learning|Algorithms)?',
        r'Key\s+Concepts?',
        r'Real-World\s+Applications?',
        r'Tools?\s*(?:and\s+)?Libraries?',
        r'Examples?',
        r'Case\s+Studies?',
        r'Conclusion',
        r'Summary'
    ]

    # Create a regex pattern that matches these headers (non-capturing)
    header_pattern = r'(?:^|\n)(?:' + '|'.join(section_headers) + r')(?::|\s*\n)'

    # Find all header positions
    header_matches = list(re.finditer(header_pattern, text, flags=re.IGNORECASE | re.MULTILINE))

    if header_matches:
        # Process each section
        for i, match in enumerate(header_matches):
            header_text = match.group().strip().rstrip(':')

            # Get content between this header and the next
            start_pos = match.end()
            end_pos = header_matches[i + 1].start() if i + 1 < len(header_matches) else len(text)

            section_content = text[start_pos:end_pos].strip()

            # Parse bullets from this section
            bullets = parse_bullets_from_text(section_content)

            if bullets:
                slides.append({
                    'title': header_text,
                    'bullets': bullets
                })

    # If no structured sections found, try to extract from numbered lists
    if not slides:
        # Look for numbered sections
        numbered_sections = re.findall(r'(\d+)\.\s*([^0-9]+?)(?=\d+\.|$)', text, re.DOTALL)

        if numbered_sections:
            # Group into logical chunks
            section_size = max(3, len(numbered_sections) // 4)  # Aim for 3-4 slides

            for i in range(0, len(numbered_sections), section_size):
                chunk = numbered_sections[i:i+section_size]
                section_title = f"Section {i//section_size + 1}"
                bullets = [f"{num}. {content.strip()}" for num, content in chunk]

                slides.append({
                    'title': section_title,
                    'bullets': bullets
                })

    # Final fallback - create a single comprehensive slide
    if not slides:
        all_bullets = parse_bullets_from_text(text)
        if all_bullets:
            slides.append({
                'title': "Regression in Machine Learning",
                'bullets': all_bullets[:15]  # Limit to 15 bullets max
            })

    return slides

def parse_bullets_from_text(text):
    """Extract bullet points from text"""
    bullets = []

    # Clean up the text
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)  # Remove markdown bold
    text = re.sub(r'\*([^*]+)\*', r'\1', text)  # Remove markdown italic

    # Split into lines and process each
    lines = text.split('\n')

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Check for numbered lists (1. 2. 3. etc.)
        match = re.match(r'^(\d+)\.\s*(.+)', line)
        if match:
            num, content = match.groups()
            bullets.append(f"{num}. {content.strip()}")
        # Check for existing bullet points
        elif line.startswith('- ') or line.startswith('* '):
            bullet = re.sub(r'^[-*]\s+', '', line)
            bullets.append(bullet)
        # Check for colon-separated items
        elif ': ' in line and len(line.split(': ')[0]) < 30:  # Reasonable header length
            parts = line.split(': ', 1)
            if len(parts) == 2:
                bullets.append(f"{parts[0]}: {parts[1]}")
        # Split long sentences into smaller bullets
        else:
            sentences = re.split(r'(?<=[.!?])\s+', line)
            for sentence in sentences:
                sentence = sentence.strip()
                if sentence and len(sentence) > 10:  # Only meaningful sentences
                    # Clean up and add as bullet
                    sentence = re.sub(r'^[-•*]\s*', '', sentence)  # Remove any bullet markers
                    if sentence:
                        bullets.append(sentence)

    # Remove duplicates and clean up
    seen = set()
    cleaned_bullets = []
    for bullet in bullets:
        bullet = bullet.strip()
        if bullet and bullet not in seen and len(bullet) > 5:
            seen.add(bullet)
            cleaned_bullets.append(bullet)

    return cleaned_bullets[:20]  # Limit to 20 bullets per section

def start_web_server():
    """Start the web server in a separate thread"""
    try:
        # Start web server
        subprocess.Popen(["C:/Users/HP/AppData/Local/Programs/Python/Python313/python.exe", "web_server.py"], cwd=os.getcwd())
        # Give server time to start
        time.sleep(2)
        # Open browser
        webbrowser.open('http://localhost:5000')
        print("Web interface opened in browser!")
    except Exception as e:
        print(f"Error starting web server: {e}")

def handle_presentation_request():
    """Handle PPT generation and web interface opening"""
    print("Generating presentation from your conversation...")

    # Generate PPT
    if generate_presentation_from_conversation():
        print("Starting web interface...")
        start_web_server()
    else:
        print("Failed to generate presentation. Please try again.")

def get_llm_response(messages, max_tokens=1000, temperature=0.7):
    try:
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=messages, 
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content
    except Exception as e:
        logging.error(f"LLM Error: {e}")
        return "Error generating response."

def analyze_and_update_csv():
    """
    Reads the full conversation history, analyzes it for specific behaviors,
    and overwrites the CSV file.
    """
    # 1. Read the full history
    full_history = read_file(SUMMARY_FILE)
    if not full_history:
        return

    # 2. Define the behaviors and prompt
    behaviors_list = [
        "Repeated Clarification Requests (Same Concept Revisited)",
        "Topic Avoidance (Selective Silencing)",
        "High Error Sensitivity (Panic on Errors)",
        "Reliance on the Chatbot for Structure",
        "Over-Specific Questions (Narrow Focus)",
        "Slow Conceptual Transfer"
    ]

    system_prompt = (
        "You are an expert Behavioral Analyst. Your task is to analyze the following "
        "chat transcript between a User and a Bot.\n"
        "Evaluate the User based on these specific behaviors:\n"
        f"{', '.join(behaviors_list)}\n\n"
        "You must return the result as a raw JSON object (no markdown formatting) "
        "containing a list of objects. Each object must have keys: 'behavior', 'detected' (boolean), and 'observation' (short string explanation of why the behavior is considered detected or not)."
    )

    analysis_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Here is the conversation transcript:\n\n{full_history}"}
    ]

    # 3. Call LLM for Analysis
    logging.info("Running behavioral analysis on full history...")
    response_text = get_llm_response(analysis_messages, temperature=0.1) 

    # --- FIX 1: Check for API Error before parsing ---
    if "Error generating response" in response_text or not response_text:
        logging.warning("Skipping analysis update due to LLM connection error.")
        return

    # 4. Parse JSON and Write to CSV
    try:
        # --- FIX 2: Robust JSON Extraction (Find first [ and last ]) ---
        start_index = response_text.find('[')
        end_index = response_text.rfind(']')

        if start_index != -1 and end_index != -1:
            clean_json = response_text[start_index : end_index + 1]
        else:
            # Fallback if brackets aren't found (likely to fail if dirty, but worth a try)
            clean_json = response_text.strip()
        
        data = json.loads(clean_json)

        # Structure check: Ensure data is a list
        if isinstance(data, dict) and "behaviors" in data:
            data = data["behaviors"] # Handle cases where LLM nests it inside a key

        with open(BEHAVIOR_CSV, "w", newline="", encoding="utf-8") as csvfile:
            fieldnames = ["Behavior Pattern", "Analysis"]
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            writer.writeheader()
            for entry in data:
                # Map JSON keys to CSV columns slightly to be safe
                behavior_name = entry.get("behavior", "Unknown")
                observation = entry.get("observation", "")
                
                writer.writerow({
                    "Behavior Pattern": behavior_name,
                    "Analysis": observation
                })
        
        logging.info(f"Behavioral analysis updated in {BEHAVIOR_CSV}")

    except json.JSONDecodeError:
        logging.error(f"Failed to parse analysis JSON. Raw response snippet: {response_text[:100]}...")
    except Exception as e:
        logging.error(f"Error updating CSV: {e}")

def main():
    print(f"Chatbot initialized with Groq model: {MODEL_ID}")
    print(f"Conversation saved to: {SUMMARY_FILE}")
    print(f"Behavioral Analysis saved to: {BEHAVIOR_CSV}")
    print("Commands:")
    print("  - Type 'generate ppt', 'show presentation', or 'ppt' to create and view a presentation")
    print("  - Type 'exit' or 'quit' to stop.")
    print("-" * 50)
    
    # 1. Load Static Context
    static_context = read_file(CONTEXT_FILE)
    
    # 2. Define System Prompt
    system_message = {
        "role": "system", 
        "content": f"You are a helpful assistant. Use the following context to answer questions:\n\n{static_context}"
    }

    # Optional: Clear files on startup
    with open(SUMMARY_FILE, 'w') as f: f.write("")
    
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except EOFError:
            break

        if user_input.lower() in ["exit", "quit"]:
            break
        
        # Check for presentation commands
        if user_input.lower() in ["generate ppt", "show presentation", "create presentation", "ppt", "presentation"]:
            handle_presentation_request()
            continue
        
        if not user_input:
            continue

        # 3. Add User Input to Memory
        conversation_history.append({"role": "user", "content": user_input})
        
        # 4. Construct Payload (System + History)
        messages_payload = [system_message] + conversation_history
        
        # 5. Get Response
        bot_response = get_llm_response(messages_payload)
        print(f"Bot: {bot_response}")
        
        # 6. Add Bot Response to Memory
        conversation_history.append({"role": "assistant", "content": bot_response})
        
        # 7. Write to summary.txt
        append_to_summary(user_input, bot_response)
        
        # 8. TRIGGER ANALYSIS
        analyze_and_update_csv()

if __name__ == "__main__":
    main()