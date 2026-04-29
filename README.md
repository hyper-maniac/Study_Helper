# RM Project

This project is a Python-based chatbot application using the Groq API. It includes:

- `chatbot.py` for the main chatbot logic
- `voice.py` for voice interaction features
- `store.py` and `store2.py` for data storage utilities
- CSV/PPTX processing scripts such as `pptcsv.py`

## Setup

1. Install dependencies in the Python virtual environment.
2. Set API keys in `.env`.
3. Run `python chatbot.py` to start the chatbot.

## Notes

- The `.env` file contains sensitive keys and is excluded from version control by `.gitignore`.
- The `kokoro_env/` virtual environment is also excluded.
