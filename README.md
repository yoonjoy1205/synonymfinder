# 💬 Chatbot template

A simple Streamlit app that shows how to build a chatbot using OpenAI's GPT-3.5.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://chatbot-template.streamlit.app/)

### How to run it on your own machine

1. Install the requirements

   ```bash
   $ pip install -r requirements.txt
   ```

2. Download spaCy model and NLTK corpora (required for local development/testing)

   ```bash
   $ python -m spacy download en_core_web_sm
   $ python -m nltk.downloader wordnet omw-1.4
   ```

3. Run the app

   ```bash
   $ streamlit run streamlit_app.py
   # or (wrapper)
   $ streamlit run app.py
   ```

### Development / test mode
- To develop without calling OpenAI, set test mode:

```bash
# Use mock mode (won't call OpenAI)
$ export OPENAI_TEST_MODE=1
$ streamlit run app.py
```

### Tests & CI
- Tests are implemented with `pytest` and run in GitHub Actions (see `.github/workflows/python-app.yml`).
- Run tests locally with:

```bash
$ pip install -r requirements.txt
$ python -m spacy download en_core_web_sm
$ python -m nltk.downloader wordnet omw-1.4
$ pytest -q
```

### OpenAI usage
- To enable live OpenAI calls, add your API key to `.streamlit/secrets.toml` as:

```toml
OPENAI_API_KEY = "sk-..."
```

- Or set `OPENAI_API_KEY` as an environment variable.


---
(Updated with test instructions and CI setup.)
