# LLM Response Cache Lab

A Streamlit app for learning how exact and semantic response caching work with
Gemini. The app does not use Gemini context caching or prompt caching.

## Run locally

1. Use Python 3.10 or newer and create a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install the dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Start the app:

   ```powershell
   streamlit run app.py
   ```

4. Enter a Gemini API key in the sidebar. Alternatively, set it in PowerShell
   before starting the app:

   ```powershell
   $env:GEMINI_API_KEY = "your-gemini-api-key"
   streamlit run app.py
   ```

The first cache miss downloads the Sentence Transformers embedding model. It
runs locally. Questions are sent to Gemini only when the response cache misses.
Response-cache entries stay in Streamlit session memory and can be removed with
**Clear response cache**.

## Experiments

- Ask the exact same question twice and observe an exact response-cache hit.
- Rephrase the question to see whether it becomes a semantic response-cache hit.
- Disable semantic caching, or raise the threshold to require closer matches.
- Change a key detail such as a date or number and check whether the cached
  answer is still appropriate.

Semantic matching can reuse an answer for a question that is similar in wording
but meaningfully different, so inspect the returned answer.

## Run tests

```powershell
python -m unittest discover -s tests -v
```
