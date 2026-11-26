# Math Agent: LangChain tool-calling agent on NVIDIA's free API, deployed on Render

A LangChain agent that answers math questions in plain English. The model (the first working one from a preferred list on NVIDIA) chooses a tool
(add, subtract, multiply, divide, power), and Python does the arithmetic, so the model never
guesses a number. FastAPI serves it as a web API with a small chat page, and Render hosts it.

| File | Purpose |
| --- | --- |
| `math_agent.py` | Tools, model (via NVIDIA), agent with memory, local chat loop |
| `api.py` | FastAPI app: chat page at `/`, `POST /ask`, `/health`, `/docs` |
| `requirements.txt` | Pinned packages (tested together) |
| `render.yaml` | Render Blueprint: build, start, health check, env vars |
| `.env.example` | Template for your API key |

## How it works

1. You ask a question, for example "Add 25 and 15, then multiply by 2".
2. LangChain's `create_agent` sends it to the model along with the tool descriptions.
3. The model asks for `add(25, 15)`; the agent runs it and returns 40.
4. The model asks for `multiply(40, 2)`; the agent returns 80.
5. The model replies "The answer is 80." Memory (per `thread_id`) lets follow-ups like
   "now divide that by 4" work.

## Run locally

1. Get a free key at https://build.nvidia.com (sign in, open any model, **Get API Key**). No card needed.
2. Set up:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # paste your nvapi- key into .env
```

3. Chat in the terminal with `python math_agent.py`, or run the web app with
   `uvicorn api:app --reload` and open http://127.0.0.1:8000.

## Deploy on Render

1. Push this folder to a GitHub repo (`.env` is git-ignored).
2. Render dashboard > **New > Blueprint** > pick the repo. Render reads `render.yaml`
   and asks for `NVIDIA_API_KEY`. Paste it and click **Apply**.
3. Open `https://<your-service>.onrender.com/`.

Manual alternative: **New > Web Service**, build `pip install -r requirements.txt`,
start `uvicorn api:app --host 0.0.0.0 --port $PORT`, add `NVIDIA_API_KEY` and
`PYTHON_VERSION=3.13.4` under Environment, health check path `/health`.

## API

```bash
curl -X POST https://<your-service>.onrender.com/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Add 25 and 15, then multiply by 2"}'
# {"answer": "...80...", "thread_id": "..."}
```

Send the returned `thread_id` with the next question to keep the conversation.

## Good to know

- **Free NVIDIA tier:** about 40 requests per minute, for development and demos (NVIDIA API
  Trial Terms). Each question uses 2 to 4 requests.
- **Model choice:** NVIDIA retires free models regularly, and its model list still shows retired
  ones. On the first request the app sends each candidate a tiny test that must return a tool
  call: `NVIDIA_MODEL` first (if set), then `PREFERRED_MODELS` in `math_agent.py`. It uses the
  first that passes. The Render logs show `Using NVIDIA model: ...`.
- **Self-test:** set `SELFTEST=1` in Render to ask one question at startup and log the answer.
- **Free Render instances sleep** when idle; the first request after that takes up to a minute.
- **Memory resets on restart** (`InMemorySaver` is in RAM).

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Missing environment variable NVIDIA_API_KEY` | Add it in `.env` or Render's Environment tab, then redeploy |
| 401 / 403 from NVIDIA | Key is wrong or revoked; create a new one at build.nvidia.com |
| 429 Too Many Requests | Free-tier rate limit; wait a minute |
| 410 Gone / model reached end of life | Set `NVIDIA_MODEL` to a live model from build.nvidia.com, or remove it so the app picks one |
| Agent answers without using a tool | Try another tool-calling model via `NVIDIA_MODEL` |
