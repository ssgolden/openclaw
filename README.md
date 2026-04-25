# openclaw

Interactive CLI chat powered by **Ollama** and **Kimi K2** (Moonshot AI's Kimi 2.6 cloud model).

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env — set OLLAMA_HOST to your cloud Ollama endpoint
```

## Pull the model

```bash
ollama pull kimi-k2
```

## Run

```bash
python main.py
```

Override host or model at runtime:

```bash
python main.py --host https://your-ollama-cloud:11434 --model kimi-k2
```

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server (local or cloud) |
| `OLLAMA_MODEL` | `kimi-k2` | Model name |
| `SYSTEM_PROMPT` | `You are a helpful assistant.` | System prompt |
