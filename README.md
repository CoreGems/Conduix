# Conduix

OpenAI-compatible local API server, powered by the official
[Codex Python SDK](https://github.com/openai/codex/tree/main/sdk/python)
(`openai-codex`).

Conduix exposes the **OpenAI wire format** (`/v1/responses`,
`/v1/chat/completions`) on `127.0.0.1:8766`. Every request is routed through
your **ChatGPT subscription** via the locally logged-in Codex session, not a
metered `OPENAI_API_KEY`. Any client that talks to `https://api.openai.com/v1`,
including the official `openai` Python and TypeScript SDKs, works with only a
`base_url` change.

It is the OpenAI-side twin of **[Conduit](https://github.com/CoreGems/Conduit)**,
which does the same for a Claude Max plan behind an Anthropic-compatible
`/v1/messages` API. The two are designed to run side by side, with Conduit on
`:8765` and Conduix on `:8766`.

> **Status: v1.4.** Everything below is built and tested: offline against a
> fake Codex app-server, and live against a ChatGPT plan through the official
> `openai` SDK. See [`BRIEF.md`](./BRIEF.md) §6 for the build log.

## Usage

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8766/v1", api_key="not-used")  # any placeholder key

r = client.responses.create(model="gpt-6-astra", input="Say hi in three words.")
print(r.output_text)
```

The [usage guide](./CONDUIX_API_USEAGE_GUIDE.md) covers every feature with
examples.

## Features

| Feature | Notes | Guide |
| ------- | ----- | ----- |
| **Responses API** and **Chat Completions** | Streaming and non-streaming, with OpenAI's exact event and chunk shapes | [§4–5](./CONDUIX_API_USEAGE_GUIDE.md#4-quick-start) |
| **Multi-turn**, three ways | Resend the history, `previous_response_id` (with branching), or the `session_id` extension | [§6](./CONDUIX_API_USEAGE_GUIDE.md#6-multi-turn-conversations) |
| **Models and reasoning effort** | `/v1/models` lists the plan's models and each one's `effort` values; reasoning summaries | [§7](./CONDUIX_API_USEAGE_GUIDE.md#7-models-and-reasoning-effort) |
| **Images** | Base64 data URLs (PNG / JPEG / GIF / WebP), remembered across turns | [§8](./CONDUIX_API_USEAGE_GUIDE.md#8-images) |
| **Image generation** | `/v1/images/generations`, or `tools: [{"type": "image_generation"}]` on the Responses API. PNG as base64; follow-up edits work | [§8](./CONDUIX_API_USEAGE_GUIDE.md#generating-images) |
| **Transcription** (experimental) | `/v1/audio/transcriptions` with `CONDUIX_TRANSCRIPTION=1` and the `voice` extra: the upload is played into a realtime voice session, which transcribes it. `json` / `text` / `verbose_json` (with word timings) / `srt` / `vtt` | [§17](./CONDUIX_API_USEAGE_GUIDE.md#17-transcription-experimental) |
| **Speech** (experimental) | `/v1/audio/speech` with `CONDUIX_SPEECH=1` and `pip install -e ".[voice]"`: a realtime voice reads the input over WebRTC, and each chunk's transcript is checked. MP3 / Opus / AAC / FLAC / WAV / PCM | [§16](./CONDUIX_API_USEAGE_GUIDE.md#16-speech-output-experimental) |
| **Structured output** | `json_schema` (strict schemas) via `text.format` / `response_format`. JSON mode (`json_object`) also works: best effort, streamed token by token, with code fences stripped | [§9](./CONDUIX_API_USEAGE_GUIDE.md#9-structured-output-json-schema-and-json-mode) |
| **Verified document citations** | `x_document` parts (Conduix extension): the answer streams with `x_document_citation` annotations whose quotes are checked against the documents, with UTF-16 offsets | [RAG §2.0](./docs/conduix/RAG_INTEGRATION.md#20-verified-citations-x_document-conduix-extension) |
| **Function tools** | Client-executed function calling on both endpoints, streaming included | [§10](./CONDUIX_API_USEAGE_GUIDE.md#10-function-tools) |
| **Web search** | `tools: [{"type": "web_search"}]`, or `web_search_options` in Chat Completions | [§11](./CONDUIX_API_USEAGE_GUIDE.md#11-web-search) |
| **Usage** | OpenAI-style token counts; `/health` shows how much of the plan's usage window is used | [§12](./CONDUIX_API_USEAGE_GUIDE.md#12-usage-and-token-counts) |
| **Errors** | OpenAI's error envelope. Quota errors are a 429 with the reset time that the SDK doesn't retry. Failures while streaming arrive as events | [§13](./CONDUIX_API_USEAGE_GUIDE.md#13-errors) |

A function-calling loop looks exactly like it does against OpenAI:

```python
import json

tools = [{"type": "function", "name": "get_weather", "description": "Current weather for a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                         "required": ["city"]}}]

r = client.responses.create(model="gpt-6-astra", input="Weather in Kyiv?", tools=tools)
while calls := [o for o in r.output if o.type == "function_call"]:
    r = client.responses.create(
        model="gpt-6-astra", tools=tools, previous_response_id=r.id,
        input=[{"type": "function_call_output", "call_id": c.call_id,
                "output": get_weather(**json.loads(c.arguments))} for c in calls],
    )
print(r.output_text)
```

Generating an image also looks the same:

```python
import base64

img = client.images.generate(model="gpt-image-1", prompt="A watercolor fox in a snowy forest.")
open("fox.png", "wb").write(base64.b64decode(img.data[0].b64_json))
```

### Connecting an app

Lessons from wiring Conduix into an existing OpenAI client:

- **Placeholder key.** Send a placeholder API key such as `"not-used"`. Make
  sure the app can't fall back to a real `OPENAI_API_KEY` or to
  `api.openai.com`.
- **Prefer the Responses API.** Both endpoints support effort, tools, JSON mode
  and web search. Only the Responses API returns reasoning summaries and
  `web_search_call` items.
- **Build pickers from `/v1/models`.** It lists the plan's real models and
  each model's valid `efforts`. Offering an effort a model doesn't support
  (e.g. `ultra` on `gpt-6-luna`) gets a 400.
- **Nothing extra to strip.** JSON mode and web-search options
  (`search_context_size`, `user_location`) are accepted, and unsupported
  sampling parameters are ignored.
- **Parse JSON defensively.** `json_object` output is instructed, not
  guaranteed. Use `json_schema` when the shape is known.
- **No cost figures.** Usage counts against the ChatGPT plan's limits, not
  money. `/health` shows how much of the usage window is used.

## Endpoints

| Method | Path                    | Purpose                                   |
| ------ | ----------------------- | ----------------------------------------- |
| POST   | `/v1/responses`         | OpenAI Responses API (primary)            |
| POST   | `/v1/chat/completions`  | OpenAI Chat Completions                   |
| POST   | `/v1/images/generations` | OpenAI Images API (generate)             |
| POST   | `/v1/audio/speech`      | OpenAI text-to-speech (experimental)      |
| POST   | `/v1/audio/transcriptions` | OpenAI speech-to-text (experimental)   |
| GET    | `/v1/models`            | Models available on your plan             |
| GET    | `/v1/models/{id}`       | One model, with its `effort` values       |
| GET    | `/v1/sessions`          | List active sessions                      |
| POST   | `/v1/sessions`          | Create session → `{session_id}`           |
| DELETE | `/v1/sessions/{id}`     | Tear down session                         |
| GET    | `/health`               | Liveness, Codex login, plan and usage     |
| GET    | `/docs`                 | Swagger UI                                |

## Prerequisites

- Conda (or any Python 3.11 environment)
- A ChatGPT account logged in to Codex once (`codex login`). The SDK reuses
  that session from `~/.codex`.
- No manual `OPENAI_API_KEY` handling is needed. The server removes it (and
  `CODEX_API_KEY`) from its own environment before starting Codex, and
  refuses to start unless Codex is logged in with a ChatGPT account, so
  usage always bills to the subscription.

## Setup

```powershell
conda create -n conduix python=3.11 -y
conda run -n conduix pip install -e ".[dev]"
```

The SDK pins and installs its own matching Codex CLI binary.

### Run

```powershell
.\start_app.ps1            # kill whatever holds :8766 (and its Codex child), then start
.\start_app.ps1 -Reload    # dev mode
.\start_app.ps1 -Port 9000
```

Restarting replaces the running server, so any app using it is disconnected
briefly, and sessions and `previous_response_id` history are lost. Check
with `curl http://127.0.0.1:8766/health` before restarting.

### Configuration

Environment variables, or a `.env` file in the project root:

| Variable                         | Default |
| -------------------------------- | ------- |
| `CONDUIX_HOST` / `CONDUIX_PORT`  | `127.0.0.1` / `8766` |
| `CONDUIX_DEFAULT_MODEL`          | Codex's default (`gpt-6.3-astra`) |
| `CONDUIX_DEFAULT_EFFORT`         | The model's default effort |
| `CONDUIX_DEFAULT_INSTRUCTIONS`   | None |
| `CONDUIX_WEB_SEARCH_MODE`        | `live` (or `cached`) |
| `CONDUIX_CODEX_BIN`              | The SDK's bundled Codex binary |
| `CONDUIX_WORKSPACE_DIR`          | `%LOCALAPPDATA%\conduix\workspace` (kept empty; Codex's sandbox root) |
| `CONDUIX_SESSION_IDLE_TIMEOUT_S` | `1800` |
| `CONDUIX_MAX_SESSIONS`           | `100` |
| `CONDUIX_SPEECH`                 | Off. `1` turns on `/v1/audio/speech` (needs the `voice` extra) |
| `CONDUIX_SPEECH_VOICE`           | `cove`, the voice OpenAI voice names map to |
| `CONDUIX_SPEECH_MIN_SIMILARITY`  | `0.8` |
| `CONDUIX_TRANSCRIPTION`          | Off. `1` turns on `/v1/audio/transcriptions` (needs the `voice` extra) |
| `CONDUIX_TRANSCRIPTION_MAX_SECONDS` | `600` |

### Tests

```powershell
conda run -n conduix python -m pytest          # offline: no Codex, no quota
```

The offline suite runs the real Codex SDK against a fake app-server
(`tests/fake_app_server.py`) and drives every route with the official
`openai` client. The live tests spend plan quota, so they only run when asked:

```powershell
.\start_app.ps1                                # in another terminal
conda run -n conduix python -m pytest -m integration
```

### Probe the SDK

This sends three short chat-only turns through Codex and logs every event to
`scratch/`:

```powershell
conda run -n conduix --no-capture-output python scripts/probe_sdk.py
```

`scripts/probe_image_gen.py` does the same for image generation. It
generates one image, which counts against the plan's usage limit.
`scripts/probe_realtime_voice.py` and `scripts/probe_realtime_webrtc.py` are
the speech spike (BRIEF §3.3).

## Architecture

```
your client (openai SDK / rust / curl)
        │  HTTP + SSE  (OpenAI wire format)
        ▼
FastAPI ──► SessionManager ──► AsyncCodex (openai-codex SDK)
                                     │  JSON-RPC over stdio
                                     ▼
                              codex app-server
                                     │
                                     ▼
                        ChatGPT subscription (codex login)
```

- **Only `conduix/backend.py` touches the Codex SDK.** An SDK upgrade should
  only need changes there.
- **Codex runs in a locked-down mode.** Approvals are declined, the sandbox is
  read-only in an empty workspace, and Codex's own agent tools (shell, file
  edits, MCP) are off. It behaves like a model endpoint, not a coding agent.
  `/health` counts any blocked attempt (`blocked_agent_items`).
- **Earlier turns are real messages.** Conversation history is put into Codex
  threads as user, assistant and tool items, not pasted into a prompt.
- **Function tools use Codex's dynamic tools.**
  1. When the model calls a function, the response ends with the call and
     the Codex turn is stopped.
  2. The client's result comes back in the next request.
  3. Conduix replays the conversation on a fresh thread, and the model
     continues from the result.
- **Image generation uses Codex's built-in image tool.** It is switched on
  only for a thread whose request asks for it. Codex also saves each image
  under `~/.codex/generated_images`; Conduix deletes that copy once the
  image is in the response. An earlier image is replayed to the model as an
  image message, so follow-ups and edits work on a rebuilt thread too.
- **Speech uses Codex's realtime voice.** A ChatGPT login can only reach it
  over WebRTC with protocol v3, so Conduix is the WebRTC peer (aiortc). Each
  request opens a voice session on its own thread, asks the voice to read
  each chunk verbatim, checks the transcript, and closes the session. One
  request at a time.
- **Transcription uses the same voice session, listening.** The upload is
  played into the session's microphone in real time, and what the voice
  heard is the transcript. The voice sometimes delegates what it heard to
  Codex, which would start a real turn; Conduix interrupts any turn on a
  voice session's thread at once, before its model call.
- **JSON mode is an instruction, not a schema.** Codex's upstream only
  accepts strict schemas, so "any JSON object" can't be expressed as one.
  Conduix tells the model, for that turn only, to answer with one JSON
  object, and strips code fences as the text streams.

## Docs

- [`CONDUIX_API_USEAGE_GUIDE.md`](./CONDUIX_API_USEAGE_GUIDE.md): how clients
  connect and use the API
- [`BRIEF.md`](./BRIEF.md): goals, architecture, feature map, protocol
  findings, build log, open questions
- [Conduit](https://github.com/CoreGems/Conduit): the Claude/Anthropic
  sibling project this one mirrors

## Limitations

- **Local, single-user.** It binds to `127.0.0.1` and has no auth. Don't
  expose it to a network.
- **Counts against your plan limits.** Each turn carries about 4.4k tokens of
  fixed Codex prompt overhead, much of which is cached.
- **In-memory state.** Sessions and `previous_response_id` history are lost
  on restart. Resending the history always works.
- **Function tools:**
  - One call comes back per response.
  - `tool_choice: "required"` behaves like `"auto"`.
  - Tools can't be combined with `session_id`.
- **Structured output:**
  - `json_schema` must be strict (`additionalProperties: false`).
  - JSON mode (`json_object`) is best effort, not guaranteed.
- **Image generation:**
  - One PNG per request (`n=1`), returned as base64, never as a URL. No
    streaming of partial images, and no `/v1/images/edits`.
  - It counts against the plan's usage limit (the window on `/health`), and
    an image costs more of it than a text turn.
  - `size`, `quality` and the image `model` can't be enforced. The images
    endpoint passes `size` and `background` to the model as a hint.
  - Not available on Chat Completions or with `session_id`.
- **Ignored parameters:** sampling parameters (`temperature`, `top_p`,
  `max_output_tokens`, ...) are accepted and ignored, because Codex has no
  setting for them.
- **Experimental protocol:** Codex's app-server protocol is marked
  experimental upstream, so pin the SDK version and upgrade deliberately.
