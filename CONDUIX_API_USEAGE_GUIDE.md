# Conduix API Usage Guide

How to connect a client to Conduix and use it.

> **Status: v1.4, built and tested.** Everything below works against a live
> ChatGPT plan (tested live on `openai-codex` 0.157.1; now pinned to 0.177.3,
> where the offline and live backend tests pass and Chat Completions was checked live): Responses and Chat Completions,
> streaming, three multi-turn styles, images, image generation, structured
> output and JSON mode, function tools, web search, and (experimental) speech
> and transcription. Model names and limits
> depend on the plan that Codex is logged in to.

---

## 1. What Conduix is

Conduix is a **local server that speaks the OpenAI API**. Your requests are
answered by OpenAI models through your **ChatGPT subscription** (via Codex),
not a metered API key.

If your code already talks to `https://api.openai.com/v1`, point it at
Conduix instead. Nothing else changes.

| | |
|---|---|
| Base URL | `http://127.0.0.1:8766/v1` |
| Auth | None. Send any non-empty placeholder key (e.g. `"not-used"`); it is ignored. Don't send your real OpenAI key. |
| Wire format | OpenAI Responses API and Chat Completions (JSON + SSE) |
| Reachable from | This machine only (bound to `127.0.0.1`) |

---

## 2. Before you connect

The person running the server needs to have:

1. Logged in to Codex once with a ChatGPT account (`codex login`).
2. Started Conduix:
   ```powershell
   .\start_app.ps1    # or: conda run -n conduix python -m uvicorn conduix.app:app --port 8766
   ```
3. Checked that it is up:
   ```powershell
   curl http://127.0.0.1:8766/health
   ```
   Example output:
   ```json
   {
     "status": "ok",
     "version": "0.1.0",
     "codex": "ok",
     "codex_version": "0.177.3",
     "logged_in": true,
     "account_type": "chatgpt",
     "plan_type": "plus",
     "usage": {"primary": {"used_percent": 4, "window_duration_mins": 10080, "resets_at": 1791131515}},
     "blocked_agent_items": {}
   }
   ```

The server **refuses to start** unless Codex is logged in with a ChatGPT
account, and it removes `OPENAI_API_KEY` / `CODEX_API_KEY` from its own
environment, so nothing is ever billed to an API key.

- `usage` is how much of the plan's usage window is used, and when it resets
  (Unix seconds).
- `status` turns `"degraded"` if the Codex process stops responding.
- `blocked_agent_items` counts shell / file / approval attempts Conduix
  refused. It should stay empty.

A Swagger console for trying requests by hand is at
<http://127.0.0.1:8766/docs>.

---

## 3. Endpoints

| Method | Path                    | Use it for |
| ------ | ----------------------- | ---------- |
| POST   | `/v1/responses`         | **Recommended.** OpenAI Responses API |
| POST   | `/v1/chat/completions`  | OpenAI Chat Completions, for older clients and tools |
| POST   | `/v1/images/generations` | OpenAI Images API: generate an image (§8) |
| POST   | `/v1/audio/speech`      | OpenAI text-to-speech, experimental and off by default (§16) |
| POST   | `/v1/audio/transcriptions` | OpenAI speech-to-text, experimental and off by default (§17) |
| GET    | `/v1/models`            | Models your plan can use |
| GET    | `/v1/models/{id}`       | One model, with its supported `effort` values |
| POST   | `/v1/sessions`          | Create a server-side conversation → `{session_id}` |
| GET    | `/v1/sessions`          | List active sessions |
| DELETE | `/v1/sessions/{id}`     | End a session |
| GET    | `/health`               | Liveness, login status and plan usage |
| GET    | `/docs`                 | Swagger UI |

---

## 4. Quick start

### Python (`openai` SDK)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8766/v1", api_key="not-used")

r = client.responses.create(
    model="gpt-6-astra",
    input="Say hi in three words.",
)
print(r.output_text)
```

### TypeScript (`openai` SDK)

```ts
import OpenAI from "openai";

const client = new OpenAI({ baseURL: "http://127.0.0.1:8766/v1", apiKey: "not-used" });

const r = await client.responses.create({
  model: "gpt-6-astra",
  input: "Say hi in three words.",
});
console.log(r.output_text);
```

### curl

```bash
curl http://127.0.0.1:8766/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-6-astra", "input": "Say hi in three words."}'
```

### Chat Completions (for tools that only support this endpoint)

```python
c = client.chat.completions.create(
    model="gpt-6-astra",
    messages=[
        {"role": "system", "content": "You are terse."},
        {"role": "user", "content": "Say hi in three words."},
    ],
)
print(c.choices[0].message.content)
```

---

## 5. Streaming

Set `stream=True`. Conduix sends real token-by-token deltas, JSON mode
included (§9). Expect roughly 3–4 s before the first token at low effort;
after that, tokens arrive quickly. If the client disconnects mid-stream,
Conduix stops the Codex turn so it doesn't keep using your plan quota.

### Responses API

```python
with client.responses.stream(model="gpt-6-astra", input="Count to five.") as s:
    for event in s:
        if event.type == "response.output_text.delta":
            print(event.delta, end="", flush=True)
    final = s.get_final_response()
```

The events follow api.openai.com's order:

| Event | Meaning |
| ----- | ------- |
| `response.created`, `response.in_progress` | Request accepted |
| `response.output_item.added` | An item started: `message`, `reasoning`, `function_call`, `web_search_call` or `image_generation_call` |
| `response.content_part.added` | A message's text part started |
| `response.output_text.delta` | Next chunk of text |
| `response.output_text.done`, `response.content_part.done` | Full text of the part |
| `response.reasoning_summary_part.added`, `response.reasoning_summary_text.delta` / `.done`, `response.reasoning_summary_part.done` | Reasoning summary (§7) |
| `response.function_call_arguments.delta` / `.done` | A function call's arguments (§10) |
| `response.web_search_call.in_progress` / `.searching` / `.completed` | A web search (§11) |
| `response.image_generation_call.in_progress` / `.generating` / `.completed` | An image being generated (§8). The image itself is in the `response.output_item.done` that follows |
| `response.output_item.done` | Item finished |
| `response.completed` | Done. Carries the final `response`, including `usage` |
| `error`, then `response.failed` | The turn failed (see §13) |

Every stream ends with exactly one of `response.completed`,
`response.failed` or `response.incomplete`.

### Chat Completions

```python
stream = client.chat.completions.create(
    model="gpt-6-astra", stream=True,
    messages=[{"role": "user", "content": "Count to five."}],
    stream_options={"include_usage": True},   # optional: a final chunk with usage
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="", flush=True)
```

The stream is a series of `chat.completion.chunk` objects, ending with
`data: [DONE]`. The first chunk carries `role: "assistant"`, and the last
one carries `finish_reason` (`"stop"`, or `"tool_calls"` when the model
called a function, §10). With `include_usage`, one more chunk follows with
empty `choices` and the `usage`. A failure arrives as a `data: {"error":
{...}}` chunk, which the `openai` SDK raises as an exception.

### Raw SSE (Rust, or any HTTP client)

```rust
use eventsource_stream::Eventsource;
use futures::StreamExt;

let body = serde_json::json!({
    "model": "gpt-6-astra",
    "input": "Hello",
    "stream": true
});
let mut events = reqwest::Client::new()
    .post("http://127.0.0.1:8766/v1/responses")
    .json(&body)
    .send().await?
    .bytes_stream()
    .eventsource();

while let Some(ev) = events.next().await {
    let ev = ev?;
    println!("{}: {}", ev.event, ev.data);
}
```

Responses frames carry an `event:` line with the event type. Chat
Completions frames are `data:` only.

---

## 6. Multi-turn conversations

There are three ways to continue a conversation. Pick one.

### A. Resend the whole history (stateless, works like the real API)

Send every earlier turn each time. The server keeps nothing between requests.

```python
history = [{"role": "user", "content": "Remember the number 42."}]
r1 = client.responses.create(model="gpt-6-astra", input=history)

history += [
    {"role": "assistant", "content": r1.output_text},
    {"role": "user", "content": "What number did I tell you?"},
]
r2 = client.responses.create(model="gpt-6-astra", input=history)
```

- Earlier turns reach the model as real user / assistant / system messages,
  not as text pasted into the prompt.
- You can append `r1.output` items directly. Reasoning and
  `web_search_call` items in it are skipped. An `image_generation_call`
  item puts its image back in front of the model (§8).
- `function_call` / `function_call_output` items are accepted too (§10).
- For Chat Completions this is just `messages`.

This is the most robust option: it survives server restarts.

### B. `previous_response_id` (standard Responses API)

Send only the new message, and point at the previous response. The server
keeps the conversation in memory.

```python
r1 = client.responses.create(model="gpt-6-astra", input="Remember the number 42.")
r2 = client.responses.create(
    model="gpt-6-astra",
    input="What number did I tell you?",
    previous_response_id=r1.id,
)
```

- **Branching works.** Two requests can both continue `r1`, and each sees
  only `r1`'s history.
- You can change `instructions`, `model` or `tools` between turns.
- `store: false` keeps a response out of memory, so it can't be continued.
- The server keeps the last 1000 responses (at most 256 MB, since stored
  history can include images). Older ones return **404**; resend the history
  instead (§6A).

### C. `session_id` (Conduix extension)

Create a session explicitly, then send only the new turn each time. This is
useful when you want to name, list, or delete conversations. It works on both
`/v1/responses` and `/v1/chat/completions`.

```python
import httpx

sid = httpx.post("http://127.0.0.1:8766/v1/sessions", json={}).json()["session_id"]

for q in ["Remember the number 42.", "What number did I tell you?"]:
    r = client.responses.create(
        model="gpt-6-astra",
        input=q,
        extra_body={"session_id": sid},   # non-standard field → extra_body
    )
    print(r.output_text)

httpx.delete(f"http://127.0.0.1:8766/v1/sessions/{sid}")
```

`POST /v1/sessions` takes optional defaults: `model`, `effort` and
`instructions`. A request's own `model` / `reasoning.effort` override the
session's. `instructions` are fixed when the session starts. A request that
sends different ones adds them to the conversation as a system message.

Session rules:

- **One request at a time per session.** A second request waits for the first
  one to finish. Use separate sessions to run requests in parallel.
- **Idle sessions expire** after 30 minutes (`CONDUIX_SESSION_IDLE_TIMEOUT_S`).
  There is a cap of 100 sessions at once; the least recently used idle one
  makes room.
- **Sessions can't use tools** (§10). Use §6A or §6B for tool loops.
- **Sessions are kept in memory only.** A server restart loses them, and so
  does any conversation continued with `previous_response_id`.

---

## 7. Models and reasoning effort

List what your plan can use:

```python
for m in client.models.list():
    print(m.id, m.model_extra["efforts"])
```

Each model also reports `is_default`, `default_effort`, `efforts` and
`input_modalities`. Models seen on the current plan:

| Model | Default | Default effort | Supported `effort` |
| ----- | ------- | -------------- | ------------------ |
| `gpt-6.3-astra` | ✅ | low    | low, medium, high, xhigh, max, ultra, persistent |
| `gpt-6.2-sol`   |    | low    | low, medium, high, xhigh, max, ultra |
| `gpt-6.2-astra` |    | low    | low, medium, high, xhigh, max, ultra |
| `gpt-6.1-terra` |    | low    | low, medium, high, xhigh, max, ultra |
| `gpt-6.1-sol`   |    | low    | low, medium, high, xhigh, max, ultra |
| `gpt-6-astra`   |    | low    | low, medium, high, xhigh, max, ultra |
| `gpt-6-sol`     |    | medium | low, medium, high, xhigh, max, ultra |
| `gpt-6-luna`    |    | medium | low, medium, high, xhigh, max |
| `gpt-5.6-luna`  |    | medium | low, medium, high, xhigh, max |

`gpt-6.3-astra` (Codex 0.177.3 and later) is the only model with the
`persistent` effort, and the only one whose `input_modalities` include
`audio`. Conduix doesn't take audio input on the chat routes yet.

If `model` is omitted, the server default is used (`CONDUIX_DEFAULT_MODEL`,
or else Codex's default, `gpt-6.3-astra`). Always check `/v1/models`, because
the list depends on the plan. An unknown model returns **400**.

Set how hard the model thinks with `reasoning.effort`:

```python
r = client.responses.create(
    model="gpt-6-sol",
    input="Prove that sqrt(2) is irrational.",
    reasoning={"effort": "high"},
)
```

For Chat Completions, use `reasoning_effort="high"`. An effort level the model
doesn't support returns **400** (for example `ultra` on `gpt-6-luna`). To avoid
that, offer only the values in the model's `efforts` list from `/v1/models`:

```python
efforts = {m.id: m.model_extra["efforts"] for m in client.models.list()}
# efforts["gpt-6-luna"] == ["low", "medium", "high", "xhigh", "max"]
```

Higher effort means slower responses and more of your plan quota used.

**Reasoning summaries.** You can ask for them with
`reasoning={"effort": "high", "summary": "auto"}` (or `"concise"` /
`"detailed"`). They come back as `reasoning` items in `output`. They only
appear when the model actually reasons: at low effort, or on an easy
question, there may be none. A hard problem at high effort can produce dozens
of short reasoning items. Chat Completions never returns reasoning.

---

## 8. Images

Send images as **base64 data URLs**. All current models accept image input.

```python
import base64

b64 = base64.b64encode(open("chart.png", "rb").read()).decode()

r = client.responses.create(
    model="gpt-6-astra",
    input=[{
        "role": "user",
        "content": [
            {"type": "input_text", "text": "What does this chart show?"},
            {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"},
        ],
    }],
)
```

For Chat Completions, use `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`.

**`https://` image URLs are rejected with 400** (`invalid_image_url`).
Download the image and send it as a data URL instead.

- Types: PNG, JPEG, GIF, WebP. Up to 20 MB per image.
- Images can only be in `user` messages. `file_id` images are not supported.
- Images in earlier turns are remembered: in resent history, with
  `previous_response_id`, and in sessions.
- Sending an image to a model without image input returns **400**.

### Generating images

Images are generated on your ChatGPT plan by Codex's built-in image tool.
There are two ways to ask for one. Either way the image comes back as
**base64 PNG**, and takes about 20–30 seconds.

**Images API**, for a single image from a prompt:

```python
import base64

img = client.images.generate(
    model="gpt-image-1",                      # accepted; see the notes below
    prompt="A watercolor fox in a snowy forest.",
    size="1536x1024",                         # optional hint
)
open("fox.png", "wb").write(base64.b64decode(img.data[0].b64_json))
print(img.data[0].revised_prompt, img.size)
```

**Responses API**, when images are part of a conversation:

```python
tools = [{"type": "image_generation"}]

r1 = client.responses.create(model="gpt-6-astra", tools=tools,
                             input="Draw a blue square on a white background.")
image = next(o for o in r1.output if o.type == "image_generation_call")
open("square.png", "wb").write(base64.b64decode(image.result))

# Follow up: the model still has the image, so it can change it.
r2 = client.responses.create(model="gpt-6-astra", tools=tools, previous_response_id=r1.id,
                             input="Make the square red instead.")
```

- The `image_generation_call` item has `result` (the image), `revised_prompt`
  (what the image tool was actually asked for), `output_format` (`png`) and
  `size`.
- The model decides when to use the tool. A request that isn't about an
  image gets a normal text answer.
- The response may end with a `message` item whose text is empty. Read the
  image from the `image_generation_call` item.

**Continuing with an image.** All three stateless forms work:

- `previous_response_id`, as above.
- Resend the history with `r1.output` in it (§6A).
- OpenAI's "edit this one" form, naming an earlier image by id:
  ```python
  r2 = client.responses.create(model="gpt-6-astra", tools=tools, input=[
      {"role": "user", "content": "Make the square red instead."},
      {"type": "image_generation_call", "id": image.id},
  ])
  ```
  The id is looked up among the stored responses, so this needs the first
  response to have been stored (the default) and the server not restarted.
  Otherwise it returns **400** `image_not_found`; send the item with its
  `result` instead.

An earlier image reaches the model as an image message marked as generated
by the assistant, so a later request can ask about it even without the tool.

**Notes and limits:**

- **One image per request.** `n` above 1 returns **400**.
- **Base64 only.** `response_format: "url"` returns **400**.
- **No streaming on the Images API** (`stream: true` returns **400**). On the
  Responses API the stream reports progress (§5); there are no partial
  images.
- **`model` on the Images API** names an image model in OpenAI's API. Here it
  can't be chosen: any value is accepted. If it names one of your plan's chat
  models, that model writes the image request; otherwise the default does.
- **Size, quality and background can't be enforced**, because the model
  writes the image request itself. The Images API passes `size` and
  `background` to it as a hint (a requested `1536x1024` came back at exactly
  that size in testing). On the Responses API the tool's options are
  ignored: put what you want in the prompt.
- **It uses your plan's usage limit.** Images count against the same usage
  window that `/health` shows, and an image costs more of it than a text
  turn. When the limit is reached, the Images API returns **429** with the
  reset time; on the Responses API the item comes back with
  `status: "failed"`. This case is built from Codex's protocol types and
  tested offline; it has not been seen live.
- **Not on Chat Completions** (it has no image output), and not together
  with `session_id`.
- **No usage on the Images API.** `usage` is omitted there. On the Responses
  API it counts the chat model's tokens; a generated image adds roughly 2k
  input tokens, because the model looks at what it made.

---

## 9. Structured output (JSON schema and JSON mode)

```python
r = client.responses.create(
    model="gpt-6-astra",
    input="Extract: 'Alice is 31 and lives in Kyiv.'",
    text={"format": {
        "type": "json_schema",
        "name": "person",
        "schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "city": {"type": "string"},
            },
            "required": ["name", "age", "city"],
            "additionalProperties": False,
        },
        "strict": True,
    }},
)
```

`r.output_text` is then a JSON string matching the schema. For Chat
Completions, use `response_format={"type": "json_schema", "json_schema":
{"name": ..., "schema": ...}}`.

An invalid schema returns **400** `invalid_json_schema`, with the upstream
message. Two rules to know:
- **Schemas must be strict** (`additionalProperties: false` on every object).
  The upstream API rejects anything looser.
- **A schema that only allows an empty object is rejected up front.** That's
  Conduix's own check: the model never finishes such a reply.

### JSON mode

`text={"format": {"type": "json_object"}}` (Chat Completions:
`response_format={"type": "json_object"}`) asks for a JSON object without a
fixed schema:

```python
import json

r = client.responses.create(model="gpt-6-astra", text={"format": {"type": "json_object"}},
                            input="Give me three fun facts about octopuses.")
facts = json.loads(r.output_text)   # e.g. {"facts": [...]}
```

It works differently from api.openai.com:
- **Instructed, not guaranteed.** Codex can't express "any JSON object" as a
  schema, so Conduix tells the model, for that turn only, to answer with one
  JSON object. It then strips any markdown code fences. In testing every
  reply parsed, but it isn't guaranteed like `json_schema` is. Parse
  defensively, or use `json_schema` when the shape is known.
- **Streams normally.** Fences are stripped as the text streams, so deltas
  arrive token by token and add up to exactly the final text. Only a few
  characters at the very start, and a trailing run of backticks or spaces,
  wait until it's clear they're not part of a fence.

---

## 10. Function tools

Declare functions as usual. When the model calls one, the response ends with
a `function_call` item. Run it and send the result back.

### Responses API

```python
import json

tools = [{"type": "function", "name": "get_weather", "description": "Current weather for a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                         "required": ["city"]}}]

def get_weather(city):
    return json.dumps({"city": city, "temp_c": 17, "sky": "cloudy"})

r = client.responses.create(model="gpt-6-astra", input="Weather in Kyiv?", tools=tools)
while calls := [o for o in r.output if o.type == "function_call"]:
    r = client.responses.create(
        model="gpt-6-astra", tools=tools, previous_response_id=r.id,
        input=[{"type": "function_call_output", "call_id": c.call_id,
                "output": get_weather(**json.loads(c.arguments))} for c in calls],
    )
print(r.output_text)
```

Instead of `previous_response_id`, you can also resend the whole history
with the `function_call` and `function_call_output` items in it (§6A).

### Chat Completions

```python
tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}]

messages = [{"role": "user", "content": "Weather in Oslo?"}]
while True:
    choice = client.chat.completions.create(
        model="gpt-6-astra", tools=tools, messages=messages).choices[0]
    if choice.finish_reason != "tool_calls":
        break
    messages.append(choice.message.model_dump(exclude_none=True))
    for tc in choice.message.tool_calls:
        messages.append({"role": "tool", "tool_call_id": tc.id,
                         "content": get_weather(**json.loads(tc.function.arguments))})
print(choice.message.content)
```

When streaming, the call arrives as `delta.tool_calls` chunks (id and name
first, then the arguments), and the stream ends with `finish_reason:
"tool_calls"`.

### Rules

- **Send the same `tools` on every request of the loop.**
- **One function call comes back per response.** A model that wants several
  calls makes them over successive round trips. Handle every
  `function_call` in `output` anyway.
- **Unknown call ids are rejected.** A `function_call_output` whose
  `call_id` doesn't match an earlier call returns **400**.
- **`tool_choice`:** `"none"` turns tools off. `"required"` and forcing a
  specific function can't be enforced and behave like `"auto"`.
- **No sessions:** tools can't be combined with `session_id` (400).
- **Other hosted tools return 400:** file search, code interpreter, MCP and
  computer use. Function names must match `[A-Za-z0-9_-]{1,64}`.
- **Reasoning doesn't carry over:** the model's hidden reasoning isn't kept
  across a tool call. This is the same as OpenAI's stateless function
  calling.

---

## 11. Web search

```python
r = client.responses.create(model="gpt-6-astra", tools=[{"type": "web_search"}],
                            input="What is the latest stable Python release?")
print(r.output_text)
```

- The answer cites its sources as markdown links.
- `output` includes `web_search_call` items, with `search`, `open_page` or
  `find_in_page` actions.
- `web_search_preview` works too.
- For Chat Completions, pass `web_search_options={}`.
- Extra options on the tool or in `web_search_options` (`search_context_size`,
  `user_location`, ...) are accepted and ignored, so you don't need to strip
  them.
- You can combine web search with function tools in one request.

Searches run live by default. The server operator can set
`CONDUIX_WEB_SEARCH_MODE=cached` to use Codex's search cache instead. Without
the tool, the model has no web access.

---

## 12. Usage and token counts

Each response carries OpenAI-style `usage`:

```json
"usage": {
  "input_tokens": 4481,
  "input_tokens_details": { "cached_tokens": 4224, "cache_write_tokens": 0 },
  "output_tokens": 47,
  "output_tokens_details": { "reasoning_tokens": 34 },
  "total_tokens": 4528
}
```

- **Chat Completions naming:** the same numbers appear as `prompt_tokens`,
  `completion_tokens`, `prompt_tokens_details.cached_tokens` and
  `completion_tokens_details.reasoning_tokens`.
- **Every model call is counted.** A turn that calls a tool or searches the
  web makes several model calls, and `usage` covers all of them.
- **Expect about 4.4k input tokens even for "hi".** That is Codex's own fixed
  prompt overhead. Much of it is cached (`cached_tokens`).
- **Plan limits, not money.** The counts are real, but they count against
  your plan's usage limits, not a dollar bill. `GET /health` shows how much
  of the usage window is used.

---

## 13. Errors

Errors use OpenAI's error envelope:

```json
{ "error": { "type": "rate_limit_exceeded", "message": "...", "param": null, "code": "usage_limit_exceeded" } }
```

| Status | `code` | Meaning | What to do |
| ------ | ------ | ------- | ---------- |
| 400 | `unsupported_value`, `model_not_found`, `invalid_json_schema`, `context_length_exceeded`, ... | Bad request: unsupported `effort`, unknown model, invalid schema, unknown tool `call_id`, conversation too long | Fix the request; `param` names the field |
| 400 | `invalid_image_url`, `unsupported_image_media_type`, `invalid_base64_image`, `image_too_large`, `empty_image_file` | Bad image (§8) | Send a valid base64 data URL |
| 400 | `image_not_found` | An `image_generation_call` named by `id` isn't among the stored responses (§8) | Send the item with its `result` |
| 401 | `codex_unauthorized` | Codex's login is no longer valid | Server operator runs `codex login` |
| 404 | `not_found` | Unknown `session_id` / `previous_response_id` / model (expired or server restarted) | Start a new conversation, or resend the history (§6A) |
| 429 | `usage_limit_exceeded` | **Plan usage limit reached** (also when it is reached while generating an image, §8). The message says when it resets; `retry-after` is set and `x-should-retry: false` stops the `openai` SDK retrying | Wait for the reset; retrying won't help |
| 429 | `rate_limit_exceeded` | Transient rate limit | Retry with backoff (the `openai` SDK does this automatically) |
| 503 | `server_overloaded`, `codex_unavailable`, `session_limit` | Upstream overloaded, the Codex process died, or all 100 sessions are busy | Retry; for `codex_unavailable`, restart Conduix |
| 500 / 502 | `server_error`, `upstream_error` | Codex failed during the turn | Retry once; if it persists, check server logs |
| 502 | `no_image_generated` | Images API: the model answered without generating an image (the message carries what it said, e.g. a refusal). `x-should-retry: false` | Change the prompt |

**While streaming**, a failure never drops the connection:

- **Responses API:** an `error` event, then `response.failed`, whose
  `response.error` carries the details. Always handle the `error` event.
- **Chat Completions:** a `data: {"error": {...}}` chunk, then `[DONE]`.
  The `openai` SDK raises it as an exception.

---

## 14. What is ignored or not supported

| Parameter / feature | Behaviour |
| ------------------- | --------- |
| `temperature`, `top_p`, `stop`, `max_output_tokens`, `max_tokens`, `seed`, `user`, `parallel_tool_calls`, `logprobs` | Accepted and **ignored**: Codex has no setting for them |
| `metadata` | Echoed back in the response |
| `n` > 1 (Chat Completions) | 400 |
| `text.format` / `response_format` `json_object` | Supported, but instructed rather than guaranteed (§9, "JSON mode") |
| `tool_choice` `"required"` or a named function | Behaves like `"auto"` |
| Web search citations | Markdown links in the text; no `url_citation` annotations |
| `input_file` parts (documents as files) | 400. For citable text documents use the `x_document` extension (`docs/conduix/RAG_INTEGRATION.md` §2.0) |
| Web search options (`search_context_size`, `user_location`) | Accepted and ignored |
| Other hosted tools (file search, code interpreter, MCP, computer use) | 400 |
| Tools together with `session_id` | 400 |
| Legacy function calling (Chat Completions) | `function_call` / `role: "function"` messages return 400, and a `functions` parameter is ignored; use `tools` |
| `https://` image URLs, `file_id` images | 400 |
| Image generation options (`size`, `quality`, `background`, image `model`, ...) | Can't be enforced. Ignored on the Responses tool; the Images API passes `size` and `background` as a hint (§8) |
| Images API `n` > 1, `response_format: "url"`, `stream: true` | 400 |
| Image generation on Chat Completions or with `session_id` | 400 |
| Speech `stream_format: "sse"`, unknown voice names | 400; OpenAI voice names map to the default voice (§16) |
| Transcription `stream: true`, `temperature`, `include[]`, `chunking_strategy` | `stream` is a 400; the rest are ignored (§17) |
| Embeddings, translation, audio input to chat turns, image edits and variations (`/v1/images/edits`, ...), files, Assistants, batch | Not available |
| Parallel requests on one session | Queued, one at a time |

The model has **no access** to your files or shell, and no network access
beyond the web search you enable. Conduix runs Codex in a locked-down mode:
- Approvals are declined.
- The sandbox is read-only, in an empty workspace.
- Codex's own agent tools are off.

---

## 15. Tips

- **Pick the right multi-turn style.** Use §6A for full control and
  resilience to server restarts. Use §6B or §6C to send fewer tokens per turn.
- **Run requests in parallel across sessions**, not within one.
- **Reuse one client object.** Conduix keeps one Codex process for all
  requests, so there is no per-request startup cost.
- **Keep effort low for chat.** Raise it only when the task needs it, because
  it costs both latency and plan quota.
- **Build pickers from `/v1/models`.** It has the plan's real model list and
  each model's valid efforts, so a UI never offers a combination that fails.
- **Prefer the Responses API.** Everything works on both endpoints, but the
  Responses API also returns reasoning summaries and `web_search_call` items.
- **Keep tool loops short.** Every tool round trip is another request, and the
  history is replayed each time.
- **It runs alongside Conduit.** Conduit (Claude, Anthropic API) is on `:8765`
  and Conduix (OpenAI API) is on `:8766`.

---

## 16. Speech output (experimental)

`/v1/audio/speech` turns text into audio on your ChatGPT plan. It is **off by
default**. To turn it on, install the voice extra and start Conduix with
`CONDUIX_SPEECH=1`:

```powershell
conda run -n conduix pip install -e ".[voice]"
$env:CONDUIX_SPEECH = "1"; .\start_app.ps1
```

```python
speech = client.audio.speech.create(
    model="gpt-4o-mini-tts",          # accepted and ignored
    voice="juniper",                  # a realtime voice, see below
    input="Hello from Conduix. This is a speech test.",
    response_format="mp3",            # mp3 (default), opus, aac, flac, wav, pcm
)
speech.write_to_file("hello.mp3")
```

**How it works.** Codex has no text-to-speech model, but it does have a
realtime voice. Each request opens a voice session over WebRTC, asks the
voice to read the text word for word, records it, and closes the session.
Long input is split at sentence ends into chunks of about 250 characters,
one voice turn each.

**The transcript is checked.** The voice is a conversational model asked to
read, so it could paraphrase or add words. Conduix compares each chunk's
transcript with the chunk, tries once more on a mismatch, and otherwise
returns **502** `speech_mismatch` rather than audio that says something
else.

**Notes and limits:**

- **Slow to start.** Each request spends about 7 seconds setting up the
  session before the voice speaks. A short phrase takes about 13 seconds in
  all; 330 characters took about 35.
- **One request at a time.** Concurrent requests wait their turn.
- **Voices.** Use one of the realtime voices: `juniper`, `maple`, `spruce`,
  `ember`, `vale`, `breeze`, `arbor`, `sol`, `cove`, `aube`, `bubbie`,
  `haetsal`, `hanul`, `himari`, `leher`, `miko`, `neer`, `porto`, `rindo`,
  `rio`, `rivage`, `selva`, `sonna`, `tinta`, `viola`. OpenAI's voice names
  (`alloy`, `marin`, ...) are accepted and use `CONDUIX_SPEECH_VOICE`
  (`cove`). Any other name returns **400**. The `x-conduix-voice` response
  header says which voice spoke.
- **`instructions` and `speed` are hints.** They are passed to the voice as
  directions ("speak slowly"); the audio isn't time-stretched.
- **Audio format.** 24 kHz mono. `pcm` is raw 16-bit little-endian samples;
  `opus` comes in an Ogg container.
- **No streaming.** `stream_format: "sse"` returns **400**. The audio comes
  back whole.
- **Input** up to 4096 characters, as on OpenAI.
- **Errors.** Turned off returns **501** `speech_disabled`, and a missing
  voice extra returns **501** `speech_unavailable`. A failed voice session
  returns **502** `speech_failed`, or **429** if the plan's usage window is
  full. A session that doesn't start in time returns **504**
  `speech_timeout`. None of these are retried by the SDK.
- **It uses your plan's usage limit**, like any other request. How much a
  second of speech costs hasn't been measured.
- **Experimental.** It relies on an experimental Codex protocol, so a Codex
  update can break it. When that happens it fails with one of the errors
  above, never with silent audio.

---

## 17. Transcription (experimental)

`/v1/audio/transcriptions` turns speech into text on your ChatGPT plan. Like
speech output it is **off by default**: install the voice extra and start
Conduix with `CONDUIX_TRANSCRIPTION=1` (both can be on at once).

```powershell
conda run -n conduix pip install -e ".[voice]"
$env:CONDUIX_TRANSCRIPTION = "1"; .\start_app.ps1
```

```python
with open("meeting.mp3", "rb") as f:
    t = client.audio.transcriptions.create(model="whisper-1", file=f)   # model is ignored
print(t.text)

# Segments and word timings
with open("meeting.mp3", "rb") as f:
    v = client.audio.transcriptions.create(
        model="whisper-1", file=f, response_format="verbose_json",
        timestamp_granularities=["word", "segment"],
        language="en", prompt="Conduix, WebRTC",   # hints for the listener
    )
for w in v.words:
    print(w.word, w.start, w.end)
```

**How it works.** The upload is decoded, then played into a realtime voice
session's microphone **in real time**, and what the voice heard becomes the
transcript. It is the same session speech output uses, listening instead of
talking.

**Formats:** `json` (default, `{"text", "usage": {"type": "duration",
"seconds"}}`), `text`, `verbose_json`, `srt`, `vtt`. `verbose_json` has
`duration`, one segment per stretch of speech, and with
`timestamp_granularities=["word"]` a `words` list. `language` is your
`language` value or `"unknown"`; the score fields (`avg_logprob`, ...) are 0.

**Input:** any format FFmpeg reads (mp3, mp4/m4a, wav, webm, ogg/opus,
flac, ...), up to 25 MB and `CONDUIX_TRANSCRIPTION_MAX_SECONDS` (600 s).

**Notes and limits:**

- **Real time.** A recording takes its own length to transcribe, plus about
  10 seconds: 4.5 s of audio took ~13 s, 20.8 s took ~30 s. One voice
  request (speech or transcription) runs at a time.
- **Accuracy.** Clear speech came back word for word. Names and made-up
  words get misheard ("Conduix" came back as "Can Duix"), and the same clip
  can come back slightly differently on another run. `prompt` and `language`
  are passed to the listener as hints; how much they help is untested.
- **Timings are approximate:** 200 ms resolution, aligned to where speech
  starts in your file. Loud non-speech before the first word (music, noise)
  can throw them off.
- **Silence** returns `{"text": ""}`, not an error.
- **No streaming** (`stream: true` returns **400**), no translation endpoint,
  no language detection, no confidence scores.
- **Errors.** Turned off returns **501** `transcription_disabled`, and a
  missing voice extra returns **501** `transcription_unavailable`. A file
  that won't decode returns **400** `invalid_audio`. Session failures are
  the same as speech's (**502** `speech_failed`, **504** `speech_timeout`,
  **429** when the plan's usage window is full).
- **Experimental**, like speech: it relies on an experimental Codex protocol.
