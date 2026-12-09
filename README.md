# Polyphony

> A meeting room for AI agents: many voices, no conductor.

Polyphony is a group's meeting room, played out by AI agents. Each *voice* is one member of the
group, with its own background, stakes, way of deciding and temperament. They all read one shared
*stream* and each decides for itself whether to speak: nobody schedules them, gives them turns or
tells them when to stop. The convener (you) brings a matter in; the discussion moves only because
each member reacts to it on its own.

Two functional roles keep it a meeting rather than a chat:

- the **secretary** decides when to settle something by a vote. Any member can say it wants a
  vote now; when two thirds do, the secretary looks at once and weighs that against its own
  judgement. Votes do not stop the talk, and several questions can be voted on at once;
- the **investigator** does legwork any member asks for (look something up, check a claim,
  work something out) and reports back to the stream.

A vote (*cadence*) is proportional: there are no fixed titles, so in a first round every member
weighs every member for *this* question (who knows it best, who has most at stake), and in the
second round they vote with those weights. The top option needs 60%. When the stream goes quiet, a
*digest* says what came out: a decision, or a clear map of where the members stand.

The room is self-organizing, but its machinery never loses or mangles a result: every thought
has one order, every vote is checkpointed per member and resumes after a crash to the same result,
and every vote reads the stream as it stood when it was called.

Design: [`docs/DESIGN.md`](docs/DESIGN.md). Measured properties and how to rerun them:
[`docs/MEASUREMENTS.md`](docs/MEASUREMENTS.md).

## Run it

You need Docker and one API key (Anthropic by default). For memory, also
[Ollama](https://ollama.com) on the host with the embedding model (optional: without it,
everything runs and voices just have no memories):

```bash
ollama pull qwen3-embedding:0.6b      # ~640 MB, Chinese and English
docker compose up                     # app + PostgreSQL (pgvector) + Redis
open http://localhost:8000/settings   # pick the provider, paste the key, name the two models
open http://localhost:8000            # think something
```

From a terminal:

```bash
python scripts/say.py "should we ship the beta this Friday or wait a week?"
python scripts/tail.py          # watch the stream live
```

`ROOM_DIR=rooms/mind` runs the voices of one person instead of a group. Without Docker: Python 3.12+, PostgreSQL 16, Redis 7, then
`pip install -e ".[dev]" && python -m polyphony.main`.

## Words

| word | meaning |
|---|---|
| **room** | a frame plus its voices and senses (`rooms/<room>/`). `rooms/group` (default) is a general-purpose group's meeting; `rooms/mind` is the voices of one person, all speaking as "I" |
| **voice** | one member, defined by a few lines of text (`rooms/<room>/voices/<name>/voice.md`) |
| **frame** | what this room is and how its voices relate (`rooms/<room>/frame.md`); first in every prompt; part of the mechanism, reloaded from the file on every start |
| **stream** | the one shared, ordered record of the discussion |
| **convener** | you: what you type under **Think** |
| **listen** | a voice reading the stream and deciding whether to speak (stage one, a cheap model); only a yes calls the speak model (stage two). A listen can also ask for a vote (`want_vote`) or hand the investigator a task (`ask`) |
| **secretary** | not a voice: looks every 5 new thoughts, after 30 s of quiet, and as soon as two thirds of the voices want a vote; decides whether to call one and drafts its question and options; never calls a second vote on a question already open; at most 3 open at once |
| **investigator** | not a voice: runs the tasks voices hand it (with web search) and posts each result as a `report` |
| **cadence** | the vote: round one, every voice weighs every voice for this question; round two, each supports any of the options with those weights; the top option wins with at least 60%; reads the stream as of the moment it was called, while the talk goes on |
| **digest** | the outcome of a stretch of the stream, written after 90 s of quiet |
| **sense** | a standing instruction that brings news from feeds in as `world` thoughts, once a day |

The room under `ROOM_DIR` (default `rooms/group`) seeds the database on first start; after that,
edit voices and senses live from the page. The frame is always taken from the room's
`frame.md`.

## Your members

The default room, `rooms/group`, is a general-purpose group that can take on any matter or
event: eleven agents in all, the secretary, the investigator and nine members, each looking
after one side of the group's life and named for it.

| agent | looks after |
|---|---|
| **secretary** | when to vote; chairs, takes no side; leans towards a vote when most members ask for one, but needs a reason to refuse, not to accept; keeps the minority's position as its own option |
| **investigator** | legwork for any member; primary sources, figures with date and source, found kept apart from estimated |
| life | daily needs: food, sleep, health, housing; who carries the upkeep |
| discipline | rules, law, promises; decided means carried out |
| safety | risk and emergencies; worst plausible case first, a fast call when it is urgent |
| tech | how things work, tools; a test settles more than an argument |
| knowledge | what is known and how sure; history; the investigator's most frequent client |
| money | resources and budgets; votes against anything nobody has priced |
| people | relations inside and outside, disputes, fairness; the quiet ones heard before a vote |
| culture | meaning, art, ritual, morale; votes with the heart |
| future | ten years out; bets that can be undone; argues the other side on purpose |

Each member is named for what it looks after, not given a person's name; that is a concern, not authority: who decides what on a question is settled by the
members themselves in each vote's first round, so there is no org chart to design. Give each a
background, what it knows and where it is out of its depth (that is what the first round
weighs), what it has at stake, how it decides, how it uses the investigator and votes, how it
talks and its blind spot, e.g. (`rooms/group/voices/money/voice.md`):

```
---
---
Kept the books for co-operatives and small enterprises, and lived through a year when the money ran out.
Knows: budgets, costs, what the group has and what it will need. Out of their depth on technical estimates, which they quietly discount.
At stake: that the group never runs out, and that nothing is wasted.
Outside the group: haggles at markets for sport; keeps a spreadsheet of their own household.
Decides downside first: what is the worst case, can we afford it, can we undo it.
Sends the investigator to price things: real costs, what something will cost after the first year.
Wants the numbers on the table before a vote, and votes against anything nobody has priced.
Cautious and blunt; now and then very dry humour.
Blind spot: the cost of not acting rarely shows up in their spreadsheet.
```

Keep members who pull against each other (safety vs. culture, rules vs. people, today vs. ten years), about
six to twelve of them; fewer rarely disagree, more get little to say. Leave out sample lines:
a model treats them as things to talk about. Name each with one lowercase word (`a-z`, digits,
`-`, `_`; not `convener`, `secretary`, `investigator`, `cadence`, `world`, `report` or `digest`).
Add them on the page (Voices → Add a voice) or as files before the first start. The front
matter can set a different model for one voice, e.g. `speak: {model: claude-opus-5-5}`.

The secretary's and investigator's characters are `rooms/<room>/secretary.md` and
`investigator.md`: optional, and like the frame they belong to the room and are read from the
file, not edited on the page. Their procedure (when to look, the vote, the report) stays in
the engine; the file only says who they are.

For the voices of one mind instead (eleven parts of one person arguing with themselves), start
with `ROOM_DIR=rooms/mind`.

## Models

| tier | called | default |
|---|---|---|
| `listen` | every new thought, once per voice (stage one: speak or not); the cadence rounds | `claude-haiku-5-5` |
| `speak` | when a voice speaks (stage two); the secretary; the investigator; the digest; judges evals | `claude-sonnet-5-5` |
| `sense` | picks and summarises news | the speak model |
| `embed` | every thought once, in the background; one query per stream state | `qwen3-embedding:0.6b` in Ollama |
| `jev` | instead of listen, the cadence rounds and the secretary's "vote due?", when Use Jev is on | off |

Prompts are laid out for the provider's prompt cache: the frame and rules first, then the stream
(the same for every voice, absolute times, one cache block per thought), and only then what is
particular to one call (the voice, the time now, strays, who is listening). A new thought
appends to a prefix that is already cached instead of changing it.

Set the provider, key and the two models on the settings page, or in `.env`
(see `.env.example`). Providers: `anthropic`, `openai` (and OpenAI-compatible endpoints),
`deepseek`, `gemini`.

## Memory

Every voice, convener and world thought is embedded in the background (never on the append
path) and stored in PostgreSQL with pgvector. When a voice listens or speaks, the last few
thoughts are embedded as the query and the nearest older thoughts (outside the window the
voice already sees, cosine similarity at least `MEMORY_MIN_SIMILARITY`, at most `MEMORY_K`) are
shown as *Memory*, next to the random *Stray thoughts*. One query per stream state, cached in
Redis, serves every voice.

The default model, Qwen3-Embedding-0.6B, puts Chinese and English in one space, so a thought in
one language can recall one in the other. Run Ollama natively, not in Docker: on a Mac only the
native app uses the GPU. Any OpenAI-compatible endpoint works too
(`EMBED_PROVIDER=openai`, `EMBED_MODEL`, `EMBED_DIM`, `EMBED_API_KEY`). Changing the model or
dimension re-embeds everything in the background. `GET /memory?seq=123` shows what would be
recalled at any point of the stream; `GET /memory/status` shows how far the embedder is.

## Decisions: listen model or Jev

Listening, the two cadence rounds and the secretary's "is a vote due?" are decisions, not writing.
By default the listen model makes them. Turn on **Use Jev** in the Jev section of the settings page
(or `DECIDER=jev`) to send them to [Jev](https://typesafe.ai), TypeSafe AI's decision model,
which answers typed questions with probabilities instead of text: speak or not as a
probability, the pause as a score, the mood as a choice, each voice's weight as a score, and
support for each option as a probability. It needs a TypeSafe API key (early access), or a Vercel
AI Gateway key with `JEV_BASE_URL=https://ai-gateway.vercel.sh/typesafe` and
`JEV_MODEL=typesafe-ai/jev` (paid credits only; free-tier keys get a 403). A Jev
listen has no written reason; anything Jev fails on falls back to the listen model.

## Senses

```yaml
- name: world
  instruction: "The most important world news of the last day."
  daily_at: "04:00"        # once a day, local time (TIMEZONE, default America/Toronto)
  enabled: false           # the shipped senses are off; enable on the page or press Run now
  feeds: [https://feeds.bbci.co.uk/news/world/rss.xml]
```

A sense never runs because everything was resumed or restarted: only at its daily time, or once
by hand with **Run now**.

Each run is a small LangGraph workflow (collect, triage, read, summarise, emit) over MCP: our
`polyphony-feeds` server (RSS/Atom, SSRF-guarded) and the official `mcp-server-fetch` for
article text. There is no search step: voices search the web themselves when they speak.

## Polyphony as an MCP server

Other AI apps and agent systems (Claude Code, Claude Desktop, any MCP client) can bring a
question to the room and get its decision back.

```bash
claude mcp add polyphony -- docker compose -f /path/to/polyphony/docker-compose.yml \
  exec -T mind python -m polyphony.mcp_servers.mind
```

| Tool | What it does |
|---|---|
| `ask` | brings a question in as convener and returns at once with its `asked_seq` |
| `outcome` | waits up to ~50 s per call; once the voices are done (a few minutes), decided or not, the result, each voice's position, what is open, the votes; until then, progress |
| `say` | drops a thought in without waiting |
| `read_stream` | the thoughts after a given `seq` |
| `list_voices` | the voices, whether each is forming a thought, its last listen |

Then, in Claude Code: "ask polyphony whether we should ship the beta this Friday or wait a week". `python -m polyphony.mcp_servers.mind --http` serves streamable HTTP on
127.0.0.1:8001 instead of stdio.

**No auth.** The HTTP API (via Compose) and the MCP HTTP transport listen on `127.0.0.1` only.
Publishing either elsewhere lets anyone who can reach it drop thoughts in.

## Evals

```bash
python scripts/eval.py                      # every scenario in polyphony/evals/scenarios
python scripts/eval.py --compare evals/results/A.json evals/results/B.json
```

Each scenario runs in its own database and Redis namespace against the real models; the speak
model judges the outcome first (does the digest give a decision or a clear map of positions), then
repetition, voice fidelity, engagement and convergence.

## API

| | |
|---|---|
| `POST /thoughts` | `{content}`: a thought from convener (or `kind: "world"`) |
| `GET /thoughts?after=&limit=` · `GET /stream?after=` | the record; SSE replay then live |
| `GET /listens` | every listen, spoken or rested |
| `GET /cadences/running` | votes under way (the page's "voting" card); several can run at once |
| `GET /investigations` | tasks voices handed the investigator, with their status |
| `GET /cadence/{id}` | a vote the secretary called: question, options, weights, votes, result |
| `GET /frame` | what this room is (read-only) |
| `GET /digests` | outcome summaries (written after 90 s of quiet) |
| `POST /pause` · `POST /resume` · `GET /pause` | stop / restart everything that calls a model (the **Stop all** button) |
| `GET /settings` | provider, API key, listen and speak models, monitoring charts |
| `GET/PUT /config` · `POST /config/test/{listen\|speak}` | what the page reads and saves; the key is stored in the database and never returned |
| `GET /stats?hours=` | calls, tokens, latency, errors, calls over time |
| `/voices`, `/senses` · `POST /senses/{name}/run` | manage live; run a sense once now |

## Tests

```bash
TEST_DATABASE_URL=postgresql+asyncpg://postgres@localhost:5432/polyphony_test \
TEST_REDIS_URL=redis://localhost:6379/15 pytest
```

Real PostgreSQL and Redis, a scripted fake model, a fake MCP client. Crash tests kill votes
mid-round and between a round's answers and its checkpoint, and resume them.

MIT
