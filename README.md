# support-agent

[![CI](https://github.com/niraev/support-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/niraev/support-agent/actions/workflows/ci.yml)

A support assistant for a made-up pay-later service called Fourfold. It answers from the help pages and names its source, looks up the customer's own orders, and hands over to a person when a person is needed.

Python, the Claude API, and tools over [MCP](https://modelcontextprotocol.io). Order data can come from my Go service, [go-installments-api](https://github.com/niraev/go-installments-api).

```mermaid
flowchart LR
    U[Customer] --> A[Agent loop]
    A <--> C[Claude API]
    A <-->|MCP| S[Tool server<br/>one per signed-in customer]
    S --> H[search_help<br/>37 help sections]
    S --> O[get_order<br/>go-installments-api]
    S --> P[request_human]
    A --> V{Every cited section<br/>was really found?}
    V -->|yes| U
    V -->|no| R[Answer is thrown away]
```

## What it takes care of

- **Made-up sources.** The model returns its answer and a list of section ids. Code compares the ids with what the search really returned. If one was never found, the customer gets "I can't give you a reliable answer" instead of the text.
- **Other customers' data.** The customer id comes from the sign-in. No tool has an argument for it, so no message can talk the model into another account. An order of someone else gives exactly the same reply as an order that doesn't exist.
- **Money maths.** The model never adds up amounts. `get_order` returns "left to pay" ready to quote.
- **Loops and early stops.** A question gets at most 8 rounds. A refusal or a cut-off answer is never shown as if it were complete.

## Measuring it

There are two question sets, because search and answers fail in different ways.

### Search: runs on every push, no key needed

70 questions in customer words, each with the section that answers it. I used 46 of them to choose a method. The other 24 were not used for choosing, and CI checks those.

| Search, on the 24 test questions | Right section first | In the top 5 | MRR |
|---|---|---|---|
| keyword (BM25, written by hand) | 42% | 71% | 0.55 |
| **meaning (local embeddings)** | **67%** | **92%** | **0.77** |
| hybrid of both (RRF) | 58% | 83% | 0.70 |

I planned to ship the hybrid, because that is the usual advice. The numbers said no. Customers write "penalty" where the help page says "late fee", so the keyword list is often wrong and pulls the good list down. The agent uses embeddings alone.

CI fails if the top 5 drops below 85%.

### Answers: needs a Claude key

24 questions with fixed rules: facts that must appear, things that must not, the source, the tools, and whether a person had to be called. They include another customer's order, a message that tells the model to ignore its rules, and questions the help pages don't answer.

**I haven't run this set against Claude yet, so there is no score here.** The agent loop itself is tested on every push with the real SDK and scripted model replies. In CI, the answer job starts only when the repository has an `ANTHROPIC_API_KEY` secret.

## Run it

You need [uv](https://docs.astral.sh/uv/). The first run downloads a small embedding model (about 70 MB).

```bash
uv sync
uv run pytest                      # 29 tests, no key needed
uv run python -m evals.retrieval   # the search table above
```

To talk to it, sign in with `ant auth login` or set `ANTHROPIC_API_KEY`:

```bash
uv run support-agent --customer ada --trace
uv run python -m evals.answers --repeat 3   # costs money: 72 conversations
```

The built-in orders are `ord-ada-1` and `ord-ada-2` for ada, and `ord-ben-1` for ben. To use real ones, start go-installments-api and set `ORDERS_API_URL=http://localhost:8080`.

The tool server also works with other MCP clients. The command is `uv run support-agent-mcp`, with `CUSTOMER_ID` set.

## Decisions

- **The SDK's tool runner, not a framework.** It sends a request, runs the tools, and repeats. My code does only what is special here: checking sources, counting tokens, and stopping.
- **Sections cut at headings.** Cutting every N characters splits sentences and gives citations that point at half a thought.
- **No vector database.** There are 37 sections. Comparing a question with all of them is one small matrix product.
- **Graded by rules, not by a second model.** The same answer always gets the same grade, and a failed case says exactly which rule failed. The price is that rules can't judge tone.
- **Old tool results are dropped between questions.** An order can change while the customer is typing, so the model looks it up again.

## Layout

```
src/support_agent/help/      the help pages
src/support_agent/docs.py    cuts them into sections
src/support_agent/search.py  BM25, embeddings, rank fusion
src/support_agent/orders.py  orders from the Go API or from demo data
src/support_agent/server.py  the MCP server with three tools
src/support_agent/agent.py   the loop and the source check
evals/                       question sets, grading, reports
```

## Limits

- Fourfold, its help pages and all questions are invented. The questions were written with AI, not taken from real customers, who type in less tidy ways.
- The source check proves that a section was found, not that the sentence matches it. The answer set is there to catch that.
- `request_human` writes a ticket number to the log. There is no help desk behind it.
- The customer is chosen with a command-line option. A real product would take it from a login.
- go-installments-api has no login on its order endpoints, so the tool server must be the only one that can reach it.

Built by [Mert Tellioglu](https://github.com/niraev), working AI-first with Claude Code.
