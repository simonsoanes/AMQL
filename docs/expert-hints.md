# Expert hints

A mixture-of-experts model picks, for every token and layer, the few experts its router scores highest. An expert hint adds
to those scores what the router cannot know: what the reply will be about, or what the conversation needed before. A request
says it in words:

```json
{"model": "qwen4", "messages": [...], "amql": {"experts": {"mathematics": 1, "python": 0.5}}}
```

`/v1/chat/completions` and `/v1/responses` take it alike. `["mathematics"]` is a weight of 1 each. A weight is from -2 to 2,
and below 0 leans away. At most 32 concepts.

A hint is advice, so it never fails a request: a concept the model's map does not have, or a model with no map, changes
nothing. The `X-Amql-Experts` response header says what was used, what was unknown, and why a hint was ignored. Only a value
of the wrong shape is a 400.

`GET /v1/models/{id}/experts` lists the concepts, groups and aliases the model knows, whether or not it is loaded.

## The map

What each expert is for is measured on the model itself and kept in its container: `experts/map.json` (concepts, aliases,
groups, strength) and `experts/map.bin` (half floats, concepts × layers × experts).

```
amql-cli expert-map <container> [--out <dir>] [--tokens 160] [--concepts file.json] [--strength 0.5] [--weigh]
amql-cli expert-map <container> --from <dir>      # make the map again from counts kept with --out, without the model
```

The command asks the model about each concept, reads each reply back alone, and counts which experts took its tokens. A
concept's value for an expert is the log-odds of its use in that concept's text against its use over all of them, held to
±2.5, with no mean in any layer: a hint moves the choice between a layer's experts and nothing else. Several concepts add
up by weight, are held to ±2.5 again, and are multiplied by the map's strength.

Studio's [Explorer](amql-studio.md#explorer) draws the map, on the desktop and in a browser.

The command also makes a map without three asks in ten and reports how often that map names what those replies are about.

## What it does to a reply

- The bias is added to the router's scores before the top experts are chosen. Unless the map says `weighs`, the chosen
  experts are then weighed by the router's own scores, without it.
- It lasts for the prompt's newest message and the reply's first 8 tokens (`reply_tokens` in the map). Those settle what a
  reply is about; after them a hint only costs the reply.
- What comes before the newest message is read without it, and that is where the conversation's state is saved. So prompts
  kept in the prefix cache are the model's alone, shared by requests with any hint or none. The state after the newest
  message is not kept for a hinted request: the next turn reads that message again.
- Each reply in a batch has its own. A hint is loaded once and kept for the next request that asks the same (16 of them).
- A model split over nodes, or served one request at a time, takes none; the header says so.

## What was measured

On Qwen4-35B-A3B (40 layers of 256 experts, 8 chosen), 31 December 2026. A map of 57 concepts from 570 replies.

**The experts have purposes.** The map names what a reply kept out of it is about 90% of the time from the experts it used,
and has it in its first three every time. 980 experts do over half their work for one concept, most in the last 16 layers.

**Text that shows its topic needs no hint.** On 93 passages the right hint saved 0.12 to 0.17 nats a token over the first 4,
nothing soon after, and cost more the stronger it was and the longer it ran. The wrong hint always cost more than the right one.

**A request that does not show its topic does.** 48 words that mean different things in different topics ("kernel", "bond",
"tree") were asked about with the conversation removed, and hinted towards each meaning in turn:

| Given | Intended meaning | Nats a token saved on the answer the whole conversation gets |
|---|---|---|
| Nothing | 50% | 0 |
| Hint of 0.25, 8 reply tokens | 66% | 0.06 |
| Hint of 0.5, 8 reply tokens | 72% | 0.10 |
| Hint of 0.5, the whole reply | 75% | -0.22 |
| Hint of 0.5, the reply alone | 64% | -0.26 |
| One line in the prompt naming the topic | 80% | 0.10 |
| The line and a hint of 0.25 | 83% | 0.12 |
| The whole conversation | 90 to 93% | 0.62 |

The meaning was judged by which of the two answers a reply shares more words with. The strengths are the map's: a weight of 1
is 0.5 here.

**The same through the server.** The 48 words over `/v1/chat/completions`, with a system prompt and thinking off: 49% with
nothing, 65% at a weight of 0.5, 77% at 1, 83% with the line. With thinking on, 12 of the words: 54%, 75%, 67% and 67%, too few
to tell the last three apart. 654 of 672 prompt tokens came from the cache whatever the hint.

**A line of text does as well.** Where the prompt can carry one, naming the topic is as good as the hint and costs less when it
is wrong. A hint adds nothing to the prompt, and nothing certain to the line.

**A hint about something else costs.** On 74 clear questions about another topic, 0.06 nats a token at 0.25 and 0.19 at 0.5
(the wrong line: 0.05). The right hint on a clear question costs 0.11 at 0.5, since the reply needed none.

**It cannot bring back what was said.** After "What could go wrong with this?" with the conversation gone, no hint helped.
