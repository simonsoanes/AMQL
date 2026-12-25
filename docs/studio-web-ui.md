# AMQL Studio on the web: a UI served by amql-server

Status: built (2026-12-25), all four phases. `StudioRoutes.cs`, `MinuteHistory.cs` and `src/Amql.Server/Studio/`; how to
use it is in [Server](server.md#studio-in-a-browser). Where it differs from the design below:

- **The Dashboard's other servers are the server's peers** (`--peers`), not its cluster partners: a partner is known only by
  its node endpoint, which does not speak HTTP, while a peer has a URL and takes this server's key.
- **`--studio-origins` works both ways**: the servers named may call this one, and this one's page may call them and no
  others (its Content-Security-Policy). So servers are chosen from that list; none is added in the page by URL.
- **Files are asked for again each time** (`ETag`, 304) in place of hashed names with long lifetimes: no page mixes an old
  file with a new one after an update.
- **Hashes are computed by the page's own SHA-256** in a worker: `crypto.subtle` wants the whole file in memory, and
  browsers withhold it from pages served over plain `http` by another machine.
- **`GET /` redirects** only browsers (`Accept: text/html`).
- **Not there yet:** sending a container as an [update](server.md#updating-a-container-in-place-even-while-it-is-served) of one that is
  served, the settings a model carries, adapters, micromodels' windows and server updates: the desktop app has them.

Tests: `StudioRoutesTests` (files, policy, origins, nodes, stream, history). The page was used in a browser against
three servers on the CPU with a tiny model, wide and at 375 pixels, dark and light. Its Cluster page has been seen only with
the documented answers in place of a cluster's, and nothing of it on a GPU server.

## Why

AMQL Studio is a Windows desktop app (WPF) with a terminal twin (`--tui`) for Linux. Both reach a server
over its HTTP API. A machine running only `amql-server` (a DGX Spark, a headless box with a 5090, a cloud
node) has no Studio of its own unless someone SSHes in and runs the TUI. A web UI served by the server
gives every server a Studio page that any browser can open: phone, laptop or another machine.

The web UI does not replace the desktop app. The desktop app still starts and stops local servers, runs
`amql-cli` jobs, trains, and explores containers on disk. The web UI covers what a running server can
already do over its API.

## Goals

- `http://host:8000/studio/` opens a page that needs nothing installed and no build step on the user's side.
- It shows what the desktop app's Server Monitor, Dashboard and remote server page show for that server.
- It is a client of the server's existing API (`/amql/status`, `/amql/system`, `/v1/models`, the management
  and store routes). It adds no second code path for changing the server.
- It respects the server's rules as they are: a server without `--api-key` is changed only from its own
  machine; the web UI shows that rather than working around it.
- It can be turned off: `--no-studio`.
- Nothing model-specific: it reads capabilities and model lists from the API, as the desktop app does.

## Not goals (first version)

- Starting or stopping the server process (the page lives inside it).
- Running `amql-cli` commands, training, the container explorer or the inference visualiser. These read
  containers from disk or launch processes; they stay in the desktop app.
- User accounts. Access is the API key, as for every other route.
- A JavaScript build chain (npm, bundler, framework). See [Front end](#front-end).

## Pages

The navigation mirrors the desktop app so the two feel like one product.

| Page | Shows | Uses |
|---|---|---|
| **Dashboard** | This server and its cluster partners (and any servers the browser added) side by side: utilisation now and hour average, generating, tok/s, requests per minute bars on one shared scale, GPU memory, models loaded. Same columns as the desktop Dashboard. | `/amql/status`, `/amql/system` on each server |
| **Monitor** | One server live: tiles (generating, speed, requests, memory, GPU/host), throughput and load charts, per-model table, in-flight requests with progress, recent requests. | `/amql/status` every second, `/amql/system` every two |
| **Models** | Every model the server knows, its state, capabilities, adapters; load, unload, remove, add from the store. Cluster placement for a model where the server has partners. | `/v1/models`, `PUT/DELETE /v1/models/{id}`, `/v1/models/{id}/load`, `/unload`, `/v1/models/{id}/cluster` |
| **Store** | Containers in `--model-store`, free space, uploads in progress; upload a container from the browser (chunked, resumable, the same `PUT .../files` pieces Studio sends); delete one. | `/amql/containers...` |
| **Playground** | Chat with a chat model (streaming, thinking shown folded, tool calls shown as calls), and a raw request panel for embeddings, classify and decisions. | `/v1/chat/completions`, `/v1/embeddings`, `/v1/classify`, `/v1/decisions` |
| **Cluster** | Partners, their reachability, memberships, probe and plan. Setting the cluster key stays loopback-only, as now. | `/v1/cluster...` |

### Dashboard across servers

The desktop Dashboard samples every server Studio knows. In the browser, the page is served by one server
and calls others from the browser, which runs into CORS and keys:

1. **Partners through the server.** Add `GET /amql/nodes`: the server returns its own sample and, for each
   cluster partner, the partner's `/amql/status` and `/amql/system` summarised (it already holds their
   addresses and keys for the cluster). One request per refresh, no CORS, no keys in the browser.
2. **Other servers from the browser.** A server the user adds by URL and key is called directly; that server
   must allow the origin (`--studio-origins`, default none). Keys added this way are kept in the browser's
   `localStorage` only after the user ticks "remember on this browser".

The hour of history (requests per minute, utilisation, tok/s) lives in the server, not the page, so a page
opened later still shows the last hour: `ServerStats` keeps 60 one-minute buckets of requests, completion
tokens, mean active requests and mean GPU/CPU use, and `/amql/status` gains a `history` object with them.
The desktop app should then read the same buckets instead of building them from request ids
(`NodeStats` keeps its own as a fallback for older builds).

## Server side

- **Static files embedded in `Amql.Server`** as manifest resources under `Studio/`, served at `/studio/`
  with `ETag` and long cache lifetimes on hashed names. `index.html` is never cached. No files on disk to
  deploy; a single-file publish keeps working.
- **`GET /` redirects to `/studio/`** when Studio is on and the request accepts `text/html`; API clients
  are unaffected.
- **Auth.** API routes keep their bearer key. The page asks for the key once and sends it as
  `Authorization: Bearer` from JavaScript; it is held in `sessionStorage` (cleared when the tab closes)
  unless the user chooses to remember it. No cookie, so no CSRF surface. A server without a key serves
  the page read-only to other machines (the management routes already answer 403
  `management_needs_api_key`; the page shows that message and disables the buttons).
- **Content-Security-Policy** on `/studio/`: `default-src 'self'; connect-src 'self' <studio-origins>;
  img-src 'self' data:; style-src 'self'; script-src 'self'`. No inline script, no third-party CDNs.
- **Live updates.** Polling, as the desktop app does (1 s for the monitor, 5 s for the dashboard), is
  enough to start. A later `GET /amql/status/stream` (Server-Sent Events, one event a second) cuts
  requests when several pages are open; the page falls back to polling when it is missing.
- **Flags.** `--no-studio` turns it off; `--studio-origins a,b` lets pages from other servers call this one.

## Front end

- Plain ES modules, one file a page, no framework and no build: `index.html`, `app.js` (router on the URL
  hash, the API client with the key, polling), `pages/*.js`, `charts.js`, `studio.css`.
- **Charts** drawn as inline SVG from numbers only, like Ariadne.Router's host sparklines: the request bars
  (one bar a minute, shared scale across rows, a `<title>` with total and peak), the utilisation meter
  (green below 50 %, amber to 85 %, red above), and the line chart with hover readout used by the monitor.
  The desktop `RequestBars`, `UtilisationMeter` and `Sparkline` are the reference for look and behaviour.
- **Text from the server is set with `textContent`**, never `innerHTML`: model ids, prompts and replies are
  untrusted.
- **Theme** follows `prefers-color-scheme`, with the desktop app's colours (`GoodBrush` #2E9E5B,
  `WarnBrush` #D9912B, `BadBrush` #D64545, `IdleBrush` #8A8F98, accent #3B82F6).
- **Layout** works from a phone (one column, the dashboard as cards) to a wide screen (the dashboard as a
  table). No horizontal scrolling on a phone.
- Uploads use `File.slice` and the existing piece protocol; a dropped folder is walked with
  `webkitGetAsEntry`. Hashes (SHA-256) come from `crypto.subtle` per file before commit, as the desktop does.

## Phases

1. **Read-only.** Embedded files, `/studio/`, Monitor and Dashboard (this server and its partners via
   `/amql/nodes`), server-side history buckets in `/amql/status`. `--no-studio`.
2. **Manage.** Models (load, unload, add, remove) and Store (upload, delete), with the key prompt and the
   no-key read-only mode.
3. **Playground.** Streaming chat and the raw request panel.
4. **Cluster and SSE.** Cluster page, `/amql/status/stream`, other servers added from the browser with
   `--studio-origins`.

## Testing

- Server tests: `/studio/` served with the right content type and CSP; `--no-studio` gives 404; `GET /`
  redirects only for HTML; management buttons get 403 from another machine without a key.
- `/amql/nodes` and the history buckets have unit tests on `ServerStats` with a fake clock (bucket rolling,
  a gap longer than the window, more requests than the recent list holds).
- The page is checked in a browser against a running server (Monitor numbers equal the desktop monitor's
  for the same server), on a narrow and a wide viewport, light and dark.

## Open questions

- Should the web UI also manage the local server's model list the desktop app saves (`AppSettings.Server`)?
  That list lives on the desktop machine, not in the server, so the answer is probably no.
- Is `/studio/` on by default? Proposal: on, since it reveals nothing the API does not; turned off with
  `--no-studio`.
