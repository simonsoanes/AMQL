import { h, num, events, message } from '../lib.js';

// The conversation stays while other pages are looked at, one for each server.
const kept = new Map();

const Examples = {
  '/v1/chat/completions': { messages: [{ role: 'user', content: 'Say hello in five words.' }] },
  '/v1/responses': { input: 'Say hello in five words.' },
  '/v1/embeddings': { input: ['The quick brown fox', 'A fast auburn fox'] },
  '/v1/classify': { input: 'The service was excellent.' },
  '/v1/decisions': { state: 'The customer asked for a refund after 40 days.', questions: { refund: { type: 'choice', instructions: 'Decide whether to approve the refund.', criteria: { approve: 'Approve the refund', decline: 'Decline the refund' } } } },
};
const endpointOf = m => m.capabilities.includes('embeddings') ? '/v1/embeddings' : m.capabilities.includes('classification') ? '/v1/classify' : m.capabilities.includes('decisions') ? '/v1/decisions' : '/v1/chat/completions';

export default async function (root, { server, signal }) {
  const models = (await server.get('/v1/models', { signal })).data;
  const tabs = ['Chat', 'API request'].map((t, i) => h('button', { role: 'tab', onclick: () => pick(i) }, t));
  const panes = [chat(server, models, signal), request(server, models, signal)];
  const pick = i => { tabs.forEach((t, k) => t.setAttribute('aria-selected', k === i)); panes.forEach((p, k) => { p.hidden = k !== i; }); };
  root.append(h('h1', null, 'Playground'), h('div', { class: 'tabs', role: 'tablist' }, tabs), ...panes);
  pick(models.length && !models.some(talks) ? 1 : 0);
}

// One never loaded has no capabilities yet: it may be a chat model.
const talks = m => m.capabilities.includes('chat.completions') || !m.capabilities.length;

function chat(server, models, signal) {
  const c = kept.get(server) ?? { messages: [], shown: [], system: '', think: false, temperature: '', max: '', tools: '', model: null };
  kept.set(server, c);
  const chats = models.filter(talks);
  const model = h('select', { 'aria-label': 'Model' }, chats.map(m => h('option', { value: m.id }, m.id + (m.state === 'loaded' ? '' : ` (${m.state})`))));
  if (chats.some(m => m.id === c.model)) model.value = c.model;
  const think = h('input', { type: 'checkbox', checked: c.think }), temperature = h('input', { type: 'number', min: 0, step: 0.1, value: String(c.temperature), placeholder: 'default', size: 6 }), max = h('input', { type: 'number', min: 1, value: String(c.max), placeholder: 'default', size: 8 });
  temperature.style.width = max.style.width = '100px';
  const system = h('textarea', { rows: 2, 'aria-label': 'System prompt', placeholder: 'System prompt' }), tools = h('textarea', { rows: 4, class: 'mono', 'aria-label': 'Tools', placeholder: '[{"type": "function", "function": {"name": "get_weather", "parameters": {…}}}]' });
  system.value = c.system; tools.value = c.tools;
  const log = h('div', { class: 'chat', 'aria-live': 'polite' }), input = h('textarea', { rows: 3, 'aria-label': 'Message', placeholder: 'Message (Enter sends, Shift+Enter adds a line)' });
  const send = h('button', { class: 'primary' }, 'Send'), attached = h('div', { class: 'muted small' }), file = h('input', { type: 'file', accept: 'image/*', multiple: true, hidden: true }), attach = h('button', { onclick: () => file.click() }, 'Add image…');
  let images = [], running = null;

  const remember = () => { Object.assign(c, { model: model.value, think: think.checked, temperature: temperature.value, max: max.value, system: system.value, tools: tools.value }); };
  const choose = () => { attach.hidden = !chats.find(m => m.id === model.value)?.images; };
  model.addEventListener('change', choose); choose();
  file.addEventListener('change', async () => {
    images.push(...await Promise.all(Array.from(file.files, f => new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = no; r.readAsDataURL(f); }))));
    file.value = ''; attached.textContent = images.length ? `${images.length} image${images.length > 1 ? 's' : ''} attached` : '';
  });
  log.append(...c.shown);
  const empty = h('span', { class: 'muted' }, chats.length ? 'Pick a model and say something. A model that is not loaded is loaded first.' : 'This server has no chat model. The API request tab calls the others.');
  if (!c.shown.length) log.append(empty);
  const show = el => { empty.remove(); const end = log.scrollTop + log.clientHeight >= log.scrollHeight - 30; log.append(el); c.shown.push(el); if (end) log.scrollTop = log.scrollHeight; return el; };

  async function go() {
    if (running) return running.abort();
    const text = input.value.trim();
    if (!text && !images.length || !model.value) return;
    let given;
    if (tools.value.trim()) try { given = JSON.parse(tools.value); } catch (e) { return show(h('div', { class: 'msg bad' }, 'Tools is not valid JSON: ' + e.message)); }
    remember();
    const said = { role: 'user', content: images.length ? [...(text ? [{ type: 'text', text }] : []), ...images.map(url => ({ type: 'image_url', image_url: { url } }))] : text };
    show(h('div', { class: 'msg user' }, text, images.map(src => h('img', { src, alt: 'attached image' }))));
    images = []; attached.textContent = ''; input.value = '';
    c.messages.push(said);
    const body = { model: model.value, messages: [...(system.value.trim() ? [{ role: 'system', content: system.value.trim() }] : []), ...c.messages], stream: true, stream_options: { include_usage: true }, chat_template_kwargs: { enable_thinking: think.checked } };
    if (temperature.value) body.temperature = Number(temperature.value);
    // Thinking takes far more tokens than an answer: the room the desktop app gives it.
    if (max.value) body.max_tokens = Number(max.value); else if (think.checked) body.max_tokens = 4096;
    if (given) body.tools = given;

    const thought = h('span'), thoughts = h('details', { hidden: true }, h('summary', null, 'Thinking'), thought), answer = h('span'), calls = h('div'), meta = h('div', { class: 'meta' }, 'Waiting for the model…');
    show(h('div', { class: 'msg' }, thoughts, answer, calls, meta));
    running = new AbortController(); send.textContent = 'Stop';
    const began = performance.now(); let first = null, usage = null, finish = null; const asked = [];
    try {
      const reply = await server.fetch('POST', '/v1/chat/completions', body, { signal: running.signal });
      for await (const data of events(reply)) {
        if (data === '[DONE]') break;
        const chunk = JSON.parse(data);
        if (chunk.error) throw new Error(chunk.error.message ?? 'the reply failed');
        usage = chunk.usage ?? usage;
        const choice = chunk.choices?.[0], d = choice?.delta ?? {};
        finish = choice?.finish_reason ?? finish;
        const end = log.scrollTop + log.clientHeight >= log.scrollHeight - 30;
        if (d.reasoning_content || d.content || d.tool_calls) { first ??= performance.now(); meta.textContent = ''; }
        if (d.reasoning_content) { thoughts.hidden = false; thought.append(d.reasoning_content); }
        if (d.content) answer.append(d.content);
        for (const t of d.tool_calls ?? []) {
          const call = asked[t.index ?? 0] ??= { id: '', type: 'function', function: { name: '', arguments: '' } };
          if (t.id) call.id = t.id;
          call.function.name += t.function?.name ?? ''; call.function.arguments += t.function?.arguments ?? '';
        }
        if (d.tool_calls) calls.replaceChildren(...asked.map(x => h('div', { class: 'call' }, `${x.function.name}(${x.function.arguments})`)));
        if (end) log.scrollTop = log.scrollHeight;
      }
      const seconds = (performance.now() - (first ?? began)) / 1000;
      meta.textContent = [usage && `${num(usage.completion_tokens)} tokens`, usage?.completion_tokens > 1 && seconds > .05 && `${num((usage.completion_tokens - 1) / seconds, 1)} tok/s`, first && `first after ${num((first - began) / 1000, 2)} s`,
        usage && `prompt ${num(usage.prompt_tokens)}`, finish === 'length' && 'cut off by the token limit'].filter(Boolean).join(' · ');
    } catch (e) { meta.className = 'meta' + (e.name === 'AbortError' ? '' : ' bad'); meta.textContent = e.name === 'AbortError' ? 'Stopped.' : e.message; }
    if (answer.textContent || asked.length) c.messages.push({ role: 'assistant', content: answer.textContent || null, ...(asked.length ? { tool_calls: asked } : {}) });
    else c.messages.pop();   // nothing came: the question is not left without its answer
    running = null; send.textContent = 'Send';
  }
  send.addEventListener('click', go);
  input.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!running) go(); } });
  signal.addEventListener('abort', () => { remember(); running?.abort(); });
  const label = (text, el) => h('label', { class: 'row' }, text, el);
  return h('div', null,
    h('div', { class: 'card' }, h('div', { class: 'row' }, model, label(think, 'Think first'), h('span', { class: 'grow' }), h('button', { onclick: () => { running?.abort(); c.messages = []; c.shown = []; log.replaceChildren(empty); } }, 'New chat')),
      h('details', null, h('summary', null, 'Options'), h('div', { class: 'row' }, label('Temperature', temperature), label('Most tokens', max)), system, tools)),
    h('div', { class: 'card' }, log), h('div', { class: 'card' }, input, h('div', { class: 'row' }, send, attach, file, attached)));
}

function request(server, models, signal) {
  const model = h('select', { 'aria-label': 'Model' }, models.map(m => h('option', { value: m.id }, m.id))), endpoint = h('select', { 'aria-label': 'Endpoint' }, Object.keys(Examples).map(e => h('option', { value: e }, e)));
  const body = h('textarea', { rows: 12, class: 'mono', 'aria-label': 'Request body', spellcheck: 'false' }), answer = h('pre', null, 'The answer appears here.'), said = message(), send = h('button', { class: 'primary' }, 'Send');
  const example = () => { body.value = JSON.stringify({ model: model.value, ...Examples[endpoint.value] }, null, 2); };
  model.addEventListener('change', () => { endpoint.value = endpointOf(models[model.selectedIndex]); example(); });
  endpoint.addEventListener('change', example);
  if (models.length) endpoint.value = endpointOf(models[0]);
  example();
  let running = null;
  send.addEventListener('click', async () => {
    if (running) return running.abort();
    let parsed; try { parsed = JSON.parse(body.value); } catch (e) { return said.say('Not valid JSON: ' + e.message, true); }
    running = new AbortController(); send.textContent = 'Stop'; answer.textContent = ''; said.say('Waiting…');
    const began = performance.now(), took = () => ((performance.now() - began) / 1000).toFixed(2) + ' s';
    try {
      const r = await server.fetch('POST', endpoint.value, parsed, { signal: running.signal });
      if (parsed.stream) for await (const e of events(r)) answer.append(e + '\n');
      else { const text = await r.text(); try { answer.textContent = JSON.stringify(JSON.parse(text), null, 2); } catch { answer.textContent = text; } }
      said.say(`${r.status} in ${took()}`);
    } catch (e) { said.say(e.name === 'AbortError' ? 'Stopped.' : `${e.status || ''} ${e.message}`.trim(), e.name !== 'AbortError'); }
    running = null; send.textContent = 'Send';
  });
  signal.addEventListener('abort', () => running?.abort());
  return h('div', null, h('div', { class: 'card' }, h('div', { class: 'row' }, model, endpoint), h('br'), body, h('div', { class: 'row' }, send, said)), h('div', { class: 'card' }, h('h2', null, 'Answer'), answer));
}
