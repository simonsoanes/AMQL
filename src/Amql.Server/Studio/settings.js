// The settings a model carries in its container (docs/server.md, "Settings a model carries"), as a form drawn from the
// server's own description: a setting added to the catalogue appears here with its title, help, choices and limits.
// Values travel as text, as a person types them ("256K" included), and the server checks them.
import { h, message, peerResults, problem, confirm } from './lib.js';

/** path: '/v1/models/{id}' or '/amql/containers/{name}'. A model's change is repeated on the peers unless told not to. */
export async function settingsView(root, server, path, { signal, model } = {}) {
  const can = server.canManage, body = h('div'), said = message(), results = h('div');
  const save = h('button', { class: 'primary', disabled: true }, 'Save'), undo = h('button', { disabled: true }, 'Undo changes');
  const here = h('input', { type: 'checkbox', id: 'set-here' }), again = h('button', { type: 'button' }, 'Read again');
  root.append(h('div', { class: 'card' }, h('div', { class: 'head' }, h('h2', null, 'Settings'), h('span', { class: 'grow' }), again), body,
    h('div', { class: 'row' }, save, undo, model ? h('label', { class: 'small' }, here, ' This server only') : null, said), results));
  if (!can) said.say(server.config.can_manage === false ? 'Watching only: settings are changed from the server\'s own machine.' : '');

  let rows = [];
  const changed = () => rows.filter(r => r.text() !== r.saved);
  const refreshButtons = () => { const n = changed().length; save.disabled = !can || !n; undo.disabled = !n; save.textContent = n ? `Save ${n} change${n > 1 ? 's' : ''}` : 'Save'; };

  function draw(d) {
    rows = [];
    const reload = d.needs_reload ?? [];
    const titleOf = k => d.groups.flatMap(g => g.settings).find(s => s.key === k)?.title ?? k;
    body.replaceChildren(
      d.problems?.length ? h('div', { class: 'banner card small' }, h('b', null, 'What was wrong with the saved settings: '), d.problems.join(' ')) : '',
      reload.length ? h('div', { class: 'banner card row' }, h('span', { class: 'grow' }, `Saved but used only when the model loads again: ${reload.map(titleOf).join(', ')}.`),
        h('button', { disabled: !can, onclick: async () => { if (await confirm(`Load ${model} on ${server.label} again, after the replies being written, so it takes these up? New requests wait meanwhile.`, 'Reload now', false)) send({}, true); } }, 'Reload now')) : '',
      !model ? h('p', { class: 'muted small' }, 'Kept in the container: a server running it takes them up when it next loads the model, and a model running here at once (but for those read as it loads).') : '',
      ...d.groups.map(g => h('section', { class: 'settings' }, h('h3', null, g.title), g.settings.map(s => row(s)))));
    refreshButtons();
  }

  function row(s) {
    const id = 'set-' + s.key, saved = s.value == null ? '' : String(s.value);
    let control;
    if (s.kind === 'choice' || s.kind === 'toggle') {
      const choices = s.kind === 'toggle' ? [{ value: 'true', label: 'On' }, { value: 'false', label: 'Off' }] : s.choices ?? [];
      control = h('select', { id, disabled: !can }, h('option', { value: '' }, `Not set (${s.unset})`), choices.map(c => h('option', { value: String(c.value) }, c.label)));
      control.value = saved;
    } else {
      control = h('input', { id, disabled: !can, inputmode: 'decimal', autocomplete: 'off', placeholder: `not set: ${s.unset}`, value: saved });
    }
    const clear = h('button', { type: 'button', class: 'small', disabled: !can, title: 'Back to not set', 'aria-label': `Clear ${s.title}`, onclick: () => { control.value = ''; mark(); control.focus(); } }, 'Clear');
    const wrap = h('div', { class: 'setting' });
    const r = { key: s.key, saved, text: () => control.value.trim() };
    const mark = () => { wrap.classList.toggle('changed', r.text() !== saved); clear.hidden = r.text() === ''; refreshButtons(); };
    control.addEventListener('input', mark); control.addEventListener('change', mark);
    rows.push(r);
    const range = s.min != null && s.max != null ? `${s.min} to ${s.max}` : s.min != null ? `${s.min} or more` : s.max != null ? `${s.max} or less` : null;
    const shown = v => (s.choices ?? []).find(c => String(c.value) === String(v))?.label ?? (s.kind === 'toggle' ? (String(v) === 'true' ? 'on' : 'off') : String(v));
    wrap.append(...[h('label', { for: id }, s.title), h('div', { class: 'row control' }, control, s.unit && s.kind !== 'choice' ? h('span', { class: 'muted small' }, s.unit) : null, clear),
      h('div', { class: 'help' }, s.help, range ? ` Takes ${range}${s.unit ? ' ' + s.unit : ''}.` : '', s.needs_reload ? ' Used when the model next loads.' : ''),
      s.idle ? h('div', { class: 'note small' }, `Does nothing here: ${s.idle}.`) : null,
      s.from ? h('div', { class: 'note small' }, `Not used now: ${s.from} says ${s.in_use == null ? 'nothing' : shown(s.in_use)}.`) : null].filter(Boolean));
    clear.hidden = saved === '';
    return wrap;
  }

  async function read() {
    try { draw(await server.get(path + '/settings', { signal })); said.say(''); }
    catch (e) { if (!signal?.aborted) body.replaceChildren(problem(e)); }
  }

  async function send(settings, reload) {
    save.disabled = true;
    const done = await said.run(reload ? 'Loading the model again…' : 'Saving…', () => server.call('PUT', path + '/settings' + (model && here.checked ? '?peers=none' : ''), reload ? { settings, reload: true } : { settings }));
    if (!done) { refreshButtons(); return; }   // refused: the form keeps what was typed
    draw(done);
    const waiting = done.needs_reload ?? [];
    said.say(reload ? 'Loaded again with the saved settings.' : 'Saved in the container.' + (waiting.length ? ' Some are used only when the model loads again.' : ''));
    results.replaceChildren(done.peers?.length ? h('div', null, h('h3', null, 'On the peers'), peerResults(done.peers)) : '');
  }

  save.addEventListener('click', () => send(Object.fromEntries(changed().map(r => [r.key, r.text() === '' ? null : r.text()])), false));
  undo.addEventListener('click', read);
  again.addEventListener('click', async () => { if (!changed().length || await confirm('Throw away the changes not saved?', 'Throw away')) read(); });
  await read();
}
