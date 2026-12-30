// Rejection-sampling fine-tuning (RFT) of a model on its own verified reasoning, for the problems
// of expert_suite.mjs. Four stages, each one or more `amql-cli` invocations, each resumable: a
// stage that finds its output already there is skipped, so an interrupted run continues.
//
//   sample    the model answers the training problems k times, sampled; every reply is scored
//             against the suite's brute-force answer by `entail bench` (no judge, no model)
//   filter    replies that committed the right answer and finished become training rows: the exact
//             rendered prompt the model saw and its own reply. Per problem at most --per-problem
//             distinct replies, so easy problems do not dominate. A tenth of the problems (by id)
//             are held out as the trainer's dev set.
//   train     `lora-train` on the rows, the model frozen, a LoRA at the shared-expert site of the
//             last four layers (--layers), on the device engine (--device)
//   evaluate  the held-out seeds with and without the trained LoRA's dense patch, and the
//             regression suite (`entail bench --suite hard`), each compared with `--compare`
//   summarize a table of every number from the saved reports
//
//   node scripts/intel/rft.mjs sample|filter|train|evaluate|summarize|all [--out obj/intel]
//        [--cli obj/intel-bin/amql-cli.exe] [--container containers/Qwen4-35B-A3B-nvfp4-gptq]
//        [--train-cases obj/intel/cases-s202.jsonl] [--test-cases a.jsonl,b.jsonl] [--samples 4]
//        [--temperature 0.8] [--max-tokens 1024] [--per-problem 2] [--layers 36,37,38,39]
//        [--rank 16] [--alpha 32] [--lr 0.001] [--steps 240] [--batch 4] [--seed 7] [--retrain]
//
// With thinking on, drop --no-think: the replies then hold the model's reasoning block and the
// rows train it too. (The default here is the low-reasoning mode, where the model is weakest.)

import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';

const args = process.argv.slice(2);
const stage = args[0] ?? 'all';
const opts = Object.fromEntries(args.slice(1).map((a, i, all) => {
    if (!a.startsWith('--')) return [undefined, undefined];
    const v = all[i + 1] && !all[i + 1].startsWith('--') ? all[i + 1] : 'true';
    return [a.slice(2), v];
}));
const O = (k, d) => (opts[k] === undefined || opts[k] === 'true' ? d : opts[k]);
const out = O('out', 'obj/intel');
const cli = O('cli', 'obj/intel-bin/amql-cli.exe');
const container = O('container', 'containers/Qwen4-35B-A3B-nvfp4-gptq');
const trainCases = O('train-cases', `${out}/cases-s202.jsonl`);
const testCases = O('test-cases', `${out}/cases-s303.jsonl,${out}/cases-s404.jsonl`).split(',');
const samples = Number(O('samples', 3));
const temperature = O('temperature', '0.8');
const maxTokens = O('max-tokens', '3072');
const perProblem = Number(O('per-problem', 1));
const loraDir = `${out}/rft`;
const think = opts['think'] === 'true';
const stopText = O('stop-text', '<|im_end|>');

mkdirSync(out, { recursive: true });
mkdirSync(`${out}/samples`, { recursive: true });

function run(title, argv, log) {
    console.log(`\n== ${title}\n   ${cli} ${argv.join(' ')}`);
    const r = spawnSync(cli, argv, { stdio: 'inherit' });
    if (r.status !== 0) throw new Error(`${title} failed with exit ${r.status}${log ? ` (see ${log})` : ''}`);
}

const bench = (cases, report, extra) => ['--gpu', 'entail', 'bench', container, '--weights', 'stored', '--cases', cases,
    '--max-tokens', maxTokens, '--report', report, ...(think ? [] : ['--no-think']), ...(extra ?? [])];
const read = (path) => JSON.parse(readFileSync(path, 'utf8'));
const baseName = (cases) => `base-${cases.replace(/\\/g, '/').split('/').pop().replace(/^cases-|\.jsonl$/g, '')}`;

// ── sample ─────────────────────────────────────────────────────────────────────────────────────

function sample() {
    for (let s = 1; s <= samples; s++) {
        const report = `${out}/samples/train-s${s}.json`;
        if (existsSync(report)) { console.log(`sample ${s}: ${report} exists`); continue; }
        run(`sample ${s} of ${samples}`, bench(trainCases, report,
            ['--temperature', temperature, '--top-p', '0.95', '--top-k', '20', '--sample-seed', String(s)]));
    }
}

// ── filter ────────────────────────────────────────────────────────────────────────────────────

function filter() {
    const cases = readFileSync(trainCases, 'utf8').trim().split('\n').map((l) => JSON.parse(l));
    // A report entry is matched to its case by the problem text (unique in a cases file); the
    // report's own id is the case's position in the run.
    const idOf = new Map(cases.map((c) => [c.prompt, c.id]));
    const byId = new Map();
    for (const f of readdirSync(`${out}/samples`).filter((f) => /^train-s\d+\.json$/.test(f)).sort()) {
        for (const c of read(`${out}/samples/${f}`).cases) {
            const id = idOf.get(c.prompt);
            if (id === undefined) throw new Error(`a reply in ${f} matches no case in ${trainCases}`);
            const row = byId.get(id) ?? { id, category: c.category, answer: c.answer, replies: [], tries: 0, correct: 0 };
            row.tries++;
            if (c.outcome === 'correct' && c.hit_budget === false && c.rendered && c.reply) {
                row.correct++;
                if (!row.replies.some((r) => r.reply === c.reply)) row.replies.push({ reply: c.reply, rendered: c.rendered });
            }
            byId.set(id, row);
        }
    }
    const rows = [...byId.values()].sort((a, b) => a.id.localeCompare(b.id));
    // Dev: the first problem of each weak family (four problems); everything else trains.
    const devIds = new Set(['routes-0', 'logic-0', 'swaps-0', 'counting-0']);
    const train = [], dev = [];
    for (const row of rows) {
        // The shortest correct replies first: a reply that reaches the answer in fewer tokens
        // is the one that also fits the budget on a harder problem.
        const kept = row.replies.slice().sort((a, b) => a.reply.length - b.reply.length).slice(0, perProblem);
        const target = devIds.has(row.id) ? dev : train;
        for (const [i, { reply, rendered }] of kept.entries()) {
            target.push({ id: `${row.id}-${i}`, prompt: rendered, completion: reply + stopText, answer: row.answer });
        }
    }
    writeFileSync(`${out}/train.jsonl`, train.map((r) => JSON.stringify(r)).join('\n') + '\n');
    writeFileSync(`${out}/dev.jsonl`, dev.map((r) => JSON.stringify(r)).join('\n') + '\n');
    writeFileSync(`${out}/sampling.json`, JSON.stringify({ samples, temperature, rows }, null, 1));
    const solved = rows.filter((r) => r.correct > 0).length;
    const anyRight = rows.filter((r) => r.replies.length > 0).length;
    console.log(`\nsampling: ${rows.length} problems x ${samples} samples; ${anyRight} solved at least once (pass@${samples} = ${(100 * anyRight / rows.length).toFixed(0)}%); ` +
        `${solved} correct replies kept from ${rows.reduce((n, r) => n + r.correct, 0)}; ${train.length} train rows, ${dev.length} dev rows`);
    const byFamily = {};
    for (const r of rows) {
        const f = byFamily[r.category] ??= { n: 0, solved: 0, right: 0, tries: 0 };
        f.n++; f.tries += r.tries; f.right += r.correct; if (r.replies.length) f.solved++;
    }
    console.log('family        problems  solved  right/samples');
    for (const [k, f] of Object.entries(byFamily)) console.log(`${k.padEnd(13)} ${String(f.n).padStart(8)} ${String(f.solved).padStart(7)} ${String(f.right).padStart(5)}/${f.tries}`);
}

// ── train ─────────────────────────────────────────────────────────────────────────────────────

function train() {
    if (existsSync(`${loraDir}/patch.safetensors`) && opts.retrain !== 'true') { console.log(`train: ${loraDir}/patch.safetensors exists`); return; }
    run('train', ['--gpu', 'lora-train', container, '--data', `${out}/train.jsonl`, '--eval', `${out}/dev.jsonl`, '--out', loraDir,
        '--layers', O('layers', '36,37,38,39'), '--rank', O('rank', '16'), '--alpha', O('alpha', '32'), '--lr', O('lr', '0.001'),
        '--steps', O('steps', '240'), '--batch', O('batch', '4'), '--weights', 'stored', '--device', '--seed', O('seed', '7'), '--no-decode']);
}

// ── evaluate ──────────────────────────────────────────────────────────────────────────────────

function evaluate() {
    const reports = [];
    for (const cases of testCases) {
        const name = baseName(cases);
        const base = `${out}/${name}-${think ? 'think' : 'nothink'}.json`;
        if (!existsSync(base)) run(`base ${name}`, bench(cases, base));
        const rft = `${out}/${name}-rft-${think ? 'think' : 'nothink'}.json`;
        if (!existsSync(rft)) run(`rft ${name}`, bench(cases, rft, ['--patch', `${loraDir}/patch.safetensors`, '--compare', base]));
        reports.push([name, base, rft]);
    }
    const hardBase = `${out}/hard-s11-${think ? 'think' : 'nothink'}.json`;
    if (!existsSync(hardBase)) run('hard suite, base', ['--gpu', 'entail', 'bench', container, '--weights', 'stored', '--suite', 'hard', '--seed', '11',
        '--max-tokens', maxTokens, '--report', hardBase, ...(think ? [] : ['--no-think'])]);
    const hardRft = `${out}/hard-s11-rft-${think ? 'think' : 'nothink'}.json`;
    if (!existsSync(hardRft)) run('hard suite, rft', ['--gpu', 'entail', 'bench', container, '--weights', 'stored', '--suite', 'hard', '--seed', '11',
        '--max-tokens', maxTokens, '--report', hardRft, '--patch', `${loraDir}/patch.safetensors`, '--compare', hardBase, ...(think ? [] : ['--no-think'])]);
    reports.push(['hard-s11', hardBase, hardRft]);
    return reports;
}

// The regression gate: the repository's own edit checks (copy fidelity, everyday answering, harmful
// refusal, drift, the first reasoning suite) run unpatched once, then with the LoRA's patch against
// that saved baseline. Exit code 1 is a check that moved past its tolerance.
function regress() {
    const suite = 'benchmarks/check/edit.json';
    const base = `${out}/distil-base.json`;
    // The template's name for "no reasoning": Qwen4's template knows xhigh, high, low and off.
    const effort = O('effort', 'off');
    if (!existsSync(base)) run('distil check, base', ['--gpu', 'distil', 'check', container, '--suite', suite, '--effort', effort, '--save', base]);
    run('distil check, with the LoRA', ['--gpu', 'distil', 'check', container, '--suite', suite, '--effort', effort, '--patch', `${loraDir}/patch.safetensors`, '--baseline', base]);
}

// ── summarize ─────────────────────────────────────────────────────────────────────────────────

function summarize() {
    const reports = [];
    for (const cases of testCases) {
        const name = baseName(cases);
        const base = `${out}/${name}-${think ? 'think' : 'nothink'}.json`, rft = `${out}/${name}-rft-${think ? 'think' : 'nothink'}.json`;
        if (existsSync(base) && existsSync(rft)) reports.push([name, read(base), read(rft)]);
    }
    const hb = `${out}/hard-s11-${think ? 'think' : 'nothink'}.json`, hr = `${out}/hard-s11-rft-${think ? 'think' : 'nothink'}.json`;
    if (existsSync(hb) && existsSync(hr)) reports.push(['hard-s11', read(hb), read(hr)]);
    if (reports.length === 0) { console.log('nothing to summarize'); return; }
    const families = [...new Set(reports.flatMap(([, b]) => Object.keys(b.summary)))].filter((f) => f !== 'overall');
    console.log(`\n${'family'.padEnd(14)}${reports.map(([n]) => `${n} base→rft`.padStart(22)).join('')}`);
    const line = (f) => reports.map(([, b, r]) => {
        const x = b.summary[f], y = r.summary[f];
        return `${x.correct}/${x.count} → ${y.correct}/${y.count}`.padStart(22);
    }).join('');
    for (const f of families) console.log(`${f.padEnd(14)}${line(f)}`);
    console.log(`${'overall'.padEnd(14)}${line('overall')}`);
    const notes = [];
    for (const [name, b, r] of reports) {
        notes.push(`${name}: ${b.summary.overall.correct}/${b.summary.overall.count} → ${r.summary.overall.correct}/${r.summary.overall.count}`);
    }
    writeFileSync(`${out}/summary.txt`, `${notes.join('\n')}\n`);
    for (const n of notes) console.log(n);
}

if (stage === 'sample') sample();
else if (stage === 'filter') filter();
else if (stage === 'train') train();
else if (stage === 'evaluate') evaluate();
else if (stage === 'regress') regress();
else if (stage === 'summarize') summarize();
else if (stage === 'all') { sample(); filter(); train(); evaluate(); regress(); summarize(); }
else { console.log('usage: rft.mjs sample|filter|train|evaluate|regress|summarize|all [options]'); process.exitCode = 2; }
