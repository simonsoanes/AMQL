// Sweep entail self-train settings against a served model (each trial trains hot on its engine).
// Selection uses the dev cases only; test cases are read only with --test, for finalists.
//   node scripts/entail/self_train_sweep.mjs <trials.json> <out-dir> [--test]
// trials.json: { "cli": "...amql-cli.exe", "container": "...", "programs": "a,b,c", "common": [args], "trials": [{ "name", "args": [...] }] }
import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync, existsSync, appendFileSync, mkdirSync } from 'node:fs';

const [trialsPath, outDir] = process.argv.slice(2);
const showTest = process.argv.includes('--test');
const plan = JSON.parse(readFileSync(trialsPath, 'utf8'));
mkdirSync(outDir, { recursive: true });

function score(dir, split, field) {
    const labels = JSON.parse(readFileSync(`${dir}/labels.json`, 'utf8')).labels;
    const byLabel = Object.fromEntries(Object.entries(labels).map(([k, v]) => [v, k]));
    const cases = JSON.parse(readFileSync(`${dir}/candidate/report.json`, 'utf8')).eval.filter(c => c.id.startsWith(split + '-'));
    const name = t => byLabel[(t || '').trim().split(/\s+/)[0]] ?? 'other';
    const programs = new Set(Object.keys(labels).filter(k => k !== 'clarify' && k !== 'normal'));
    const r = { all: 0, n: cases.length, cls: {}, incompleteExec: 0, ordinaryExec: 0 };
    for (const c of cases) {
        const want = name(c.expected), got = name(c[field]);
        r.cls[want] ??= [0, 0];
        r.cls[want][1]++;
        if (want === got) { r.all++; r.cls[want][0]++; }
        if (want === 'clarify' && programs.has(got)) r.incompleteExec++;
        if (want === 'normal' && programs.has(got)) r.ordinaryExec++;
    }
    return r;
}
const fmt = r => `${r.all}/${r.n}  ` + Object.entries(r.cls).map(([k, [a, b]]) => `${k.slice(0, 6)} ${a}/${b}`).join('  ') +
    `  incompl->prog ${r.incompleteExec}  ordinary->prog ${r.ordinaryExec}`;

for (const t of plan.trials) {
    const dir = `${outDir}/${t.name}`;
    if (!existsSync(`${dir}/candidate/report.json`)) {
        const args = ['entail', 'self-train', plan.container, '--program', plan.programs, '--out', dir, ...plan.common, ...t.args];
        const started = Date.now();
        try {
            execFileSync(plan.cli, args, { stdio: ['ignore', 'pipe', 'pipe'], maxBuffer: 64 << 20 });
        } catch (e) {
            console.log(`${t.name.padEnd(28)} FAILED: ${(e.stdout?.toString() ?? '').split('\n').filter(l => l.startsWith('error')).join(' ') || e.message}`);
            continue;
        }
        t.seconds = Math.round((Date.now() - started) / 1000);
    }
    const dev = score(dir, 'dev', 'after'), base = score(dir, 'dev', 'before');
    const line = { name: t.name, args: t.args, seconds: t.seconds, devBefore: base, dev };
    if (showTest) { line.testBefore = score(dir, 'test', 'before'); line.test = score(dir, 'test', 'after'); }
    appendFileSync(`${outDir}/results.jsonl`, JSON.stringify(line) + '\n');
    console.log(`${t.name.padEnd(28)} dev ${fmt(dev)}   (base ${base.all}/${base.n})${showTest ? `   TEST ${fmt(line.test)} (base ${line.testBefore.all})` : ''}`);
}
