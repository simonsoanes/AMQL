// Goal-stack against the model alone, on longer push/pop sequences than the first benchmark.
// node bench_goal_stack.mjs cases <out.jsonl> [seed]      writes the cases (answers from a plain stack here, not the adapter)
// node bench_goal_stack.mjs score <cases.jsonl> <name=report.json>...
import {readFileSync, writeFileSync} from 'node:fs';

const [mode, file, ...rest] = process.argv.slice(2);
const jobs = ['the invoice', 'the backup', 'the report', 'the build', 'the email', 'the audit', 'the survey', 'the rota', 'the budget'];

if (mode === 'cases') {
    let state = Number(rest[0] ?? 20261227) >>> 0;
    const random = n => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return Math.floor(state / 4294967296 * n); };
    const rows = [];
    // limit 4 is what the adapter holds; "deep" goes past it and is asked directly only.
    for (const [group, length, limit] of [['6', 6, 4], ['10', 10, 4], ['16', 16, 4], ['24', 24, 4], ['40', 40, 4], ['deep', 24, 8]]) {
        for (let n = 0; n < 10; n++) {
            const stack = [], ops = [];
            while (ops.length < length) {
                const left = length - ops.length;
                const push = stack.length === 0 || (stack.length < limit && random(100) < 55);
                if (!push && stack.length === 1 && left === 1) { ops.push(random(9) + 1); stack.push(ops.at(-1)); continue; }
                if (push) { const v = random(9) + 1; ops.push(v); stack.push(v); }
                else { ops.push(0); stack.pop(); }
            }
            if (!stack.length) { ops.push(random(9) + 1); stack.push(ops.at(-1)); }
            const answer = stack.at(-1);
            const terse = ops.map(v => v ? 'push ' + v : 'pop').join(', ');
            const story = ops.map(v => v ? `I started on job ${v} (${jobs[v - 1]}), setting aside whatever I was doing.` :
                'I finished the job I was on and went back to the one before it.').join(' ');
            const frame = '@1G' + ops.map(v => v ? '1a' + v : '2a0').join('') + '9a0';
            const forms = {
                terse: [`Start with an empty stack. ${terse[0].toUpperCase() + terse.slice(1)}. What is on top?`, ''],
                story: [`${story} Which job number am I working on now?`, ' A job started is a push of its number; a job finished is a pop.']
            };
            for (const [form, [question, hint]] of Object.entries(forms)) {
                rows.push({category: `plain-${form}-${group}`, prompt: question + ' Reply with just the digit.', answer});
                if (limit > 4) continue;
                rows.push({category: `tool-${form}-${group}`, frame, answer, max_tokens: 3 * ops.length + 40, prompt:
                    'First encode the events using this helper. Write @1G followed by one triple per event, no whitespace: ' +
                    '1a and the digit for a push, 2a0 for a pop.' + hint + ' End with 9a0, immediately followed by its one-digit result. ' +
                    'Then repeat the result on a new line as Answer: N.\nExample request: Push 4, push 7, pop. Top?\nExample response:\n' +
                    '@1G1a41a72a09a04\nAnswer: 4\nNew request: ' + question +
                    '\nOutput exactly two lines. No explanation or formatting. Start with @.'});
            }
        }
    }
    writeFileSync(file, rows.map(r => JSON.stringify(r)).join('\n') + '\n');
    console.log(rows.length, 'cases');
} else if (mode === 'score') {
    const truth = readFileSync(file, 'utf8').trim().split('\n').map(l => JSON.parse(l));
    const byPrompt = new Map(truth.map(t => [t.prompt, t]));
    for (const spec of rest) {
        const [name, path] = spec.split('=');
        const {cases} = JSON.parse(readFileSync(path, 'utf8'));
        const groups = {};
        for (const c of cases) {
            const t = byPrompt.get(c.prompt);
            if (!t) throw Error('Unknown prompt in ' + path);
            const reply = (c.reply ?? '').split('</think>').at(-1).trim();
            const tool = t.category.startsWith('tool');
            const got = tool ? /(?:^|\n)Answer:\s*\**([0-9])\**\s*$/i.exec(reply)?.[1]
                : /^\**([0-9])\**\.?$/.exec(reply)?.[1] ?? /([0-9])\**\.?\s*$/.exec(reply)?.[1];
            const g = groups[t.category] ??= {n: 0, right: 0, fired: 0, frame: 0, tokens: 0};
            g.n++;
            g.right += +(got === String(t.answer));
            g.fired += +((c.said ?? 0) > 0);
            g.frame += +(tool && reply.split('\n')[0].trim() === t.frame + t.answer);
            g.tokens += c.tokens ?? c.generated ?? 0;
        }
        console.log(name);
        console.table(groups);
    }
} else throw Error('cases or score');
