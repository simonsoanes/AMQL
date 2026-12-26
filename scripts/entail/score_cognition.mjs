// node scripts/entail/score_cognition.mjs base.json assisted.json
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
const [base, assisted] = process.argv.slice(2).map(path => JSON.parse(readFileSync(path)).cases);
assert.equal(base.length, assisted.length);
function correct(row) {
    const text = row.reply.trim();
    if (row.category === 'literal') return text === row.prompt.split(': ').at(-1);
    if (['guided','instructions'].includes(row.category)) return /(?:^|\n)Answer:\s*([0-9])$/i.exec(text)?.[1] === row.answer;
    return text === row.answer;
}
const groups = {};
for (const [i,a] of base.entries()) {
    const b = assisted[i];
    assert.equal(a.prompt, b.prompt);
    assert.equal(a.answer, b.answer);
    assert.equal(a.category, b.category);
    const g = groups[a.category] ??= {n:0, baseline:0, assisted:0, wins:0, losses:0,
        triggered:0, changed:0, baseTokens:0, assistedTokens:0};
    g.n++;
    g.baseline += +correct(a);
    g.assisted += +correct(b);
    g.wins += +(!correct(a) && correct(b));
    g.losses += +(correct(a) && !correct(b));
    g.triggered += +(b.said > 0);
    g.changed += +(a.reply !== b.reply);
    g.baseTokens += a.tokens;
    g.assistedTokens += b.tokens;
}
console.table(groups);

// Ignore surrounding bold markers on direct replies. Reject extra prose rather
// than interpreting incidental numbers in explanations or unfinished answers.
function answer(row) {
    if (row.category !== 'plain') return correct(row);
    return row.reply.trim().replace(/^\*\*([0-9])\*\*$/, '$1') === row.answer;
}
for (const kind of ['plain','instructions','guided']) {
    const rows = assisted.filter(r => r.category === kind);
    if (!rows.length) continue;
    const control = base.filter(r => r.category === kind);
    const fired = rows.filter(r => r.said);
    console.log(kind, 'answers ignoring bold', control.filter(answer).length,
        '->', rows.filter(answer).length, 'of', rows.length,
        'correct among triggered', fired.filter(answer).length, 'of', fired.length,
        'triggers by helper', Object.entries(Object.groupBy(fired,r => /Write @(\w\w)/.exec(r.prompt)?.[1]))
            .map(([tag,rs]) => tag+'='+rs.length).join(' '));
}
