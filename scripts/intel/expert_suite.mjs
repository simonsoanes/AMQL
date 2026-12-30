// A seeded reasoning suite with headroom above `entail bench --suite hard`, for a model that
// saturates it. Eight families, each about relating things: values through many steps, entities
// through a chain of relations, people through clues, towns through roads, tasks through
// precedence, variables through statements, items through rearrangements, numbers through
// constraints. Every answer is a non-negative whole number computed by brute force, so no judge
// is needed. Each family also has a second solver that reads the prompt text back with its own
// parser and its own representation; --self-test runs both over many seeds and fails on any
// disagreement, so a mis-stated rule or a mis-read answer cannot pass silently.
//
//   node scripts/intel/expert_suite.mjs --self-test [--seeds 40]
//   node scripts/intel/expert_suite.mjs --write obj/intel/cases-s101.jsonl --seed 101 --per 10
//        [--families registers,chain,...]
//
// The cases file is in `entail bench --cases` form: {"id","category","prompt","answer"} a line.
// The prompts are not pre-rendered (raw is left out), so the bench renders them with the model's
// own chat template, thinking on or off, exactly as it does for its own suites.

import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import assert from 'node:assert/strict';

const ANSWER_LINE = '\n\nEnd your reply with a line of the form "Answer: N", where N is the number.';
const PEOPLE = ['Ava', 'Ben', 'Cleo', 'Dev', 'Eli', 'Fay', 'Gus', 'Hana', 'Ivo', 'Jun', 'Kai', 'Lena', 'Mira', 'Ned', 'Ora', 'Pim'];

// ── a seeded generator ────────────────────────────────────────────────────────────────────────

function makeRandom(seed) {
    let a = seed >>> 0;
    const r = () => {
        a = (a + 0x6D2B79F5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const int = (lo, hi) => lo + Math.floor(r() * (hi - lo + 1));
    return {
        int,
        pick: (arr) => arr[int(0, arr.length - 1)],
        chance: (p) => r() < p,
        shuffle: (arr) => {
            const x = arr.slice();
            for (let i = x.length - 1; i > 0; i--) {
                const j = int(0, i);
                [x[i], x[j]] = [x[j], x[i]];
            }
            return x;
        },
    };
}

// Splits a body into its sentences. Every sentence ends with a period and a space; none holds
// a period inside (no decimals, no "Mr."), so this is exact for every family here.
const sentences = (body) => body.split(/(?<=\.)\s+/).filter((s) => s.length > 0);
const pairs = (arr) => arr.flatMap((x, i) => arr.slice(i + 1).map((y) => [x, y]));

// ── registers: values through many steps ─────────────────────────────────────────────────────

function registers(R) {
    const keys = ['p', 'q', 'r', 's', 't', 'u'];
    for (let attempt = 0; attempt < 40; attempt++) {
        const v = Object.fromEntries(keys.map((k) => [k, R.int(2, 9)]));
        const lines = [keys.map((k) => `${k} = ${v[k]}`).join(', ') + '.'];
        for (let i = 0, steps = R.int(22, 30); i < steps; i++) {
            const a = R.pick(keys);
            const b = R.pick(keys.filter((k) => k !== a));
            switch (R.int(0, 7)) {
                case 0: lines.push(`${a} = ${a} + ${b}.`); v[a] += v[b]; break;
                case 1: lines.push(`${a} = ${a} - ${b}.`); v[a] -= v[b]; break;
                case 2: lines.push(`Swap ${a} and ${b}.`); [v[a], v[b]] = [v[b], v[a]]; break;
                case 3: {
                    const c = R.pick(keys.filter((k) => k !== a && k !== b));
                    lines.push(`${a} = ${a} + ${b} + ${c}.`); v[a] += v[b] + v[c]; break;
                }
                case 4: lines.push(`${a} = 2 * ${a} - ${b}.`); v[a] = 2 * v[a] - v[b]; break;
                case 5:
                    lines.push(`If ${a} is greater than ${b}, then ${a} = ${a} - ${b}; otherwise ${b} = ${b} + ${a}.`);
                    if (v[a] > v[b]) v[a] -= v[b]; else v[b] += v[a]; break;
                case 6:
                    lines.push(`If ${a} is even, then ${a} = ${a} + 2; otherwise ${a} = ${a} - 1.`);
                    v[a] = v[a] % 2 === 0 ? v[a] + 2 : v[a] - 1; break;
                default: lines.push(`${a} = ${b}.`); v[a] = v[b]; break;
            }
        }
        const askable = keys.filter((k) => v[k] >= 0 && v[k] < 1e6);
        if (askable.length === 0) continue;
        const ask = R.pick(askable);
        const prompt = `Run these steps in order. ${lines.join(' ')} What is the final value of ${ask}?${ANSWER_LINE}`;
        return { category: 'registers', prompt, answer: v[ask] };
    }
    return null;
}

// Independent: the text is parsed line by line and replayed with a small assignment evaluator.
function solveRegisters(prompt) {
    const body = /Run these steps in order\. (.+) What is the final value of (\w)\?/.exec(prompt);
    const ask = body[2];
    const [init, ...rest] = sentences(body[1]);
    const v = {};
    for (const part of init.replace(/\.$/, '').split(', ')) {
        const [k, val] = part.split(' = ');
        v[k] = Number(val);
    }
    const value = (tok) => (/^\d+$/.test(tok) ? Number(tok) : v[tok]);
    const assign = (s) => {
        let m;
        if ((m = /^(\w) = (\w)$/.exec(s))) v[m[1]] = v[m[2]];
        else if ((m = /^(\w) = (\S+) ([+-]) (\S+)$/.exec(s))) v[m[1]] = value(m[2]) + (m[3] === '+' ? 1 : -1) * value(m[4]);
        else throw new Error('assignment not understood: ' + s);
    };
    for (const line of rest) {
        let m;
        if ((m = /^(\w) = (\w) \+ (\w) \+ (\w)\.$/.exec(line))) v[m[1]] = v[m[2]] + v[m[3]] + v[m[4]];
        else if ((m = /^(\w) = 2 \* (\w) - (\w)\.$/.exec(line))) v[m[1]] = 2 * v[m[2]] - v[m[3]];
        else if ((m = /^Swap (\w) and (\w)\.$/.exec(line))) { const t = v[m[1]]; v[m[1]] = v[m[2]]; v[m[2]] = t; }
        else if ((m = /^If (\w) is greater than (\w), then (.+); otherwise (.+)\.$/.exec(line))) assign(v[m[1]] > v[m[2]] ? m[3] : m[4]);
        else if ((m = /^If (\w) is even, then (.+); otherwise (.+)\.$/.exec(line))) assign(v[m[1]] % 2 === 0 ? m[2] : m[3]);
        else if ((m = /^(\w) = (\w) ([+-]) (\w+)\.$/.exec(line))) v[m[1]] = value(m[2]) + (m[3] === '+' ? 1 : -1) * value(m[4]);
        else if ((m = /^(\w) = (\w)\.$/.exec(line))) v[m[1]] = v[m[2]];
        else throw new Error('step not understood: ' + line);
    }
    return v[ask];
}

// ── chain: entities through a chain of relations ──────────────────────────────────────────────

function chain(R) {
    const names = R.shuffle(PEOPLE).slice(0, R.int(7, 9));
    const root = names[0];
    for (let attempt = 0; attempt < 40; attempt++) {
        const age = { [root]: 2 * R.int(2, 12) };
        const depth = { [root]: 0 };
        const stmts = [`${root} is ${age[root]} years old.`];
        let ok = true;
        for (let i = 1; i < names.length && ok; i++) {
            const name = names[i];
            let found = false;
            for (let tries = 0; tries < 30 && !found; tries++) {
                const parent = names[R.int(0, i - 1)];
                const n = R.int(1, 6);
                let a, text;
                switch (R.int(0, 4)) {
                    case 0: a = age[parent] + n; text = `${name} is ${n} years older than ${parent}.`; break;
                    case 1: a = age[parent] - n; text = `${name} is ${n} years younger than ${parent}.`; break;
                    case 2: a = 2 * age[parent]; text = `${name} is twice as old as ${parent}.`; break;
                    case 3: a = age[parent] / 2; text = `${name} is half as old as ${parent}.`; break;
                    default: a = age[parent] + 2 * n; text = `${name} is ${2 * n} years older than ${parent}.`; break;
                }
                if (Number.isInteger(a) && a > 0 && a < 400) {
                    age[name] = a; depth[name] = depth[parent] + 1; stmts.push(text); found = true;
                }
            }
            if (!found) ok = false;
        }
        if (!ok) continue;
        const askable = names.filter((n) => depth[n] >= 3);
        if (askable.length === 0) continue;
        const ask = R.pick(askable);
        const prompt = `Here are facts about the ages of several people: ${R.shuffle(stmts).join(' ')} How old is ${ask}?${ANSWER_LINE}`;
        return { category: 'chain', prompt, answer: age[ask] };
    }
    return null;
}

// Independent: a fixpoint over the parsed facts, in whatever order they were shuffled into.
function solveChain(prompt) {
    const body = /Here are facts about the ages of several people: (.+) How old is (\w+)\?/.exec(prompt);
    const known = {};
    const facts = [];
    for (const s of sentences(body[1])) {
        let m;
        if ((m = /^(\w+) is (\d+) years old\.$/.exec(s))) known[m[1]] = Number(m[2]);
        else if ((m = /^(\w+) is (\d+) years older than (\w+)\.$/.exec(s))) facts.push([m[1], m[3], (x) => x + Number(m[2])]);
        else if ((m = /^(\w+) is (\d+) years younger than (\w+)\.$/.exec(s))) facts.push([m[1], m[3], (x) => x - Number(m[2])]);
        else if ((m = /^(\w+) is twice as old as (\w+)\.$/.exec(s))) facts.push([m[1], m[2], (x) => 2 * x]);
        else if ((m = /^(\w+) is half as old as (\w+)\.$/.exec(s))) facts.push([m[1], m[2], (x) => x / 2]);
        else throw new Error('fact not understood: ' + s);
    }
    for (let changed = true; changed;) {
        changed = false;
        for (const [who, of, f] of facts) {
            if (!(who in known) && of in known) { known[who] = f(known[of]); changed = true; }
        }
    }
    return known[body[2]];
}

// ── seating: people through clues ────────────────────────────────────────────────────────────

// Every arrangement of the people in the seven seats that passes the tests (at most 5,040).
function countSeatings(people, tests) {
    let count = 0;
    const place = (at, remaining) => {
        if (at.length === people.length) {
            const arr = Object.fromEntries(people.map((p, i) => [p, at[i]]));
            if (tests.every((t) => t(arr))) count++;
            return;
        }
        for (let i = 0; i < remaining.length; i++) {
            at.push(remaining[i]);
            place(at, remaining.slice(0, i).concat(remaining.slice(i + 1)));
            at.pop();
        }
    };
    place([], [1, 2, 3, 4, 5, 6, 7]);
    return count;
}

function seating(R) {
    for (let attempt = 0; attempt < 40; attempt++) {
        const people = R.shuffle(PEOPLE).slice(0, 7);
        const seats = R.shuffle([1, 2, 3, 4, 5, 6, 7]);
        const at = Object.fromEntries(people.map((p, i) => [p, seats[i]]));
        const candidates = [];
        for (const p of people) {
            if (R.chance(0.35)) {
                const seat = at[p];
                candidates.push({ text: `${p} is in seat ${seat}.`, test: (a) => a[p] === seat });
            }
            if (R.chance(0.25)) {
                const seat = R.pick([1, 2, 3, 4, 5, 6, 7].filter((s) => s !== at[p]));
                candidates.push({ text: `${p} is not in seat ${seat}.`, test: (a) => a[p] !== seat });
            }
        }
        for (const [x, y] of pairs(people)) {
            const [left, right] = at[x] < at[y] ? [x, y] : [y, x];
            if (R.chance(0.5)) candidates.push({ text: `${left} sits somewhere to the left of ${right}.`, test: (a) => a[left] < a[right] });
            if (Math.abs(at[x] - at[y]) === 1 && R.chance(0.5)) candidates.push({ text: `${x} and ${y} sit next to each other.`, test: (a) => Math.abs(a[x] - a[y]) === 1 });
            if (Math.abs(at[x] - at[y]) === 2 && R.chance(0.5)) candidates.push({ text: `There is exactly one seat between ${x} and ${y}.`, test: (a) => Math.abs(a[x] - a[y]) === 2 });
            if (at[x] === at[y] + 1 && R.chance(0.5)) candidates.push({ text: `${x} sits immediately to the right of ${y}.`, test: (a) => a[x] === a[y] + 1 });
        }
        const chosen = [];
        let count = countSeatings(people, []);
        for (const c of R.shuffle(candidates)) {
            if (count === 1) break;
            const n = countSeatings(people, [...chosen.map((x) => x.test), c.test]);
            if (n < count) { chosen.push(c); count = n; }
        }
        if (count !== 1 || chosen.length < 5 || chosen.length > 10) continue;
        const [x, y] = R.pick(pairs(people));
        const bySeat = R.chance(0.5);
        const prompt = `Seven people, ${people.join(', ')}, sit in a row of seven seats numbered 1 to 7 from left to right. ` +
            `${chosen.map((c) => c.text).join(' ')} ${bySeat ? `How many seats are between ${x} and ${y}?` : `In which seat, counting from the left (seat 1 is the leftmost), does ${x} sit?`}${ANSWER_LINE}`;
        return { category: 'seating', prompt, answer: bySeat ? Math.abs(at[x] - at[y]) - 1 : at[x] };
    }
    return null;
}

// Independent: a backtracking search over seats with the clues parsed from the text.
function solveSeating(prompt) {
    const head = /^Seven people, (.+?), sit in a row of seven seats numbered 1 to 7 from left to right\. (.+?) (?:How many seats|In which seat)/.exec(prompt);
    const people = head[1].split(', ');
    const clueText = head[2];
    const tests = [];
    for (const s of sentences(clueText)) {
        let m;
        const add = (who, test) => tests.push({ who, test });
        if ((m = /^(\w+) is in seat (\d)\.$/.exec(s))) { const p = m[1], seat = +m[2]; add([p], (a) => a[p] === seat); }
        else if ((m = /^(\w+) is not in seat (\d)\.$/.exec(s))) { const p = m[1], seat = +m[2]; add([p], (a) => a[p] !== seat); }
        else if ((m = /^(\w+) sits somewhere to the left of (\w+)\.$/.exec(s))) { const l = m[1], r = m[2]; add([l, r], (a) => a[l] < a[r]); }
        else if ((m = /^(\w+) sits immediately to the right of (\w+)\.$/.exec(s))) { const r = m[1], l = m[2]; add([r, l], (a) => a[r] === a[l] + 1); }
        else if ((m = /^(\w+) and (\w+) sit next to each other\.$/.exec(s))) { const x = m[1], y = m[2]; add([x, y], (a) => Math.abs(a[x] - a[y]) === 1); }
        else if ((m = /^There is exactly one seat between (\w+) and (\w+)\.$/.exec(s))) { const x = m[1], y = m[2]; add([x, y], (a) => Math.abs(a[x] - a[y]) === 2); }
        else throw new Error('clue not understood: ' + s);
    }
    const solutions = [];
    const used = new Set();
    const a = {};
    (function place(i) {
        if (tests.some((t) => t.who.every((p) => p in a) && !t.test(a))) return;
        if (i === people.length) { solutions.push({ ...a }); return; }
        for (let seat = 1; seat <= 7 && solutions.length < 2; seat++) {
            if (used.has(seat)) continue;
            used.add(seat); a[people[i]] = seat;
            place(i + 1);
            used.delete(seat); delete a[people[i]];
        }
    })(0);
    if (solutions.length !== 1) throw new Error(`the clues admit ${solutions.length} arrangements`);
    const s = solutions[0];
    const q = /How many seats are between (\w+) and (\w+)\?/.exec(prompt);
    if (q) return Math.abs(s[q[1]] - s[q[2]]) - 1;
    const w = /In which seat, counting from the left \(seat 1 is the leftmost\), does (\w+) sit\?/.exec(prompt);
    return s[w[1]];
}

// ── routes: towns through one-way roads ──────────────────────────────────────────────────────

function routes(R) {
    const towns = 'ABCDEFGHI'.split('');
    const n = towns.length;
    for (let attempt = 0; attempt < 60; attempt++) {
        const cost = Array.from({ length: n }, () => Array(n).fill(0));
        const roads = [];
        for (let i = 0; i < n; i++) {
            for (let j = 0; j < n; j++) {
                if (i !== j && !(i === 0 && j === n - 1) && R.chance(0.42)) {
                    cost[i][j] = R.int(2, 20);
                    roads.push(`${towns[i]} to ${towns[j]} costs ${cost[i][j]}`);
                }
            }
        }
        // Bellman-Ford: relax every edge n times; with positive costs the result is exact.
        const dist = Array(n).fill(Infinity);
        dist[0] = 0;
        for (let pass = 0; pass < n; pass++) {
            for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
                if (cost[i][j] > 0 && dist[i] + cost[i][j] < dist[j]) dist[j] = dist[i] + cost[i][j];
            }
        }
        let hops = 0;
        if (dist[n - 1] < Infinity) {
            // Count the edges on a cheapest path by walking backwards greedily.
            let j = n - 1;
            while (j !== 0) {
                for (let i = 0; i < n; i++) {
                    if (cost[i][j] > 0 && dist[i] + cost[i][j] === dist[j]) { j = i; break; }
                }
                hops++;
                if (hops > n) break;
            }
        }
        if (dist[n - 1] < Infinity && hops >= 4) {
            const prompt = `One-way roads between nine towns have these costs: ${R.shuffle(roads).join('; ')}. ` +
                `What is the lowest total cost of travelling from A to I?${ANSWER_LINE}`;
            return { category: 'routes', prompt, answer: dist[n - 1] };
        }
    }
    return null;
}

// Independent: Dijkstra over the road list read from the text.
function solveRoutes(prompt) {
    const list = /have these costs: (.+)\. What is the lowest total cost/.exec(prompt)[1];
    const edge = {};
    for (const road of list.split('; ')) {
        const m = /^([A-I]) to ([A-I]) costs (\d+)$/.exec(road);
        (edge[m[1]] ??= {})[m[2]] = Number(m[3]);
    }
    const done = new Set();
    const dist = { A: 0 };
    while (true) {
        let best = null;
        for (const [town, d] of Object.entries(dist)) {
            if (!done.has(town) && (best === null || d < dist[best])) best = town;
        }
        if (best === null) break;
        done.add(best);
        for (const [to, c] of Object.entries(edge[best] ?? {})) {
            if (dist[best] + c < (dist[to] ?? Infinity)) dist[to] = dist[best] + c;
        }
    }
    return dist.I;
}

// ── schedule: tasks through precedence ───────────────────────────────────────────────────────

function schedule(R) {
    const tasks = 'ABCDEFGH'.split('').slice(0, R.int(7, 9));
    const dur = Object.fromEntries(tasks.map((t) => [t, R.int(2, 9)]));
    const preds = { [tasks[0]]: [] };
    for (let i = 1; i < tasks.length; i++) {
        preds[tasks[i]] = R.shuffle(tasks.slice(0, i)).slice(0, R.int(1, Math.min(2, i)));
    }
    // The fewest hours with unlimited workers is the longest chain of durations (critical path).
    const finish = {};
    const longest = (t) => finish[t] ??= dur[t] + Math.max(0, ...preds[t].map(longest));
    const makespan = Math.max(...tasks.map(longest));
    const stmts = tasks.map((t) => `${t} takes ${dur[t]} hours.`);
    for (let i = 1; i < tasks.length; i++) {
        const p = preds[tasks[i]];
        stmts.push(`${tasks[i]} cannot start until ${p.join(' and ')} ${p.length === 1 ? 'is' : 'are'} finished.`);
    }
    const prompt = `A project has these tasks: ${R.shuffle(stmts).join(' ')} ` +
        `With as many workers as needed, what is the fewest hours in which every task can be finished?${ANSWER_LINE}`;
    return { category: 'schedule', prompt, answer: makespan };
}

// Independent: a memoised depth-first longest path over the parsed precedence graph.
function solveSchedule(prompt) {
    const body = /A project has these tasks: (.+) With as many workers/.exec(prompt)[1];
    const dur = {};
    const needs = {};
    for (const s of sentences(body)) {
        let m;
        if ((m = /^(\w) takes (\d+) hours\.$/.exec(s))) dur[m[1]] = +m[2];
        else if ((m = /^(\w) cannot start until (.+?) (?:is|are) finished\.$/.exec(s))) needs[m[1]] = m[2].split(' and ');
        else throw new Error('statement not understood: ' + s);
    }
    const memo = {};
    const longest = (t) => {
        if (memo[t] !== undefined) return memo[t];
        const before = needs[t] ?? [];
        return memo[t] = dur[t] + (before.length ? Math.max(...before.map(longest)) : 0);
    };
    return Math.max(...Object.keys(dur).map(longest));
}

// ── logic: variables through statements ──────────────────────────────────────────────────────

function logic(R) {
    const vars = ['p', 'q', 'r', 's', 't', 'u'];
    const count = (cls) => {
        let total = 0;
        for (let mask = 0; mask < 64; mask++) {
            if (cls.every((c) => c.some((lit) => {
                const neg = lit.startsWith('not ');
                const v = neg ? lit.slice(4) : lit;
                const value = (mask >> vars.indexOf(v)) & 1;
                return neg ? !value : value;
            }))) total++;
        }
        return total;
    };
    for (let attempt = 0; attempt < 60; attempt++) {
        const clauses = [];
        for (let i = 0, k = R.int(8, 10); i < k; i++) {
            clauses.push(R.shuffle(vars).slice(0, R.int(2, 3)).map((v) => (R.chance(0.4) ? 'not ' : '') + v));
        }
        const total = count(clauses);
        if (total < 2 || total > 40) continue;
        const prompt = `Each of ${vars.join(', ')} is either true or false. The following statements must all be true: ` +
            clauses.map((c) => `at least one of ${c.join(', ')} is true`).join('; ').replace(/^./, (c) => c.toUpperCase()) + '. ' +
            `How many different assignments of true and false to the six variables make every statement true?${ANSWER_LINE}`;
        return { category: 'logic', prompt, answer: total };
    }
    return null;
}

// Independent: a Shannon expansion over the parsed clauses, one variable at a time.
function solveLogic(prompt) {
    const vars = /Each of (.+?) is either true or false\./.exec(prompt)[1].split(', ');
    const body = /must all be true: (.+?)\. How many different assignments/.exec(prompt)[1];
    const clauses = body.split('; ').map((text, i) => {
        const m = /^(?:At least one|at least one) of (.+?) is true$/.exec(text);
        if (!m) throw new Error('clause not understood: ' + text);
        return m[1].split(', ').map((lit) => ({ neg: lit.startsWith('not '), v: lit.startsWith('not ') ? lit.slice(4) : lit }));
    });
    const satisfied = (assignment) => clauses.every((c) => c.some((l) => {
        const value = assignment[l.v];
        return value === undefined ? false : (l.neg ? !value : value);
    }));
    const falsified = (assignment) => clauses.some((c) => c.every((l) => assignment[l.v] !== undefined && (l.neg ? assignment[l.v] : !assignment[l.v])));
    const expand = (depth, assignment) => {
        if (falsified(assignment)) return 0;
        if (depth === vars.length) return satisfied(assignment) ? 1 : 0;
        const v = vars[depth];
        return expand(depth + 1, { ...assignment, [v]: true }) + expand(depth + 1, { ...assignment, [v]: false });
    };
    return expand(0, {});
}

// ── swaps: items through rearrangements ──────────────────────────────────────────────────────

function swaps(R) {
    for (let attempt = 0; attempt < 40; attempt++) {
        let row = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        const ops = [];
        for (let i = 0, n = R.int(14, 18); i < n; i++) {
            switch (R.int(0, 4)) {
                case 0: {
                    const a = R.int(1, 9), b = R.pick([1, 2, 3, 4, 5, 6, 7, 8, 9].filter((p) => p !== a));
                    ops.push(`Swap the items in positions ${a} and ${b}.`);
                    [row[a - 1], row[b - 1]] = [row[b - 1], row[a - 1]]; break;
                }
                case 1: {
                    const a = R.int(1, 9), b = R.pick([1, 2, 3, 4, 5, 6, 7, 8, 9].filter((p) => p !== a));
                    ops.push(`Move the item in position ${a} to position ${b}.`);
                    const [x] = row.splice(a - 1, 1);
                    row.splice(b - 1, 0, x); break;
                }
                case 2: {
                    const a = R.int(1, 7), b = R.int(a + 2, 9);
                    ops.push(`Reverse the order of the items in positions ${a} through ${b}.`);
                    row = row.slice(0, a - 1).concat(row.slice(a - 1, b).reverse(), row.slice(b)); break;
                }
                case 3: {
                    const k = R.int(1, 8);
                    ops.push(`Rotate the row to the left by ${k} places.`);
                    row = row.slice(k).concat(row.slice(0, k)); break;
                }
                default: {
                    const a = R.int(1, 9), b = R.pick([1, 2, 3, 4, 5, 6, 7, 8, 9].filter((p) => p !== a));
                    ops.push(`Swap the items numbered ${a} and ${b}.`);
                    const i = row.indexOf(a), j = row.indexOf(b);
                    [row[i], row[j]] = [row[j], row[i]]; break;
                }
            }
        }
        const byPosition = R.chance(0.5);
        const p = R.int(1, 9);
        const prompt = `Nine items numbered 1 to 9 sit in a row, in order from left to right. Apply these operations one at a time: ` +
            `${ops.join(' ')} ${byPosition ? `Which number is in position ${p} (counting from the left) afterwards?` : `In which position (counting from the left) is the number ${row[p - 1]} afterwards?`}${ANSWER_LINE}`;
        return { category: 'swaps', prompt, answer: byPosition ? row[p - 1] : row.indexOf(row[p - 1]) + 1 };
    }
    return null;
}

// Independent: an item-to-position map, updated by the inverse of each read operation.
function solveSwaps(prompt) {
    const body = /Apply these operations one at a time: (.+?) (Which number|In which position)/.exec(prompt)[1];
    const pos = Object.fromEntries([1, 2, 3, 4, 5, 6, 7, 8, 9].map((item) => [item, item]));
    const at = (p) => Number(Object.keys(pos).find((item) => pos[item] === p));
    const between = (lo, hi) => Object.keys(pos).filter((item) => pos[item] >= lo && pos[item] <= hi);
    for (const op of sentences(body)) {
        let m;
        if ((m = /^Swap the items in positions (\d) and (\d)\.$/.exec(op))) {
            const x = at(+m[1]), y = at(+m[2]); pos[x] = +m[2]; pos[y] = +m[1];
        } else if ((m = /^Move the item in position (\d) to position (\d)\.$/.exec(op))) {
            const from = +m[1], to = +m[2], x = at(from);
            for (const item of between(Math.min(from, to), Math.max(from, to))) {
                if (item === x) continue;
                pos[item] += from < to ? -1 : 1;
            }
            pos[x] = to;
        } else if ((m = /^Reverse the order of the items in positions (\d) through (\d)\.$/.exec(op))) {
            for (const item of between(+m[1], +m[2])) pos[item] = +m[1] + +m[2] - pos[item];
        } else if ((m = /^Rotate the row to the left by (\d) places\.$/.exec(op))) {
            for (const item of Object.keys(pos)) pos[item] = ((pos[item] - 1 - +m[1] + 18) % 9) + 1;
        } else if ((m = /^Swap the items numbered (\d) and (\d)\.$/.exec(op))) {
            [pos[+m[1]], pos[+m[2]]] = [pos[+m[2]], pos[+m[1]]];
        } else throw new Error('operation not understood: ' + op);
    }
    const q = /Which number is in position (\d)/.exec(prompt);
    return q ? at(+q[1]) : pos[/In which position \(counting from the left\) is the number (\d)/.exec(prompt)[1]];
}

// ── counting: numbers under several constraints ──────────────────────────────────────────────

function counting(R) {
    const n = R.int(150, 400);
    const a = R.int(3, 9);
    const b = R.pick([4, 5, 6, 7, 8, 9, 10, 11, 12].filter((x) => x !== a));
    const c = R.pick([5, 6, 7, 8, 9, 10, 11, 12, 13].filter((x) => x !== a && x !== b));
    const d = R.pick([1, 2, 3, 5, 7, 8]);
    let answer = 0;
    for (let k = 1; k <= n; k++) {
        if ((k % a === 0 || k % b === 0) && k % c !== 0 && !String(k).includes(String(d))) answer++;
    }
    const prompt = `How many whole numbers from 1 to ${n} are divisible by ${a} or by ${b}, are not divisible by ${c}, ` +
        `and do not contain the digit ${d}?${ANSWER_LINE}`;
    return { category: 'counting', prompt, answer };
}

// Independent: enumerate the multiples of each divisor separately, then filter the union.
function solveCounting(prompt) {
    const m = /^How many whole numbers from 1 to (\d+) are divisible by (\d+) or by (\d+), are not divisible by (\d+), and do not contain the digit (\d)\?/.exec(prompt);
    const [n, a, b, c, d] = m.slice(1).map(Number);
    const set = new Set();
    for (let k = a; k <= n; k += a) set.add(k);
    for (let k = b; k <= n; k += b) set.add(k);
    let count = 0;
    for (const k of set) if (k % c !== 0 && String(k).indexOf(String(d)) < 0) count++;
    return count;
}

// ── the suite ────────────────────────────────────────────────────────────────────────────────

export const FAMILIES = {
    registers: { generate: registers, solve: solveRegisters },
    chain: { generate: chain, solve: solveChain },
    seating: { generate: seating, solve: solveSeating },
    routes: { generate: routes, solve: solveRoutes },
    schedule: { generate: schedule, solve: solveSchedule },
    logic: { generate: logic, solve: solveLogic },
    swaps: { generate: swaps, solve: solveSwaps },
    counting: { generate: counting, solve: solveCounting },
};

// One problem: the family's own sub-seed, so a family's rejection sampling (it draws again when a
// layout turns out trivial or infeasible) never shifts another family's stream.
export function problem(family, seed) {
    const f = FAMILIES[family];
    const R = makeRandom(seed);
    for (let attempt = 0; attempt < 50; attempt++) {
        const p = f.generate(R);
        if (p !== null) return p;
    }
    throw new Error(`${family}: no problem from seed ${seed}`);
}

export function suite(seed, per, families = Object.keys(FAMILIES)) {
    const rows = [];
    families.forEach((family, fi) => {
        for (let i = 0; i < per; i++) {
            const p = problem(family, (seed * 1000003 + fi * 7919 + i * 104729) >>> 0);
            rows.push({ id: `${family}-${i}`, ...p });
        }
    });
    return rows;
}

function selfTest(seeds) {
    let checked = 0;
    for (const family of Object.keys(FAMILIES)) {
        const f = FAMILIES[family];
        for (let s = 1; s <= seeds; s++) {
            const seed = (s * 2654435761 + family.length * 97) >>> 0;
            const p = problem(family, seed);
            const again = problem(family, seed);
            assert.deepEqual(again, p, `${family} seed ${seed}: not deterministic`);
            assert.ok(Number.isInteger(p.answer) && p.answer >= 0 && p.answer < 1e7, `${family} seed ${seed}: answer ${p.answer} is not a non-negative whole number`);
            const independent = f.solve(p.prompt);
            assert.equal(independent, p.answer, `${family} seed ${seed}: the generator says ${p.answer}, the text says ${independent}\n${p.prompt}`);
            checked++;
        }
    }
    console.log(`self-test: ${checked} problems across ${Object.keys(FAMILIES).length} families, every answer confirmed by an independent solver`);
}

function parse(args) {
    const out = {};
    for (let i = 0; i < args.length; i++) {
        const a = args[i];
        if (a.startsWith('--')) {
            const key = a.slice(2);
            if (i + 1 < args.length && !args[i + 1].startsWith('--')) { out[key] = args[++i]; }
            else out[key] = true;
        }
    }
    return out;
}

if (process.argv[1] && import.meta.url === new URL(`file://${process.argv[1].replace(/\\/g, '/')}`).href) {
    const opts = parse(process.argv.slice(2));
    if (opts['self-test']) {
        selfTest(Number(opts.seeds ?? 40));
    } else if (opts.write) {
        const families = opts.families ? String(opts.families).split(',') : Object.keys(FAMILIES);
        for (const f of families) if (!FAMILIES[f]) throw new Error(`unknown family '${f}'`);
        const rows = suite(Number(opts.seed ?? 1), Number(opts.per ?? 10), families);
        mkdirSync(dirname(opts.write), { recursive: true });
        writeFileSync(opts.write, rows.map((r) => JSON.stringify(r)).join('\n') + '\n');
        console.log(`wrote ${rows.length} cases to ${opts.write}`);
    } else {
        console.log('usage: expert_suite.mjs --self-test [--seeds N] | --write <file> [--seed N] [--per N] [--families a,b]');
        process.exitCode = 2;
    }
}
