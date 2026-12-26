import {program} from './cognition_frame.mjs';

const reasoning = (...args) => program('reasoning', ...args);
const slots = (write, read = 'entail result = prev[k] when slot == k') => `
for k in 0 to 3
    entail cell[k] = prev[k] when not begin_frame, not changed[k]
    ${write}
    ${read}
end`;
const assign = 'entail cell[k] = value + 1 when changed[k]';

reasoning('contradiction', '1C', '1', '1 assert. Query 1 if conflicting values ever asserted, 0 if consistent, X if absent.', `
state conflict[4], earlier[4]
${slots(assign, `carry earlier[k] from conflict[k]
    entail conflict[k] when earlier[k], not begin_frame
    entail conflict[k] when changed[k], not earlier[k], prev[k] >= 1, prev[k] - value >= 2
    entail conflict[k] when changed[k], not earlier[k], prev[k] >= 1, value - prev[k] >= 0
    entail result = earlier[k] + 1 when slot == k, prev[k] >= 1`)}`);

reasoning('constraints', '1R', '12', '1 require, 2 satisfy. Query 0 pending, 1 satisfied, X undeclared.',
    slots(`entail cell[k] when changed[k], action[1]
    entail cell[k] = 2 when changed[k], action[2], prev[k] >= 1`));

reasoning('assumptions', '1A', '12', '1 assume, 2 establish. Query 1 assumed, 2 established, X absent.',
    slots(`entail cell[k] = 2 when changed[k], action[1]
    entail cell[k] = 3 when changed[k], action[2]`));

reasoning('verify', '1V', '1', '1 set operands a,b. Query a for sum or b for difference against final digit.', `
${slots(assign, '')}
entail result when slot == 0, prev[0] >= 1, prev[1] >= 1
entail result when slot == 1, prev[0] >= 1, prev[1] >= 1
entail result when slot == 0, prev[0] >= 1, prev[1] >= 1, prev[0] + prev[1] - value == 2
entail result when slot == 1, prev[0] >= 1, prev[1] >= 1, prev[0] - prev[1] - value == 0`);

reasoning('goal-stack', '1G', '12', '1 push digit, 2 pop. Query top. Empty or depth overflow returns X.', `
state push, pop, overflow, failed
carry failed from overflow
entail push when update, action[1]
entail pop when update, action[2]
entail overflow when failed, not begin_frame
entail overflow when push, not failed, prev[3] >= 1
for k in 0 to 3
    entail cell[k] = prev[k] when not update, not begin_frame
end
entail cell[0] = value + 1 when push
for k in 1 to 3
    entail cell[k] = prev[k-1] when push
    entail cell[k-1] = prev[k] when pop
end
entail result = prev[0] when not failed`);

reasoning('backtrack', '1B', '123', '1 set, 2 snapshot all, 3 restore all on explicit failure. Query value.', `
state saved[4], prior[4], save_now, restore_now
entail save_now when update, action[2]
entail restore_now when update, action[3]
for k in 0 to 3
    carry prior[k] from saved[k]
    entail saved[k] = prior[k] when not save_now, not begin_frame
    entail saved[k] = prev[k] when save_now
    entail cell[k] = prior[k] when restore_now
    entail cell[k] = prev[k] when not begin_frame, not restore_now, not changed[k]
    entail cell[k] = prev[k] when save_now, changed[k]
    entail cell[k] = value + 1 when changed[k], action[1]
    entail result = prev[k] when slot == k
end`);

reasoning('progress', '1P', '1', '1 visit state digit per goal. Query 1 if latest visit repeated a state, else 0.', `
state seen[40], history[40]
for k in 0 to 3
    entail cell[k] = prev[k] when not begin_frame, not changed[k]
    entail cell[k] when changed[k]
    for d in 0 to 9
        carry history[10*k+d] from seen[10*k+d]
        entail seen[10*k+d] when history[10*k+d], not begin_frame
        entail seen[10*k+d] when changed[k], value == d, not history[10*k+d]
        entail cell[k] when changed[k], value == d, history[10*k+d]
    end
    entail result = prev[k] when slot == k
end`);

reasoning('branch', '1D', '12', '1 propose candidate digit, 2 eliminate matching digit. Query remaining candidate.',
    slots(`entail cell[k] = value + 1 when changed[k], action[1]
    entail cell[k] = prev[k] when changed[k], action[2], prev[k] - value >= 2
    entail cell[k] = prev[k] when changed[k], action[2], value - prev[k] >= 0`));

reasoning('answer-lock', '1L', '12', '1 draft, 2 externally verified answer. Only another 2 can revise a lock.', `
state locked[4], held[4]
${slots(`carry held[k] from locked[k]
    entail locked[k] when held[k], not begin_frame
    entail locked[k] when changed[k], action[2], not held[k]
    entail cell[k] = prev[k] when changed[k], action[1], held[k]
    entail cell[k] = value + 1 when changed[k], action[1], not held[k]
    entail cell[k] = value + 1 when changed[k], action[2]`)}`);

const memory = (...args) => program('memory', ...args);
memory('registers', '2R', '12', '1 write, 2 clear. Query latest digit.',
    slots('entail cell[k] = value + 1 when changed[k], action[1]'));
memory('fact-store', '2F', '1', '1 record first fact for key. Later writes ignored.',
    slots(`entail cell[k] = prev[k] when changed[k], prev[k] >= 1
    entail cell[k] = value + 1 when changed[k], prev[k] == 0`));
memory('supersede', '2S', '12', '1 initial fact, 2 explicit correction. Ignore stale initial facts.',
    slots(`entail cell[k] = prev[k] when changed[k], action[1], prev[k] >= 1
    entail cell[k] = value + 1 when changed[k], action[1], prev[k] == 0
    entail cell[k] = value + 1 when changed[k], action[2]`));

const pair = (clearSource) => `
state other[4], old[4]
for k in 0 to 3
    carry old[k] from other[k]
    entail cell[k] = prev[k] when not begin_frame, not changed[k]
    entail cell[k] = prev[k] when changed[k], action[2]
    entail cell[k] = value + 1 when changed[k], action[1]
    entail other[k] = old[k] when not begin_frame, not changed[k]
    ${clearSource ? '' : 'entail other[k] = old[k] when changed[k], action[1]'}
    entail other[k] = value + 1 when changed[k], action[2]${clearSource ? ', prev[k] >= 1' : ''}
    entail result = prev[k] when slot == k, value == 0
    entail result = old[k] when slot == k, value == 1
end`;
memory('entity-state', '2E', '12', '1 set property, 2 set related entity ID. Query 0 property or 1 relation.', pair(false));
memory('provenance', '2P', '12', '1 replace fact and clear source, 2 attach source. Query 0 fact or 1 source.', pair(true));

memory('timeline', '2T', '1', '1 set timestamp per event. Query chronological zero-based rank. Ties share rank.', `
state earlier[4], stamp
${slots(assign, 'entail stamp = prev[k] when slot == k')}
for k in 0 to 3
    entail earlier[k] when prev[k] >= 1, stamp - prev[k] >= 1
end
entail result = 1 + (sum k in 0 to 3 : earlier[k]) when stamp >= 1`);

memory('ledger', '2L', '123', '1 open/reset balance, 2 credit, 3 debit. Outside 0..9 invalidates until reset.',
    slots(`entail cell[k] = value + 1 when changed[k], action[1]
    entail cell[k] = prev[k] + value when changed[k], action[2], prev[k] >= 1, prev[k] + value <= 10
    entail cell[k] = prev[k] - value when changed[k], action[3], prev[k] - value >= 1`));

memory('set-memory', '2M', '12', '1 add, 2 remove. Query membership of final digit (0 absent, 1 present).', `
state member[40], prior[40], touch[40]
for k in 0 to 3
    for d in 0 to 9
        carry prior[10*k+d] from member[10*k+d]
        entail touch[10*k+d] when changed[k], value == d
        entail member[10*k+d] when prior[10*k+d], not begin_frame, not touch[10*k+d]
        entail member[10*k+d] when touch[10*k+d], action[1]
        entail result = 1 + prior[10*k+d] when slot == k, value == d
    end
end`);

memory('task-memory', '2K', '1234', '1 pending, 2 complete, 3 blocked, 4 cancelled. Query latest status code.',
    slots(`for s in 1 to 4
        entail cell[k] = s + 1 when changed[k], action[s]
    end`));
