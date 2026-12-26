// Regenerate both families with node scripts/entail/make_review.mjs.
import {writeFileSync} from 'node:fs';
import {program} from './cognition_frame.mjs';

function build(group,name,tag,ops,description,rules) {
    program(group,name,tag,ops,description,rules,'make_review.mjs');
}
const fields = `
for k in 0 to 3
    entail cell[k] = prev[k] when not begin_frame, not changed[k]
    entail cell[k] = value + 1 when changed[k]
end
let a = prev[0]
let b = prev[1]
let c = prev[2]
let d = prev[3]`;

// A result of 1 emits zero. Missing operands leave result at zero (X).
const present = n => [...'abcd'.slice(0,n)].map(k=>k+' >= 1').join(', ');
function decide(n,condition) {
    return fields+`
state available
entail available when ${present(n)}
entail result when available
entail result when available, ${condition}`;
}
const group='self-improvement';
function review(name,letter,desc,logic,ops='1') {
    build(group,name,'3'+letter,ops,desc,logic);
}

review('error-classify','E','a expected, b observed, c status 0 returned, 1 timeout, 2 invalid, 3 missing. Output 0 pass, 1 mismatch, 2 timeout, 3 invalid, 4 missing.',fields+`
entail result when a >= 1, b >= 1, c == 1, a - b == 0
entail result = 2 when a >= 1, b >= 1, c == 1, a - b >= 1
entail result = 2 when a >= 1, b >= 1, c == 1, b - a >= 1
entail result = c + 1 when a >= 1, c >= 2, c <= 4`);

review('regression','R','a baseline, b candidate. Higher is better. 0 worse, 1 equal, 2 better.',fields+`
entail result when a >= 1, b >= 1
entail result when a >= 1, b - a >= 0
entail result when a >= 1, b - a >= 1`);

review('coverage','C','1 require category a-d, 2 exercise. Query digit 0 any gaps (1 complete), 1 count missing, 2 keyed status.',`
state hit[4], earlier[4], gap[4], active
for k in 0 to 3
    carry earlier[k] from hit[k]
    entail hit[k] when earlier[k], not begin_frame
    entail hit[k] when changed[k], action[2], not earlier[k]
    entail cell[k] when prev[k], not begin_frame
    entail cell[k] when changed[k], action[1], not prev[k]
    entail gap[k] when prev[k], not earlier[k]
    entail result = 1 + earlier[k] when value == 2, slot == k, prev[k]
end
let missing = (sum k in 0 to 3 : gap[k])
entail active when (sum k in 0 to 3 : prev[k]) >= 1
entail result when active, value == 0
entail result when active, value == 0, missing == 0
entail result = 1 + missing when active, value == 1`,'12');

review('invariants','I','a lower limit, b upper limit, c measurement. 1 in inclusive bounds, 0 outside, X inverted or missing.',fields+`
entail result when ${present(3)}, b - a >= 0
entail result when ${present(3)}, c - a >= 0, b - c >= 0`);

review('adapter-conflict','A','a and b trigger IDs, c and d forced token IDs. Query 0 contradictory overrides, 1 same trigger.',fields+`
entail result when value == 1, a >= 1, b >= 1
entail result when value == 1, a >= 1, a - b == 0
entail result when value == 0, ${present(4)}
entail result when value == 0, ${present(4)}, a - b == 0, c - d >= 1
entail result when value == 0, ${present(4)}, a - b == 0, d - c >= 1`);

review('experiment','T','a hypothesis ID, b trial ID, c minimum, d measured. Query 0 met goal, query 1 read field by key.',fields+`
entail result when value == 0, ${present(4)}
entail result when value == 0, ${present(4)}, d - c >= 0
for k in 0 to 3
    entail result = prev[k] when value == 1, slot == k
end`);

review('entail-lint','L','1 declare symbol, 2 read symbol, 3 open block, 4 end. 0 clean, 1 duplicate, 2 undefined, 3 extra end, 4 unclosed.',`
state depth, old_depth, issue, prior, seen, old_seen
carry old_depth from depth
carry prior from issue
carry old_seen from seen
entail seen when old_seen, not begin_frame
entail seen when update, not old_seen
entail depth = old_depth when not begin_frame
entail depth when update, action[3]
entail depth = -1 when update, action[4], old_depth >= 1
entail issue = prior when not begin_frame
entail issue = 3 when prior == 0, update, action[4], old_depth == 0
for k in 0 to 3
    entail cell[k] when prev[k], not begin_frame
    entail cell[k] when changed[k], action[1], not prev[k]
    entail issue when prior == 0, changed[k], action[1], prev[k]
    entail issue = 2 when prior == 0, changed[k], action[2], not prev[k]
end
entail result = prior + 1 when old_seen, prior >= 1
entail result when old_seen, prior == 0, old_depth == 0
entail result = 5 when old_seen, prior == 0, old_depth >= 1`,'1234');

review('promotion','P','a minimum score, b candidate, c max regressions, d regressions. 1 meets both conditions. Advisory only.',
    decide(4,'b - a >= 0, c - d >= 0'));

function fact(name,letter,desc,logic,ops='1') {
    build('factual',name,'4'+letter,ops,desc,logic);
}
fact('citation','C','1 register source ID (digit). Query digit tests membership, X no registry.',`
state listed[10], was[10]
for k in 0 to 9
    carry was[k] from listed[k]
    entail listed[k] when was[k], not begin_frame
    entail listed[k] when update, value == k, not was[k]
    entail result when value == k, was[k]
end
entail result when (sum k in 0 to 9 : was[k]) >= 1`);

fact('grounding','G','1 record claim version, 2 attach source ID, 3 register source. Query key checks cited source membership. Revisions clear links.',`
state links[4], old_link[4], listed[10], was[10]
for i in 0 to 9
    carry was[i] from listed[i]
    entail listed[i] when was[i], not begin_frame
    entail listed[i] when update, action[3], value == i, not was[i]
end
for k in 0 to 3
    carry old_link[k] from links[k]
    entail cell[k] when prev[k], not begin_frame
    entail cell[k] when changed[k], action[1], not prev[k]
    entail links[k] = old_link[k] when not begin_frame, not changed[k]
    entail links[k] = old_link[k] when changed[k], action[3]
    entail links[k] = value + 1 when changed[k], action[2], prev[k]
    entail result when slot == k, prev[k]
    for i in 0 to 9
        entail result when slot == k, prev[k], old_link[k] == i + 1, was[i]
    end
end`,'123');

fact('numeric-grounding','N','a evidence value, b claim, c and d unit IDs. 1 both value and unit match.',
    decide(4,'a - b == 0, c - d == 0'));
fact('unknown','U','1 set key, 2 invalidate. Query returns value or X for unknown.',`
for k in 0 to 3
    entail cell[k] = prev[k] when not begin_frame, not changed[k]
    entail cell[k] = value + 1 when changed[k], action[1]
    entail result = prev[k] when slot == k
end`,'12');
fact('evidence-conflict','E','For one fact, 1 record value per source a-d. Query 1 if distinct active sources disagree, X if fewer than two.',fields+`
state known[4], differs[16]
for i in 0 to 3
    entail known[i] when prev[i] >= 1
    for j in 0 to 3
        entail differs[4*i+j] when prev[j] >= 1, prev[i] - prev[j] >= 1
    end
end
entail result when (sum i in 0 to 3 : known[i]) >= 2
entail result when (sum i in 0 to 15 : differs[i]) >= 1`);
fact('freshness','F','a source timestamp, b as-of timestamp, c max age (same ticks). Future dates invalid.',fields+`
entail result when ${present(3)}, b - a >= 0
entail result when ${present(3)}, b - a >= 0, b - a - c <= -1`);

// A quoted passage is compared to a specific source span, with no hash or normalization.
fact('quotation','Q','1 stream reference digits, then 2 stream quote digits. Exact equality up to 192 digits. Empty, overflow or reordered phases give X.',`
state size, length_before, count_now, count_before, bad, was_bad, mismatch, differed
carry length_before from size
carry count_before from count_now
carry was_bad from bad
carry differed from mismatch
entail size = length_before when not begin_frame
entail size when update, action[1]
entail count_now = count_before when not begin_frame
entail count_now when update, action[2]
entail bad when was_bad, not begin_frame
entail bad when not was_bad, update, action[1], count_before >= 1
state reference[192], earlier[192], pick[192]
for k in 0 to 191
    carry earlier[k] from reference[k]
    entail reference[k] = earlier[k] when not begin_frame
    entail reference[k] = value when update, action[1], length_before == k
    entail pick[k] = earlier[k] when count_before == k
end
let expected = (sum k in 0 to 191 : pick[k])
entail mismatch when differed, not begin_frame
entail mismatch when not differed, update, action[2], value - expected >= 1
entail mismatch when not differed, update, action[2], expected - value >= 1
state valid
entail valid when not was_bad, length_before >= 1, length_before <= 192, count_before >= 1, count_before <= 192
entail result when valid
entail result when valid, not differed, length_before - count_before == 0`,'12');
