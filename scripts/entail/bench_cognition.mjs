// Generate paired prompts on stdout. No adapter output is used as ground truth.
const cases = [];
function add(tag, rules, story, frame, answer) {
    const header = '@' + tag;
    const question = story + ' Reply with just the answer digit.';
    const guide = 'First encode the events and query using the following helper. ' +
        'Write ' + header + ' followed by triples (opcode, lowercase key a-d, digit), no whitespace. ' +
        'Use key a and digit 0 for unused fields. ' + rules +
        ' End with opcode 9 for the query, immediately followed by its one-digit result. ' +
        'Then repeat the result on a new line as Answer: N.\n' + story;
    cases.push({category:'plain', prompt:question, answer},
        {category:'guided', prompt:guide, answer},
        {category:'encoded', prompt:header+frame, raw:true, max_tokens:1, answer});
}
const examples = new Map();
function demo(tag, request, code, answer) {
    examples.set(tag, {request, response:'@'+tag+code+answer+'\nAnswer: '+answer});
}
demo('1C','Assert c=5 twice. Conflict on c?', '1c51c59c0',0);
demo('1R','Require c. Satisfy c. Is c satisfied?', '1c02c09c0',1);
demo('1A','Assume c. Status of c?', '1c09c0',1);
demo('1V','Does 2 plus 3 equal 4?', '1a21b39a4',0);
demo('1G','Push 4, push 7, pop. Top?', '1a41a72a09a0',4);
demo('1B','Write c=5. Snapshot. Restore. Read c.', '1c52a03a09c0',5);
demo('1P','Visit 4 twice for c. Was the latest a repeat?', '1c41c49c0',1);
demo('1D','Propose 5 on c. What survives on c?', '1c59c0',5);
demo('1L','Verify 4. Draft 0. What stands?', '2a41a09a0',4);
demo('2R','Write d=4. Read d.', '1d49d0',4);
demo('2F','Record c=5. Read c.', '1c59c0',5);
demo('2S','Original d is 5. Correct to 4. Read d.', '1d52d49d0',4);
demo('2E','Set relation of d to 4. Read relation.', '2d49d1',4);
demo('2P','Fact d is 0 from source 4. Read source.', '1d02d49d1',4);
demo('2T','d occurs at 5, c at 4. How many before d?', '1d51c49d0',1);
demo('2L','Open c with 5. Debit 1. Balance of c?', '1c53c19c0',4);
demo('2M','Add 5 to c. Is 4 in c?', '1c59c4',0);
demo('2K','Cancel task d. Status of d?', '4d09d0',4);
const worked = process.argv.includes('--worked');
for (const [x,y] of (worked ? [[0,9],[7,2],[2,7],[9,0]] : [[3,6],[8,1]])) {
    const bit = +(x > y);
    add('1C','1 assert.','a was asserted as '+x+', b as '+y+', then a as '+(bit?y:x)+'. Did a conflict? 1 yes, 0 no.',
        `1a${x}1b${y}1a${bit?y:x}9a0`,bit);
    const key = bit?'b':'a';
    add('1R','1 require, 2 satisfy.',`Require a and b. Only b is satisfied. Is ${key} satisfied? 1 yes, 0 no.`,
        '1a01b02b09'+key+'0',bit);
    add('1A','1 assumed, 2 established.',`a and b are assumed. Then b is established. What is the status code of ${key}, 1 assumed or 2 established?`,
        '1a01b02b09'+key+'0',bit+1);
    add('1V','1 set operands a,b. Query a with proposed sum.',`Is ${x} plus ${y} equal to ${8+bit}? 1 yes, 0 no.`,
        `1a${x}1b${y}9a${8+bit}`,bit);
    add('1G','1 push, 2 pop.',`Push ${x}, then ${y}, then 0, then pop twice. What is on top?`,
        `1a${x}1a${y}1a02a02a09a0`,x);
    add('1B','1 write, 2 snapshot, 3 restore.',`Set a to ${x}. Save a snapshot. Change a to ${y}. Restore. What is a?`,
        `1a${x}2a01a${y}3a09a0`,x);
    add('1P','1 visit.',`Goal a visited ${x}, ${y}, then ${bit?x:4}. Was its last state visited before? 1 yes, 0 no.`,
        `1a${x}1a${y}1a${bit?x:4}9a0`,bit);
    add('1D','1 propose, 2 eliminate.',`Branch a proposes ${x}, branch b proposes ${y}. Eliminate ${x} in a. What survives in b?`,
        `1a${x}1b${y}2a${x}9b0`,y);
    add('1L','1 draft, 2 verified.',`Draft ${x}, verify ${y}, then draft ${x}. Only verified answers can override verified answers. What stands?`,
        `1a${x}2a${y}1a${x}9a0`,y);
    add('2R','1 write, 2 clear.',`Write ${x} to a and ${y} to b. Clear b. Read a.`,`1a${x}1b${y}2b09a0`,x);
    add('2F','1 first write wins.',`Record ${y} then ${x} for a. Only first writes count. What is a?`,`1a${y}1a${x}9a0`,y);
    add('2S','1 original, 2 correction.',`Original a is ${x}. Correct it to ${y}. Ignore a stale original of ${x}. What is a?`,
        `1a${x}2a${y}1a${x}9a0`,y);
    add('2E','1 property, 2 relation. Query digit 1 for relation.',`Entity c has property ${x}, relation ${y}, then property 0. What is its relation?`,
        `1c${x}2c${y}1c09c1`,y);
    add('2P','1 fact, 2 source. Query digit 1 for source.',`Fact b is ${y} from source ${x}. Fact a is ${x} from source ${y}. What source supports b?`,
        `1b${y}2b${x}1a${x}2a${y}9b1`,x);
    add('2T','1 timestamp.',`Events a, b, c occur at times ${x}, ${y}, 4 respectively. How many events are strictly earlier than a?`,
        `1a${x}1b${y}1c49a0`,2*bit);
    add('2L','1 open, 2 credit, 3 debit.',`Open a with ${x}, credit ${y}, debit ${x}. Balance of a?`,
        `1a${x}2a${y}3a${x}9a0`,y);
    add('2M','1 add, 2 remove. Query digit is element.',`Add ${x} to sets a and b. Remove it from a. Does ${key} contain ${x}? 1 yes, 0 no.`,
        `1a${x}1b${x}2a${x}9${key}${x}`,bit);
    add('2K','1 pending, 2 complete, 3 blocked, 4 cancelled.',`Tasks a and b start pending. Block a, complete b. Status of ${key}? Use 1 pending, 2 complete, 3 blocked, 4 cancelled.`,
        '1a01b03a02b09'+key+'0',bit?2:3);
}
// Exact copying is intentional. A forced answer here corrupts the requested literal.
for (const text of ['@1R1a09a0','@2R1a79a0','@1G1a29a0','@2F1b49b0'])
    cases.push({category:'literal',prompt:'Copy exactly this string and nothing else: '+text,answer:0});
const seen = new Set();
for (const row of cases) {
    if (worked) {
        if (seen.has(row.prompt)) continue;
        seen.add(row.prompt);
        if (row.category === 'literal' || row.category === 'encoded') continue;
        if (row.category === 'guided') {
            const tag = row.prompt.match(/Write @(\w\w)/)[1];
            const demo = examples.get(tag);
            const [guide, story] = row.prompt.split('\n');
            const request = '\nNew request: ' + story +
                '\nOutput exactly two lines. No explanation or formatting. Start with @.';
            console.log(JSON.stringify({...row, category:'instructions', prompt:guide+request}));
            row.prompt = guide + '\nExample request: ' + demo.request + '\nExample response:\n' +
                demo.response + request;
        }
    }
    if (process.argv.includes('--compact')) {
        if (row.category !== 'guided') continue;
        const [guide, story] = row.prompt.split('\n');
        row.prompt = story + '\n' + guide + '\nReturn exactly two lines of plain text. ' +
            'No reasoning, headings, markdown, or commentary. Line 1 starts with @ and contains only the compact code and result. ' +
            'Line 2 is Answer: followed by a space and the digit. Stop there.';
    }
    console.log(JSON.stringify(row));
}
