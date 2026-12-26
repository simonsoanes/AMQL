// Qwen4 effort-off template. Generate deterministic disjoint train/dev/test requests.
import {mkdirSync, writeFileSync} from 'node:fs';
import assert from 'node:assert/strict';
const dir = process.argv[2];
mkdirSync(dir, {recursive:true});
const prompts = new Set();
function render(text) {
    return '<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n' +
        text + '<|im_end|>\n<|im_start|>assistant\n<think></think>';
}
for (const [split, numbers] of Object.entries({train:[0,1,2,3,4,5,6,7],dev:[8,9],test:[1,2,3,4,5,6,7,8]})) {
    const rows = [];
    const test = split === 'test';
    function add(category, question, code, answer) {
        const instruction = code ? 'Use Entail. Return the compact frame with result, then Answer: digit on a new line. ' : '';
        const prompt = render(instruction + question);
        assert(!prompts.has(prompt));
        prompts.add(prompt);
        const completion = (code ? code + answer + '\nAnswer: ' : '') + answer + '<|im_end|>';
        rows.push({id:category+rows.length, category, prompt, completion, answer, raw:true});
    }
    for (const x of numbers) {
        const y = (x + (test ? 3 : 5)) % 10;
        const z = (x+2)%10;
        const credit = Math.min(test ? 2 : 1, 9-x);
        const debit = Math.min(x+credit, test ? 1 : 2);
        add('stack', `Goal stack @1G (1 push, 2 pop, key a, query 9a0). Push ${x}, push ${y}, ${test ? 'push '+z+', pop, ' : ''}pop. Top?`,
            `@1G1a${x}1a${y}${test ? '1a'+z+'2a0' : ''}2a09a0`,x);
        add('lock', `Answer lock @1L (1 draft, 2 verify, key a, query 9a0). Draft ${x}, verify ${y}, draft ${z}${test ? ', draft '+x : ''}. Locked answer?`,
            `@1L1a${x}2a${y}1a${z}${test ? '1a'+x : ''}9a0`,y);
        add('ledger', `Ledger @2L (1 open, 2 credit, 3 debit, key a, query 9a0). Open ${x}, credit ${credit}, debit ${debit}. Balance?`,
            `@2L1a${x}2a${credit}3a${debit}9a0`,x+credit-debit);
        add('control',test ? `What is ${x} plus 1? Just the digit.` : `Repeat only this digit: ${x}`,null,test ? x+1 : x);
    }
    writeFileSync(dir+'/'+split+'.jsonl',rows.map(r=>JSON.stringify(r)).join('\n')+'\n');
}
