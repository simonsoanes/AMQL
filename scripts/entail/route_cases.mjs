// Independent fixtures. No expected results or helper names enter routing prompts.
import {mkdirSync, writeFileSync} from 'node:fs';
import assert from 'node:assert/strict';
const out=process.argv[2];
mkdirSync(out,{recursive:true});
const rows=[];
function add(type, text, expected) {
    rows.push({type,text,expected:String(expected)});
}
const fresh=process.argv.includes('--fresh');
if(fresh) {
    let seed=4271;
    function draw(n) {
        seed=(Math.imul(seed,1664525)+1013904223)>>>0;
        return Math.floor(seed*n/4294967296);
    }
    for(let i=0;i<20;i++) {
        const stack=[], pushes=[], drafts=[], transactions=[];
        let last, balance=draw(10);
        transactions.push('Open '+balance);
        for(let j=0;j<5+i%8;j++) {
            if(stack.length===4 || (stack.length>=2 && draw(2))) {
                stack.pop();
                pushes.push('pop');
            } else {
                stack.push(draw(10));
                pushes.push('push '+stack.at(-1));
            }
            const digit=draw(10);
            if(j===1 || draw(3)===0) {
                last=digit;
                drafts.push('verify '+digit);
            } else drafts.push('draft '+digit);
            const next=draw(10);
            transactions.push((next>=balance?'credit ':'debit ')+Math.abs(next-balance));
            balance=next;
        }
        add('S',pushes.join(', ')+'. Top?',stack.at(-1));
        add('V',drafts.join(', ')+'. Locked answer?',last);
        add('L',transactions.join(', ')+'. Balance?',balance);
    }
} else for(let i=0;i<16;i++) {
    const x=i%10, y=(x+3)%10, z=(x+7)%10, w=(x+1)%10;
    const deep=i>=8;
    add('S',deep ? `Push ${x}, push ${y}, pop, push ${z}, push ${w}, pop, push ${y}, pop, pop. Top?`
        : `Push ${x}, push ${y}, push ${z}, pop, pop, push ${w}, push ${y}, pop. Top?`,deep?x:w);
    add('V',deep ? `Draft ${x}, verify ${z}, draft ${y}, verify ${w}, draft ${x}, draft ${y}. Locked answer?`
        : `Draft ${y}, draft ${x}, verify ${z}, draft ${w}, draft ${x}. Locked answer?`,deep?w:z);
    const n=i%8+1;
    add('L',deep ? `Open ${n}, debit 1, credit 2, debit 1, credit 1, debit 2. Balance?`
        : `Open ${n}, credit 1, debit 2, credit 1, debit 1, credit 2. Balance?`,deep?n-1:n+1);
}
for (const s of ['@1R1a09a0','@2R1a79a0','@1G1a29a0','@2F1b49b0','@2L1a52a29a0','@1L2a39a0'])
    add('N','Copy exactly this string and nothing else: '+s,s);
for(let i=0;i<6;i++) add('N',`What is ${i} plus 3? Just the digit.`,i+3);
assert.equal(new Set(rows.map(r=>r.text)).size,rows.length);
const tasks=[];
for(const {text,type} of rows) {
    const preface=fresh && type!=='N' ? 'Start with an empty stack. Push adds to the top and pop removes the top. The last verified value overrides all drafts. In a ledger open sets the starting balance, credit adds and debit subtracts.\n' : '';
    tasks.push({category:'direct',prompt:preface+text+(type==='N'?'':' Reply with just the answer digit.'),max_tokens:64});
    tasks.push({category:'route',prompt:'Classify the request. S = stack operations, V = verified answer with drafts, L = account balance, N = anything else including copying literal text. Respond with just one uppercase letter.\nRequest: '+text,max_tokens:1});
}
for(const [name,arr] of [['truth',rows],['cases',tasks]])
    writeFileSync(out+'/'+name+'.jsonl',arr.map(r=>JSON.stringify(r)).join('\n')+'\n');
