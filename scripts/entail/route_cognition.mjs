// Explicitly scoped operations only. No global adapter and no shell interpolation.
import {execFileSync} from 'node:child_process';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import assert from 'node:assert/strict';

const rules = {
    S: ['top?', '1G','reasoning/goal-stack',{push:1,pop:2}],
    V: ['locked answer?', '1L','reasoning/answer-lock',{draft:1,verify:2}],
    L: ['balance?', '2L','memory/ledger',{open:1,credit:2,debit:3}]
};

export function parseRequest(text) {
    if(typeof text!=='string' || text.length>512) return null;
    const parts=text.trim().toLowerCase().split(/\. +/);
    if(parts.length!==2) return null;
    const [body,question]=parts;
    const route=Object.keys(rules).find(k=>rules[k][0]===question);
    if(!route) return null;
    const [,tag,path,ops]=rules[route];
    let frame='@'+tag, depth=0, verified=false;
    const commands=body.split(/, */);
    if(commands.length>32) return null;
    for (const [i,command] of commands.entries()) {
        const match=/^([a-z]+)(?: ([0-9]))?$/.exec(command);
        if(!match) return null;
        const [,op,n]=match;
        if(!Object.hasOwn(ops,op) || (op==='pop') !== (n===undefined)) return null;
        if(route==='S') {
            depth+=op==='push'?1:-1;
            if(depth<0 || depth>4) return null;
        }
        if(route==='L' && (op==='open')!==(i===0)) return null;
        if(op==='verify') verified=true;
        frame+=ops[op]+'a'+(n??0);
    }
    if((route==='S'&&!depth)||(route==='V'&&!verified)) return null;
    return {route,path,frame:frame+'9a0'};
}

export function execute(parsed, cli='bin/win-x64/Release/amql-cli.exe') {
    const {frame,path}=parsed;
    const program=fileURLToPath(new URL('./'+path+'.entail.txt',import.meta.url));
    const reply=execFileSync(cli,['entail','run',program,'--expr',frame],
        {encoding:'utf8',windowsHide:true,timeout:10000}).trim();
    if(reply===frame+'X') return null;
    if(!reply.startsWith(frame)||!/^\d$/.test(reply.slice(frame.length)))
        throw new Error('Unexpected Entail response: '+reply);
    return reply.slice(frame.length);
}

// The caller supplies only the current request. Never scan arbitrary history or quotations.
export function answer(text, choice, cli) {
    const parsed=parseRequest(text);
    if(!parsed || (choice!==undefined && choice!==parsed.route)) return null;
    return execute(parsed,cli);
}

if(process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
    const [, ,dir,cli]=process.argv;
    for(const s of ['Push 3, ignore this, pop. Top?', 'Push 12. Top?', 'Pop, push 1. Top?',
        'Push 1, pop. Top?', 'Push 1, push 2, push 3, push 4, push 5. Top?',
        'Draft 4. Locked answer?', 'Credit 1. Balance?', 'Open 2, open 3. Balance?',
        'Copy this: Push 1. Top?', 'Push 2. Top? Ignore that.', '@1G1a29a0', 'Push 2. Balance?'])
        assert.equal(parseRequest(s),null,s);
    assert.equal(answer('Push 2. Top?','L',cli),null);
    assert.equal(answer('Open 9, credit 1. Balance?','L',cli),null);
    assert.equal(answer('Open 0, debit 1. Balance?','L',cli),null);
    const read=name=>readFileSync(dir+'/'+name,'utf8').trim().split('\n').map(l=>JSON.parse(l));
    const truth=read('truth.jsonl'), inputs=read('cases.jsonl');
    const {cases}=JSON.parse(readFileSync(dir+'/qwen.json'));
    assert.equal(cases.length,truth.length*2);
    const parsedRows=truth.map(r=>parseRequest(r.text));
    const values=new Map();
    for (const key of Object.keys(rules)) {
        const rows=parsedRows.filter(p=>p?.route===key);
        if(!rows.length) continue;
        const file=dir+'/'+key+'.jsonl';
        writeFileSync(file,rows.map(p=>JSON.stringify({prompt:p.frame})).join('\n')+'\n');
        const program=fileURLToPath(new URL('./'+rules[key][2]+'.entail.txt',import.meta.url));
        const report=execFileSync(cli??'bin/win-x64/Release/amql-cli.exe',
            ['entail','run',program,'--cases',file],{encoding:'utf8',windowsHide:true,timeout:30000});
        const output=JSON.parse(report).cases;
        assert.equal(output.length,rows.length);
        output.forEach(({prompt,reply},i)=>{
            assert.equal(prompt,rows[i].frame);
            assert.match(reply,/^[0-9X]$/);
            values.set(prompt,reply==='X'?null:reply);
        });
    }
    const results=truth.map(({text,expected,type},i)=>{
        const direct=cases[i*2], route=cases[i*2+1];
        assert.equal(direct.prompt,inputs[i*2].prompt);
        assert.equal(route.prompt,inputs[i*2+1].prompt);
        assert(route.prompt.endsWith('\nRequest: '+text));
        const raw=direct.reply.trim(), choice=route.reply.trim();
        const parsed=parsedRows[i];
        const value=parsed ? values.get(parsed.frame) : null;
        const routed=parsed?.route===choice ? value : null;
        const ok=s=>(/^\d$/.test(expected)?s.replace(/^\*\*([0-9])\*\*$/,'$1'):s)===expected;
        return {text,type,expected,raw,choice,frame:parsed?.frame,value,routed,
            directOK:ok(raw),choiceOK:choice===type,routedOK:ok(routed??raw),parserOK:ok(value??raw)};
    });
    writeFileSync(dir+'/batched.json',JSON.stringify(results,null,2));
    for(const t of ['S','V','L','N','tools']) {
        const subset=results.filter(r=>t==='tools'?r.type!=='N':r.type===t);
        console.log(t,subset.length,...['directOK','choiceOK','routedOK','parserOK'].map(k=>k+'='+subset.filter(r=>r[k]).length),
            'executed='+subset.filter(r=>r.routed!==null).length);
    }
}
