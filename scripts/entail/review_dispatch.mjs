// Offline bridge for the eight review interfaces. Read only a predicted
// label and request during dispatch. Use held-out truth only for scoring.
import {readFileSync,writeFileSync,readdirSync} from 'node:fs';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {resolve} from 'node:path';
import assert from 'node:assert/strict';

const root=new URL('self-improvement/',import.meta.url);
const read=path=>JSON.parse(readFileSync(path,'utf8'));
const words='zero one two three four five six seven eight nine'.split(' ');
const escape=s=>s.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');
const noise='(?:(?:It was a busy morning|This was on Tuesday|The weather was grey|Nobody seemed to mind)\\. )?';
function compile(face) {
    const slotNames=[];
    function pattern(s) {
        const parts=s.split(/\{([a-z]+)\}/g);
        return parts.map((p,i)=>{
            if(i%2===0) return escape(p);
            if(Object.hasOwn(face.values,p)) {
                slotNames.push(p);
                return '([0-9]|'+words.join('|')+')';
            }
            return '(?:'+[...new Set(face.domains.flatMap(d=>d[p]))].map(escape).join('|')+')';
        }).join('');
    }
    const rules=[];
    const first=face.events[0];
    for(const second of face.events.slice(1)) {
        for(const prefix of first.phrases) for(const tail of second.phrases) {
            slotNames.length=0;
            const rx=new RegExp('^'+noise+pattern(prefix)+' '+noise+pattern(tail)+' (?:'+
                face.query.phrases.map(escape).join('|')+')$','i');
            rules.push({rx,slots:[...slotNames],format:face.frame+first.encode+second.encode+face.query.encode});
        }
    }
    return text=>{
        if(typeof text!=='string'||text.length>1024) return null;
        const choices=new Set();
        for(const {rx,slots,format} of rules) {
            const m=rx.exec(text.trim());
            if(!m) continue;
            const args={};
            for(const [i,key] of slots.entries()) {
                const s=m[i+1].toLowerCase(), n=Number.isNaN(+s)?words.indexOf(s):+s;
                const [lo,hi]=face.values[key];
                if(n<lo||n>hi) return null;
                args[key]=n;
            }
            choices.add(format.replace(/\{([a-z]+)\}/g,(_,k)=>args[k]));
        }
        return choices.size===1?[...choices][0]:null;
    };
}
const programs=new Map();
for(const file of readdirSync(root).filter(f=>f.endsWith('.interface.json'))) {
    const face=read(new URL(file,root));
    const path=fileURLToPath(new URL(file.replace('.interface.json','.entail.txt'),root));
    programs.set(face.label,{path,parse:compile(face)});
}
export function encodeReview(label,text) {
    return programs.get(label)?.parse(text)??null;
}
if(process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
    const [, ,dir,cli]=process.argv;
    const records=readFileSync(dir+'/records.jsonl','utf8').trim().split(/\r?\n/).map(JSON.parse);
    const labels=read(dir+'/labels.json').labels;
    const reverse=new Map(Object.entries(labels).map(([k,v])=>[v,k]));
    for(const row of records) {
        assert(!/\{[a-z]+\}/.test(row.request),row.id+' unfilled slot');
        const matches=[...programs.keys()].filter(label=>encodeReview(label,row.request));
        if(row.encoded) {
            assert.deepEqual(matches,[row.class],row.request);
            assert.equal(encodeReview(row.class,row.request),row.encoded);
        } else assert.equal(matches.length,0,row.request);
    }
    console.log('Verified round trips and abstentions:',records.length);
    if(!cli) process.exit(0);
    const byId=new Map(records.filter(r=>r.split==='test').map(r=>[r.id,r]));
    for(const mode of ['base','candidate']) {
        const predictions=read(dir+'/test-'+mode+'/report.json').eval;
        assert.equal(predictions.length,byId.size);
        const rows=predictions.map(p=>{
            const request=byId.get(p.id).request;
            const label=reverse.get(p.before.trim().split(/\s+/)[0])??'unrecognized';
            return {id:p.id,label,frame:encodeReview(label,request)};
        });
        for(const [label,{path}] of programs) {
            const batch=rows.filter(r=>r.label===label && r.frame);
            if(!batch.length) continue;
            const file=dir+'/'+mode+'-'+label+'.jsonl';
            writeFileSync(file,batch.map(r=>JSON.stringify({prompt:r.frame})).join('\n')+'\n');
            const output=JSON.parse(execFileSync(cli,['entail','run',path,'--cases',file],
                {windowsHide:true,encoding:'utf8',timeout:30000})).cases;
            assert.equal(output.length,batch.length);
            output.forEach(({prompt,reply},i)=>{
                assert.equal(batch[i].frame,prompt);
                if(/^[0-9]$/.test(reply)) batch[i].result=reply;
            });
        }
        const executed=rows.filter(r=>r.result!==undefined);
        const correct=executed.filter(r=>{
            const truth=byId.get(r.id);
            return r.label===truth.class && r.frame===truth.encoded && r.result===truth.observed;
        });
        const controls=rows.filter(r=>!byId.get(r.id).encoded);
        console.log(mode,{eligible:rows.length-controls.length,executed:executed.length,correct:correct.length,
            controls:controls.length,falseCalls:controls.filter(r=>r.frame).length});
        writeFileSync(dir+'/dispatch-'+mode+'.json',JSON.stringify(rows,null,2));
    }
}
