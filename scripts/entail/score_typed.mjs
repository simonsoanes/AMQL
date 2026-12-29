import {readFileSync,writeFileSync,mkdirSync} from 'node:fs';
import {execFileSync} from 'node:child_process';
import {tasks,promptFor} from './typed_tasks.mjs';
import {compileTyped,domain,parsePlain} from './typed_entail.mjs';

const [cli,model,dir,mode,variant] = process.argv.slice(2);
if (!dir) throw Error('Expected cli model directory [controls]');
if (mode && !['plain','guided','grounded','controls'].includes(mode)) throw Error('Unknown mode');
const expanded=variant==='expanded';
const out=dir+'/'+(mode??'results')+(expanded?'-expanded':'');
mkdirSync(out);
const controls = {
  routes:['or',['and','a','b'],['and','c','d']],
  quorum:['and',['not','d'],['or',['and','a','b'],['and','c',['or','a','b']]]],
  stock:['max',0,['min',9,['sub',['add','a','b'],'c']]],
  median:['sub',['add',['add','a','b'],'c'],['add',['min','a',['min','b','c']],['max','a',['max','b','c']]]],
  overlap:['le',['max','a','c'],['min','b','d']]
};
const report={};
const run=(...args)=>execFileSync(cli,['entail',...args],{timeout:120000,encoding:'utf8',stdio:'pipe'});
const token=v=>typeof v==='boolean'?(v?'Y':'N'):String(v);
for (const [name,[types,result,,oracle]] of Object.entries(tasks)) {
  if (mode==='grounded' && name!=='routes') continue;
  for (const arm of mode==='controls'?['control']:mode?[mode]:['short','rich']) {
    const id=name+'-'+arm;
    const file=out+'/'+id;
    const r=report[id]={stage:'parse'};
    try {
      if (arm==='control') r.expr=controls[name];
      else {
        const data=JSON.parse(readFileSync(dir+'/'+id+'.json','utf8'));
        if (data.model!==model || data.prompt!==promptFor(name,mode??(arm==='rich'))) throw Error('Prompt or model mismatch');
        const text=data.response.split(/^position: /m)[0].trim().replace(/^```(?:json)?\s*|\s*```$/g,'');
        r.expr=mode?parsePlain(text,expanded):JSON.parse(text);
      }
      r.stage='types';
      const {source,evaluate}=compileTyped(types,result,r.expr);
      const path=file+'.entail.txt';
      writeFileSync(path,source);
      const cases=[];
      for (const xs of domain(types)) {
        const expected=token(oracle(...xs));
        const actual=token(evaluate(xs));
        cases.push({prompt:'@'+xs.join(':')+'?',expected,actual});
      }
      r.total=cases.length;
      r.errors=cases.filter(c=>c.expected!==c.actual).length;
      r.example=cases.find(c=>c.expected!==c.actual);
      const frame=cases.at(-1).prompt;
      const bad=[frame.slice(1),frame.slice(0,-1),frame.replace(':','-'),frame.replace(':','::'),
        frame.replace(/^@./,'@x'),frame.slice(0,-2)+'?', '@?', 'hello?', '@0:'+frame.slice(1)];
      if (types[0]==='b') bad.push(frame.replace(/^@./,'@2'));
      for (const prompt of bad) cases.push({prompt,expected:'',actual:''});
      writeFileSync(file+'.jsonl',cases.map(c=>JSON.stringify(c)).join('\n'));
      r.stage='compile';
      run('check',path);
      const build=run('adapter',path,'--tokenizer',model,'--out',file);
      if (build.includes('not tokens:')) throw Error('Unbound tokens');
      r.stage='execute';
      run('run',path,'--tokenizer',model,'--cases',file+'.jsonl','--report',file+'.json','--max-tokens','2');
      const replies=JSON.parse(readFileSync(file+'.json','utf8')).cases;
      if (replies.length!==cases.length) throw Error('Incomplete replies');
      r.translationErrors=replies.filter((c,i)=>c.prompt!==cases[i].prompt || c.reply!==cases[i].actual).length;
      r.invalid=bad.length;
      r.falseTriggers=replies.slice(r.total).filter(c=>c.reply!=='').length;
      r.stage=r.translationErrors?'translation':r.errors?'logic':'passed';
    } catch(e) {
      if (e.code==='ENOENT'||e.code==='ETIMEDOUT'||e.message==='Prompt or model mismatch') throw e;
      r.error=(e.stderr||e.message).slice(0,200);
    }
    console.log(id,r.stage,r.error??r.errors,r.translationErrors);
    writeFileSync(out+'/summary.json',JSON.stringify(report,null,2));
  }
}
