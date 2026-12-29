import {execFileSync} from 'node:child_process';
import {mkdirSync,writeFileSync,readFileSync} from 'node:fs';
import {generate} from './decomposition_generate.mjs';
import {parts,goals,question} from './decomposition_cases.mjs';
import {assess,library,searchPairs} from './decomposition.mjs';
import {compileTyped,domain,parsePlain} from './typed_entail.mjs';

const [cli,model,out,source,mode]=process.argv.slice(2);
if (!out) throw Error('Expected CLI, model and new run directory');
mkdirSync(out,{recursive:true});
const lib=library();
const report={model,source,parts:{},goals:{}};
const save=()=>writeFileSync(out+'/report.json',JSON.stringify(report,null,2));
const ask=(id,prompt)=>generate(cli,model,source && !id.startsWith('plan-') && !id.startsWith('repair-') ? source : out,id,prompt).replace(/^```(?:python)?\s*|\s*```$/g,'').trim();
const token=v=>typeof v==='boolean'?(v?'Y':'N'):String(v);
function execute(id,spec,expr) {
  const [types,output,,oracle]=spec;
  const {source,evaluate}=compileTyped(types,output,expr);
  const path=out+'/'+id;
  const cases=[];
  for (const xs of domain(types))
    cases.push({prompt:'@'+xs.join(':')+'?',expected:token(oracle(...xs)),predicted:token(evaluate(xs))});
  const valid=cases.length;
  const frame=cases.at(-1).prompt;
  const invalid=new Set(['?',frame.slice(1),frame.slice(0,-1),'@?',frame.replace(/^@./,'@x'),'@0:'+frame.slice(1)]);
  if (types.includes('b')) invalid.add(frame.replace(/^@./,'@2'));
  if (types.length>1) invalid.add(frame.replace(':','-'));
  for (const prompt of invalid) cases.push({prompt,expected:'',predicted:''});
  writeFileSync(path+'.entail.txt',source);
  writeFileSync(path+'.jsonl',cases.map(c=>JSON.stringify(c)).join('\n'));
  const run=(...args)=>execFileSync(cli,['entail',...args],{encoding:'utf8',timeout:120000,windowsHide:true});
  run('run',path+'.entail.txt','--tokenizer',model,'--cases',path+'.jsonl','--report',path+'.replies.json','--max-tokens','2');
  const replies=JSON.parse(readFileSync(path+'.replies.json','utf8')).cases;
  if (replies.length!==cases.length || replies.some((c,i)=>c.prompt!==cases[i].prompt||c.reply!==cases[i].predicted))
    throw Error('Interpreter divergence at '+id);
  if (replies.some((c,i)=>c.reply!==cases[i].expected)) throw Error('Incorrect adapter '+id);
  const build=run('adapter',path+'.entail.txt','--tokenizer',model,'--out',path+'.adapter');
  if (build.includes('not tokens:')) throw Error('Unbound tokens for '+id);
  return {valid,invalid:invalid.size};
}

function attempt(text,check) {
  try { return {text,...check(text)}; }
  catch (e) { return {text,diagnostic:e.message}; }
}
function feedback(result) {
  return result.diagnostic ?? 'Counterexample (inputs a,b,... in order, bits use 0 or 1): '+JSON.stringify(result.example);
}
for (const [name,spec] of Object.entries(parts)) {
  const history=report.parts[name]=[];
  let prompt=question(spec);
  for (let i=0;i<2;i++) {
    const text=ask(name+(i?'-repair':''),prompt);
    const r=attempt(text,t=>lib.admit(name,spec,t));
    history.push(r);
    if (r.errors===0) {
      r.execution=execute('part-'+name,spec,parsePlain(text,true));
      break;
    }
    prompt+='\nYour response: '+text+'\n'+feedback(r)+'\nCorrect the expression. Return only the expression.';
  }
  save();
}
const reference={
  routes:'either(both(a,b),both(c,d))',
  exclusive:'unique(both(a,c),both(b,d))',
  distance:'capped(gap(a,c),gap(b,d))',
  spread:'gap(gap(a,b),gap(c,d))',
  threshold:'either(large(gap(a,c)),large(gap(b,d)))'
};
for (const [name,spec] of Object.entries(goals)) {
  const item=report.goals[name]={};
  if (mode==='search') {
    const r=item.search=searchPairs(lib,spec);
    if (r.errors===0) r.execution=execute(name+'-search',spec,r.expr);
    console.log(name,r.status,r.tried,r.text);
    save();
    continue;
  }
  const direct=ask(name,question(spec));
  item.direct=attempt(direct,t=>{
    const expr=parsePlain(t,true);
    return {expr,...assess(spec,expr)};
  });
  if (source && direct.includes('abs(')) {
    item.extended=attempt(direct,t=>{
      const expr=parsePlain(t,true,true);
      return {expr,...assess(spec,expr)};
    });
  }
  const prompt='Compose a single nested function call using only the verified functions below. Each function can be reused. No operators or prose. Parameters in each description are local to that function.\n'+
    lib.catalogue(source?spec:undefined)+'\nProblem inputs a,b,c,d are '+(spec[0]==='b'?'Boolean flags':'integer digits')+'. '+spec[2]+
    '\nReturn one expression with output type '+spec[1]+'. Use only the function names above and a,b,c,d.';
  const check=t=>lib.compose(spec,t);
  item.plan=attempt(ask('plan-'+name,prompt),check);
  if (!source && item.plan.errors!==0) {
    const retry=prompt+'\nYour response: '+item.plan.text+'\n'+feedback(item.plan)+'\nCorrect the composition. Return only the expression.';
    item.repair=attempt(ask('repair-'+name,retry),check);
  }
  if (!source) item.control=attempt(reference[name],check);
  save();
  for (const [arm,r] of Object.entries(item)) {
    if (r.errors===0) r.execution=execute(name+'-'+arm,spec,r.expr);
    console.log(name,arm,r.text,r.errors??r.diagnostic);
    save();
  }
}
