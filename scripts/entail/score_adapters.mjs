import {execFileSync} from 'node:child_process';
import {mkdirSync,writeFileSync,readFileSync} from 'node:fs';

const [cli,model,dir] = process.argv.slice(2);
if (!dir) throw Error('Usage: node score_adapters.mjs <cli> <container> <draft-directory>');
const suites = {
  previous:['?', 'a?', '5!', 'x', '2:?', '7'],
  equal:['?', '2?', ':2?', '2:?', '2-2?', 'a:2?', '1:a?', '1:1!'],
  chain:['?', '1:1?', '1:1:?', '1:1:2?', '2:1:1?', '1:2:1?', '1-1:1?', '1:1-1?', '1:1:1!']
};
for (const name of Object.keys(suites))
  suites[name] = suites[name].map(prompt=>({prompt,expected:''}));
for (let a=0;a<10;a++) {
  suites.previous.push({prompt:a+'?',expected:String((a+9)%10)});
  for (let b=0;b<10;b++)
    suites.equal.push({prompt:a+':'+b+'?',expected:a===b?'Y':'N'});
}
for (let i=0;i<8;i++)
  suites.chain.push({prompt:i.toString(2).padStart(3,'0').split('').join(':')+'?',expected:i===7?'Y':'N'});

const results = {};
const out = dir+'/evaluation';
mkdirSync(out);
function run(...args) {
  return execFileSync(cli,['entail',...args],{encoding:'utf8',timeout:30000,stdio:'pipe'});
}
for (const [name,cases] of Object.entries(suites)) {
  const file = dir+'/'+name+'.entail.txt';
  const path = out+'/'+name;
  const r = results[name] = {stage:'check',tested:0};
  writeFileSync(path+'.jsonl',cases.map(c=>JSON.stringify(c)).join('\n'));
  try {
    readFileSync(file);
    r.check = run('check',file);
    r.stage = 'adapter';
    r.build = run('adapter',file,'--tokenizer',model,'--out',path);
    r.stage = 'interpreter';
    run('run',file,'--tokenizer',model,'--cases',path+'.jsonl','--report',path+'.json','--max-tokens','2');
    const replies = JSON.parse(readFileSync(path+'.json','utf8')).cases;
    if (replies.length !== cases.length) throw Error('Incomplete report');
    r.tested = replies.length;
    r.valid = replies.filter(c=>c.expected!=='').length;
    r.wrong = replies.filter(c=>c.expected!=='' && c.reply!==c.expected).length;
    r.falseTriggers = replies.filter(c=>c.expected==='' && c.reply!=='').length;
    r.stage = r.wrong || r.falseTriggers || r.build.includes('not tokens:') ? 'failed' : 'passed';
  } catch (e) {
    if (!e.status) throw e;
    r.diagnostic = e.stderr.trim();
  }
  console.log(name,r.stage,r.diagnostic ?? r.tested);
}
writeFileSync(out+'/summary.json',JSON.stringify({model,results},null,2));
