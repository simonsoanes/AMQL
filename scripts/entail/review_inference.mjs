import {readFileSync, writeFileSync, mkdirSync} from 'node:fs';
import {execFileSync} from 'node:child_process';
import {pathToFileURL} from 'node:url';
import {impliesD} from './flaw_audit.mjs';

const template = readFileSync(new URL('./reasoning-review.txt', import.meta.url), 'utf8');

export function promptFor({input,answer}) {
  const rules = input.split(' ');
  if (!rules.every(r => /^[A-D]>[A-D]$/.test(r)) ||

      !['yes','no'].includes(answer)) {
    throw Error('Expected one outgoing rule at most per reachable letter and a yes/no answer');
  }
  traceFromA(input);
  return template.replace('{{rules}}', rules.map(r => r.replace('>', ' -> ')).join('\n'))
    .replace('{{answer}}',answer);
}

function traceFromA(input) {
  const next = new Map(input.split(' ').map(r => r.split('>')));
  const seen = new Set();
  let at = 'A';
  const trace = [at];
  while (at !== 'D' && !seen.has(at) && next.has(at)) {
    if (input.split(' ').filter(rule=>rule[0]===at).length > 1)
      throw Error('Branching requires multiple paths');
    seen.add(at);
    at = next.get(at);
    trace.push(at);
  }
  return trace;
}

// Validate a complete witness independently of the model's verdict wording.
export function assessPath({input,answer}, response) {
  const expected = impliesD(input);
  const result = response.match(/^Answer:\s*(yes|no)\s*$/im)?.[1].toLowerCase();
  const path = response.match(/^Path:[ \t]*([A-D](?:[ \t]*->[ \t]*[A-D])*)[ \t]*\r?$/m)?.[1]
    .split(/\s*->\s*/);
  const trace = traceFromA(input);
  const verified = result === expected && path?.join('') === trace.join('');
  return {input,answer,expected,result,verified,
    decision: verified ? (answer === result ? 'keep' : 'revise') : 'undetermined'};
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [cli,model,source,out] = process.argv.slice(2);
  if (!out) throw Error('Usage: node review_inference.mjs <cli or --replay> <model> <report.json> <directory>');
  const report = JSON.parse(readFileSync(source,'utf8'));
  if (model !== report.model) throw Error('Model must match the source report');
  if (cli !== '--replay') mkdirSync(out);
  const rows = report.rows.map((row,i) => {
    const prompt = promptFor(row);
    const file = out+'/'+i+'.json';
    if (cli === '--replay') {
      const saved = JSON.parse(readFileSync(file,'utf8'));
      if (saved.prompt.trim() !== prompt.trim()) throw Error('Changed prompt at '+i);
      return assessPath(row,saved.response);
    }
    const raw = execFileSync(cli,['--gpu','generate',model,'--chat','--device','--weights','bf16',
      '--steps','48','--temperature','0','--prompt',prompt],{encoding:'utf8',timeout:180000});
    const response = raw.split(/^text: +/m).at(-1).split('<|im_start|>assistant').at(1)
      ?.split('<|im_end|>')[0].split('</think>').at(-1).trim();
    if (!response) throw Error('Expected ChatML response');
    writeFileSync(file,JSON.stringify({prompt,response}));
    return assessPath(row,response);
  });
  const summary = {total:rows.length, correctAnswers:rows.filter(r=>r.result===r.expected).length};
  for (const decision of ['keep','revise','undetermined'])
    summary[decision] = rows.filter(r=>r.decision===decision).length;
  console.log(summary);
  if (cli !== '--replay') writeFileSync(out+'/summary.json',JSON.stringify({model,summary,rows},null,2));
}
