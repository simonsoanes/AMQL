import {execFileSync} from 'node:child_process';
import {mkdirSync,writeFileSync,readFileSync} from 'node:fs';

const [cli,model,out,prior] = process.argv.slice(2);
if (!out) throw Error('Usage: node adapter_rules.mjs <cli> <model> <new-directory>');
mkdirSync(out);
let prompt = `Write the missing AMQL Entail rule expressions for three programs. The parser and output code are supplied. Use only linear integer expressions with +, -, integer coefficients like 2*x and equality == to a constant. No parentheses or modulo operator. A comma between conditions means AND. Example for a sum of 5: x + y == 5.
1. previous: input digit x. Write the expression for the previous digit wrapping zero to nine. You have a flag z that is 1 when x is zero, otherwise 0. Return just the arithmetic expression.
2. equal: inputs x and y are digits. Write the condition for equal digits by comparing a linear expression to a constant.
3. chain: x, y, w are 0 or 1 indicating A implies B, B implies C, C implies D respectively. A is given. Write the condition under which D follows.
Only JSON, three strings {"previous":"...","equal":"...","chain":"..."}`;
let original;
if (prior) {
  const saved = JSON.parse(readFileSync(prior+'/rules.json','utf8'));
  if (saved.args[2] !== model || saved.args.at(-1) !== prompt) throw Error('Mismatched draft');
  original = parse(saved.response);
  const {cases} = JSON.parse(readFileSync(prior+'/evaluation/previous.json','utf8'));
  const errors = cases.filter(c=>c.expected && c.expected!==c.reply).slice(0,2);
  if (!errors.length) throw Error('No counterexamples');
  prompt = prompt.split('2. equal')[0].replace('three programs','one program')+
    'Your previous expression was '+original.previous+'. The interpreter found '+JSON.stringify(errors)+
    '. Check the zero and nonzero branches separately. Fix the expression. Only JSON {"previous":"..."}';
}
const args = ['--gpu','generate',model,'--chat','--device','--weights','bf16','--steps','150','--temperature','0','--prompt',prompt];
const raw=execFileSync(cli,args,{encoding:'utf8',timeout:180000});
const response=raw.split(/^text: +/m).at(-1).split('<|im_start|>assistant').at(1)?.split('<|im_end|>')[0].split('</think>').at(-1).trim();
writeFileSync(out+'/rules.json',JSON.stringify({args,response},null,2));
console.log(response);

function parse(text) { return JSON.parse(text.replace(/^```(?:json)?\s*|\s*```$/g,'')); }
const revised = parse(response);
const rules = original ? {...original,previous:revised.previous} : revised;
for (const [name,n] of Object.entries({previous:1,equal:2,chain:3})) {
  const expr = rules[name];
  if (typeof expr !== 'string' || !/^[xywz0-9 +*,=-]{1,80}$/.test(expr))
    throw Error('Unexpected expression for '+name);
  const lines = ['program '+name, 'state value, digit, colon, asked, valid',
    'for i in 0 to '+(n===3?1:9),'  token "{i}" means value = i, digit = 1','end',
    'token ":" means colon = 1','token "?" means asked = 1'];
  const guards = ['asked'];
  for (let i=0;i<n;i++) {
    const variable = 'xyw'[i];
    const offset = 2*(n-i)-1;
    lines.push('state '+variable+', known'+i,'attend back '+offset,
      '  '+variable+' <- value','  known'+i+' <- digit','end');
    guards.push('known'+i);
    if (i>0) {
      lines.push('state sep'+i,'attend back '+(offset+1),'  sep'+i+' <- colon','end');
      guards.push('sep'+i);
    }
  }
  lines.push('entail valid when '+guards.join(', '));
  if (n===1) {
    lines.push('state z, result, o[10]','entail z when x == 0',
      'entail result = '+expr+' when valid','for i in 0 to 9',
      '  entail o[i] when valid, result == i','  emit "{i}" when o[i]','end');
  } else {
    lines.push('state yes, no','entail yes when valid, '+expr,
      'entail no when valid, not yes','emit "Y" when yes','emit "N" when no');
  }
  writeFileSync(out+'/'+name+'.entail.txt',lines.join('\n')+'\n');
}
