import {execFileSync} from 'node:child_process';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {compileTyped,parsePlain} from './typed_entail.mjs';

// A local prototype. Files are written to a new directory; the adapter stays inactive.
const [cli,model,contractFile,out]=process.argv.slice(2);
if (!out) throw Error('Usage: node build_typed.mjs <cli> <container> <contract.json> <new-dir>');
const contract=JSON.parse(readFileSync(contractFile,'utf8'));
const {inputs,output,expression}=contract;
if (!Array.isArray(inputs) || inputs.some(t=>t!=='bit'&&t!=='digit'))
  throw Error('Inputs must be an array of bit or digit types');
const expr=typeof expression==='string'?parsePlain(expression,true):expression;
const {source}=compileTyped(inputs.map(t=>t[0]).join(''),output,expr);
mkdirSync(out);
const file=join(out,'program.entail.txt');
writeFileSync(file,source);
writeFileSync(join(out,'contract.json'),JSON.stringify({...contract,expression:expr},null,2));
const result=execFileSync(cli,['entail','adapter',file,'--tokenizer',model,'--out',join(out,'adapter')],
  {encoding:'utf8',timeout:60000,windowsHide:true});
if (result.includes('not tokens:')) throw Error('Unbound tokens in candidate: '+result);
console.log(result);
