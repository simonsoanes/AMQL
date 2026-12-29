import {execFileSync} from 'node:child_process';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';

const [cli,model,out,prior] = process.argv.slice(2);
if (!out) throw Error('Usage: node write_adapters.mjs <cli> <container> <new-directory> [prior-directory]');
mkdirSync(out);
const example = readFileSync(new URL('../../docs/entail-language.md',import.meta.url),'utf8').split('```')[1];
const tasks = {
  previous:'Given a digit followed by ?, emit the previous digit, wrapping 0 to 9. Emit nothing for a missing digit or a non-digit before ?.',
  equal:'Given two single digits separated by : and followed by ?, emit Y if equal or N if different. Emit nothing for missing digits or a different separator.',
  chain:'The input is three bits separated by : followed by ?. The bits mean A implies B, B implies C, C implies D respectively when 1. A is given. Emit Y if D follows, otherwise N. Emit nothing for incomplete input, non-bits or other separators.'
};
for (const [name,task] of Object.entries(tasks)) {
  let prompt = 'Write one complete AMQL Entail adapter source file. Return only code inside one fenced code block. No prose. Reference syntax example:\n'+example+
    '\nRules: declare every state before use. attend back 1 reads the previous token, attend back 2 reads two tokens back and so on. Separate conditions with commas (AND). Missing history and unassigned states default to zero. Emit only at the question mark. Each digit and punctuation mark is one token.\nWrite program '+name+'. '+task;
  if (prior) {
    const path = prior+'/'+name+'.entail.txt';
    const original = JSON.parse(readFileSync(prior+'/'+name+'.json','utf8'));
    if (original.args[2] !== model || original.args.at(-1) !== prompt)
      throw Error('Expected first draft from this model and task');
    let diagnostic = 'Parsed successfully.';
    try {
      execFileSync(cli,['entail','check',path],{timeout:10000,stdio:'pipe'});
    } catch (e) {
      if (!e.status) throw e;
      diagnostic = e.stderr.toString().split('\n')[0];
    }
    prompt += '\nReview your earlier draft against this task. Check the token offsets, valid input guard and output for each branch. State values are numeric. Use separate boolean states for different literal outputs, e.g. emit "Y" when yes. Preserve correct steps and fix demonstrated errors. Return the complete corrected code only.\nCompiler: '+diagnostic+'\nDraft:\n'+readFileSync(path,'utf8');
  }
  const args = ['--gpu','generate',model,'--chat','--device','--weights','bf16','--steps','640','--temperature','0','--prompt',prompt];
  const raw = execFileSync(cli,args,{encoding:'utf8',timeout:180000,windowsHide:true});
  const response = raw.split(/^text: +/m).at(-1).split('<|im_start|>assistant').at(1)?.split('<|im_end|>')[0].split('</think>').at(-1).trim();
  writeFileSync(out+'/'+name+'.json',JSON.stringify({cli,args,response},null,2));
  const source = response?.match(/```[^\n]*\n([\s\S]*?)```/)?.[1] ?? response;
  if (source) writeFileSync(out+'/'+name+'.entail.txt',source);
  console.log(name,source?.length);
}
