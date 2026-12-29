import {execFileSync} from 'node:child_process';
import {mkdirSync,writeFileSync,readFileSync,existsSync} from 'node:fs';
import {parts,goals,question} from './decomposition_cases.mjs';
import {pathToFileURL} from 'node:url';

export function generate(cli,model,out,id,prompt) {
  const path=out+'/'+id+'.json';
  const args=['--gpu','generate',model,'--chat','--device','--weights','bf16','--steps','128','--temperature','0','--prompt',prompt];
  if (existsSync(path)) {
    const saved=JSON.parse(readFileSync(path,'utf8'));
    if (cli!==saved.cli || JSON.stringify(saved.args)!==JSON.stringify(args)) throw Error('Incompatible saved response '+id);
    return saved.response;
  }
  const raw=execFileSync(cli,args,{encoding:'utf8',timeout:360000,windowsHide:true});
  const response=raw.split(/^text: +/m).at(-1).split('<|im_start|>assistant').at(1)?.split('<|im_end|>')[0].split('</think>').at(-1).split(/^position: /m)[0].trim();
  if (!response) throw Error('Expected a ChatML response for '+id);
  writeFileSync(path,JSON.stringify({cli,args,response},null,2));
  console.log(id,response);
  return response;
}
if (import.meta.url===pathToFileURL(process.argv[1]??'').href) {
  const [cli,model,out]=process.argv.slice(2);
  mkdirSync(out,{recursive:true});
  for (const [id,spec] of Object.entries({...parts,...goals})) generate(cli,model,out,id,question(spec));
}

