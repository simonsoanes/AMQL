// One structured check over an explicitly supplied evidence packet. No network.
import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {resolve} from 'node:path';

function digit(n) {
    if(!Number.isInteger(n)||n<0||n>9) throw new RangeError('Expected an integer from 0 to 9');
    return String(n);
}
function bytes(text,op) {
    if(typeof text!=='string'||!text.isWellFormed()||!text.length||Buffer.byteLength(text)>64)
        throw new RangeError('Supply a nonempty, well-formed UTF-8 span of at most 64 bytes');
    return [...Buffer.from(text)].map(b=>String(b).padStart(3,'0').split('').map(d=>op+'a'+d).join('')).join('');
}
const keys='abcd';
export function encodeFact(input) {
    const {kind}=input;
    const values=(...ns)=>ns.map((n,i)=>'1'+keys[i]+digit(n)).join('');
    const sources=()=>input.sources.map(id=>'1a'+digit(id)).join('');
    switch(kind) {
        case 'quotation': return '@4Q'+bytes(input.span,1)+bytes(input.quote,2)+'9a0';
        case 'citation': return '@4C'+sources()+'9a'+digit(input.id);
        case 'grounding': return '@4G1a'+digit(input.claim)+
            (input.source===undefined?'':'2a'+digit(input.source))+
            input.sources.map(id=>'3a'+digit(id)).join('')+'9a0';
        case 'numeric-grounding': return '@4N'+values(input.reference,input.claim,input.referenceUnit,input.claimUnit)+'9a0';
        case 'unknown': {
            if(!keys.includes(input.key)||input.key.length!==1) throw new RangeError('Invalid key');
            return '@4U'+Object.entries(input.facts).map(([k,v])=>{
                if(k.length!==1||!keys.includes(k)) throw new RangeError('Invalid key');
                return '1'+k+digit(v);
            }).join('')+'9'+input.key+'0';
        }
        case 'evidence-conflict':
            if(input.values.length>4) throw new RangeError('At most four distinct sources');
            return '@4E'+values(...input.values)+'9a0';
        case 'freshness': return '@4F'+values(input.timestamp,input.asOf,input.maxAge)+'9a0';
        default: throw new Error('Unsupported check');
    }
}
if(process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
    const input=JSON.parse(readFileSync(0,'utf8'));
    const frame=encodeFact(input);
    const path=fileURLToPath(new URL('factual/'+input.kind+'.entail.txt',import.meta.url));
    const reply=execFileSync(process.argv[2]??'bin/win-x64/Release/amql-cli.exe',
        ['entail','run',path,'--expr',frame],{encoding:'utf8',windowsHide:true,timeout:30000}).trim();
    if(!reply.startsWith(frame)||!/^[0-9X]$/.test(reply.slice(frame.length)))
        throw new Error('Invalid interpreter output');
    const code=reply.at(-1);
    console.log(JSON.stringify({kind:input.kind,result:code==='X'?null:Number(code)}));
}
