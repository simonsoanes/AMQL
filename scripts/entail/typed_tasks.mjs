import {writeFileSync,mkdirSync} from 'node:fs';
import {execFileSync} from 'node:child_process';
import {pathToFileURL} from 'node:url';

export const tasks = {
  routes: ['bbbb','bool','A is true. a enables A to B, b enables B to D, c enables A to C, d enables C to D. These are the only directed edges. Is D reachable?',(a,b,c,d)=>!!((a&&b)||(c&&d))],
  quorum: ['bbbb','bool','a,b,c are votes. d is a veto. Approve when at least two vote yes and there is no veto.',(a,b,c,d)=>a+b+c>=2&&!d],
  stock: ['ddd','digit','Start with a items, receive b, then remove c. Clamp the final count to the range 0 through 9. No intermediate clamping.',(a,b,c)=>Math.max(0,Math.min(9,a+b-c))],
  median: ['ddd','digit','Return the middle value of a,b,c after sorting, including ties.',(...xs)=>xs.sort((a,b)=>a-b)[1]],
  overlap: ['dddd','bool','Do the closed intervals [a,b] and [c,d] intersect? Touching counts. Return false if either interval has its start greater than its end.',(a,b,c,d)=>Math.max(a,c)<=Math.min(b,d)]
};
export function promptFor(name,rich) {
  const [types,result,task]=tasks[name];
  if (rich==='grounded') {
    if (name!=='routes') throw Error('Grounded probe covers routes only');
    return promptFor(name,'plain')+'\nEach input is a switch for exactly one edge. The capitals are locations; the lowercase variables are switch states. Every switch may change independently. Starting at A, trace possible paths to D. The goal is reachability, even if some switches are off. Check the cases with all switches off and all switches on. Return the expression only.';
  }
  if (rich==='guided') {
    const intro='AMQL will compile your expression into an Entail adapter. The adapter runs on every input. Input decoding and output formatting are provided. You only write the rule. The type checker rejects implicit Boolean to integer conversions, chained comparisons and functions with more than two arguments. Check the result on boundary cases silently.\n';
    const example=types[0]==='b'?'Example for exactly one of two flags: (a or b) and not (a and b)': 'Example for a nonnegative difference: max(0, a - b). Example for a sum in range: 1 <= a + b and a + b <= 8';
    return intro+example+'\n'+promptFor(name,'plain');
  }
  if (rich==='plain') {
    const variables='abcd'.slice(0,types.length).split('').join(', ');
    const syntax=types[0]==='b'?'Boolean variables. Use only and, or, not and parentheses.': 'integer digits. Use only +, -, min(x,y), max(x,y), <=, ==, and, or, not, parentheses and single digit constants.';
    return 'Write a single Python expression for the following problem. Inputs '+variables+' are '+syntax+
      ' Return a '+(result==='bool'?'Boolean':'digit from 0 to 9')+'. No assignment, code fences or explanation.\n'+task;
  }
  const schema = 'Write one typed expression as a JSON array. Use variables '+[...'abcd'.slice(0,types.length)].map(x=>JSON.stringify(x)).join(', ')+' ('+(types[0]==='b'?'Boolean bits':'integer digits 0..9')+'). Literals: integers 0..9 or true, false. Allowed forms: ["and",bool,bool], ["or",bool,bool], ["not",bool], ["le",int,int], ["eq",int,int], ["add",int,int], ["sub",int,int], ["min",int,int], ["max",int,int], ["if",bool,int,int]. Output type: '+result+'.';
  const context = 'AMQL builds a deterministic Entail adapter from the expression. It supplies parsing, invalid input guards and output. You supply only the decision or value. Think of each array as one function call with the operator first. Nest arrays for intermediate results. Each operator has exactly the listed arguments. le means less than or equal. if chooses the first integer for true, the second for false. Intermediate arithmetic may be negative or above 9. Only a final digit must stay within 0..9. A bit is already Boolean. Do not compare it to a number.\nExamples for unrelated tasks:\nExactly one of two bits: ["and",["or","a","b"],["not",["and","a","b"]]]\nSmaller of a and b plus one if a is zero, else just the smaller: ["add",["min","a","b"],["if",["eq","a",0],1,0]]\nCheck boundary cases silently before returning.';
  return schema+'\n'+(rich?context+'\n':'')+'Task: '+task+'\nReturn just the JSON array. No explanation.';
}
if (import.meta.url===pathToFileURL(process.argv[1]??'').href) {
  const [cli,model,out,mode]=process.argv.slice(2);
  if (!out) throw Error('Expected cli model out');
  if (mode && !['plain','guided','grounded'].includes(mode)) throw Error('Expected plain or guided');
  mkdirSync(out);
  for (const [index,name] of Object.keys(tasks).entries()) {
    if (mode==="grounded" && name!=="routes") continue;
    for (const rich of mode?[mode]:[!!(index%2),!(index%2)]) {
      const prompt=promptFor(name,rich);
      const args=['--gpu','generate',model,'--chat','--device','--weights','bf16','--steps','220','--temperature','0','--prompt',prompt];
      const raw=execFileSync(cli,args,{encoding:'utf8',timeout:180000,windowsHide:true});
      const response=raw.split(/^text: +/m).at(-1).split('<|im_start|>assistant').at(1)?.split('<|im_end|>')[0].split(/^position: /m)[0].split('</think>').at(-1).trim();
      const id=name+'-'+(typeof rich==='string'?rich:rich?'rich':'short');
      writeFileSync(out+'/'+id+'.json',JSON.stringify({name,rich,model,prompt,response},null,2));
      console.log(id,response);
    }
  }
}
