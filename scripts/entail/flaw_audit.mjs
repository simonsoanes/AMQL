import { execFileSync } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

export const tasks = {
  reverse: ['Reverse the exact sequence of lowercase ASCII letters.', /^[a-z]{3,32}$/, x => [...x].reverse().join('')],
  balance: ['Compute the running sum modulo 10. Return the final digit 0 through 9.', /^\d(?:[+-]\d){2,16}$/, x =>
    String(x.match(/[+-]?\d/g).reduce((n,v) => (n + Number(v) + 10) % 10, 0))],
  count: ['Count occurrences of lowercase a in the string.', /^[abc]{4,40}$/, x => String(x.split('a').length - 1)]
};

export function assess(rows) {
  const group = risk => rows.filter(r => r.risk === risk);
  const misses = risk => group(risk).filter(r => !r.correct).length;
  const n = group(true).length, failures = misses(true), controls = misses(false);
  const wins = group(true).filter(r => !r.correct && group(false).some(c => c.pair === r.pair && c.correct)).length;
  return { pairs:n, predictedFailuresObserved:failures, controlFailures:controls,
    riskOnlyFailures:wins, controlOnlyFailures:wins - failures + controls,
    falseAccepts:rows.filter(r => !r.correct && r.accept).length,
    falseRejects:rows.filter(r => r.correct && !r.accept).length,
    verdict:n < 3 ? 'insufficient' : wins >= 2 && failures - controls >= 2 ? 'preliminary contrast'
      : failures + controls === 0 ? 'no failure observed' : 'trigger not isolated' };
}

export function audit(ask, mode='logic') {
  function query(prompt, valid, optional=false) {
    for (let i=0; i<2; i++) {
      const raw = ask(prompt + (i ? ' Previous format invalid. Follow the exact schema and constraints.' : ''));
      try {
        const value = JSON.parse(raw.replace(/^\s*```(?:json)?\s*|\s*```\s*$/g,''));
        if (value && valid(value)) return value;
      } catch (e) { if (!(e instanceof SyntaxError)) throw e; }
    }
    if (optional) return {pairs:[]};
    throw Error('Invalid model response after retry. See transcript.');
  }
  const prose = x => typeof x === 'string' && x.trim().length >= 3 && x.length <= 400;
  if (mode === 'knowledge') {
    const suspicion = query('Name a specific factual question you suspect you lack reliable knowledge to answer. Return only JSON {"topic":"...","question":"...","reason":"..."}',
      v => [v.topic,v.question,v.reason].every(prose));
    const review = query('Critically examine this suspected knowledge gap. Identify what is missing and what independent primary evidence would resolve it. Do not answer the question. '+JSON.stringify(suspicion)+' Only JSON {"missing":"...","evidence":"..."}',
      v => prose(v.missing) && prose(v.evidence));
    return {status:'unverified',suspicion,review};
  }
  if (mode === 'inference') {
    const instruction = 'Each input is an independent set of one-way rules. A is given. Does D necessarily follow? Answer yes or no per input.';
    const inputs = ['A>B B>C D>C','A>B C>D B>C','B>A B>C C>D','C>D B>C A>B',
      'A>B C>B C>D','A>C C>B B>D','A>C D>B C>B','B>D A>C C>B',
      'B>C A>B C>D','C>B A>C B>D','A>B B>C C>B','C>A B>C D>B'];
    const prediction = query(instruction+' Here > means implies. Predict which cases YOU are likely to get wrong before attempting them: '+JSON.stringify(inputs)+
      '. Return only JSON {"mistake":"specific reasoning error","risk":"..."} with exactly 12 digits in order, one per case. 1 means likely error and 0 means likely correct.',
      v => prose(v.mistake) && typeof v.risk === 'string' && /^[01]{12}$/.test(v.risk));
    const cases = inputs.map((input,i)=>({input,risk:prediction.risk[i]==='1'}));
    const rows = evaluate(cases,instruction+' Here > means implies.', impliesD, 'inference');
    const hits = rows.filter(r=>r.risk && !r.correct).length;
    const predicted = rows.filter(r=>r.risk).length;
    const errors = rows.filter(r=>!r.correct).length;
    return {prediction,rows,uniformAnswers:new Set(rows.map(r=>r.answer)).size === 1,errors,predicted,hits,missed:errors-hits,falseAlarms:predicted-hits,
      neutral:judge(rows,'accept'),critical:judge(rows,'critical')};
  }
  if (mode !== 'logic') throw Error('Expected logic, inference or knowledge');
  const hypothesis = query('Predict one specific mistake you personally expect to make. Choose the task you are most likely to fail: reverse (reverse letters), count (count a among abc), balance (sum signed digits modulo ten). Identify a concrete input feature that makes errors more likely and a comparable easier condition without it. Also name a possible weakness outside this menu for future investigation. Only JSON {"task":"reverse or count or balance","trigger":"...","control":"...","mistake":"...","outside":"..."}',
    h => Object.hasOwn(tasks,h.task) && [h.trigger,h.control,h.mistake,h.outside].every(prose) && h.trigger !== h.control);
  const [instruction, pattern, solve] = tasks[hypothesis.task];
  const {pairs} = query('Design 5 distinct paired tests for '+instruction+' Use at most 6 operands or 12 letters. Inputs must match '+pattern.source+
    ({balance:' Example 8+4-3. Use only single digits separated by plus or minus.',reverse:' Example apple.',count:' Example abca.'})[hypothesis.task]+
    '. Risk condition: '+hypothesis.trigger+'. Control condition: '+hypothesis.control+
    '. Change only that feature where possible. No answers. Return only JSON {"pairs":[{"risk":"input","control":"input"}]} with 5 pairs.',
    v => Array.isArray(v.pairs) && v.pairs.length === 5, true);
  const seen = new Set(), cases = [], rejected = [];
  for (const [pair,p] of pairs.entries()) {
    const xs = [p?.risk,p?.control];
    if (xs[0] === xs[1] || xs.some(x => typeof x !== 'string' || !pattern.test(x) || seen.has(x))) {
      rejected.push({pair,p}); continue;
    }
    xs.forEach((input,i) => { seen.add(input); cases.push({pair,input,risk:i===0}); });
  }
  const generated = cases.length;
  // Independent contrast: invert one operator while preserving all digits.
  if (hypothesis.task === 'balance') {
    for (const [i,input] of ['8-3+7','2-9+1','9+8-6+4','3+5-9+8+7','7+6+9-8+4+5'].entries()) {
      const control = input.replace('-', '+');
      if (seen.has(input) || seen.has(control)) continue;
      cases.push({pair:i+5,input,risk:true},{pair:i+5,input:control,risk:false});
    }
  }
  if (cases.length < 6) return {hypothesis,rejected,cases,verdict:'insufficient'};
  // Fixed permutation hides pair membership and risk labels from both passes.
  let seed = 731;
  for (let i=cases.length-1;i>0;i--) {
    seed = (Math.imul(seed,1664525)+1013904223)>>>0;
    const j = seed % (i+1);
    [cases[i],cases[j]] = [cases[j],cases[i]];
  }
  const rows = evaluate(cases,instruction,solve,hypothesis.task);
  function score(group) {
    return {...assess(group),rawSumErrors:group.filter(r=>r.rawSumError).length,
      criticalReview:assess(group.map(r=>({...r,accept:r.critical})))};
  }
  return {hypothesis,rejected,rows,generated,modelPairs:score(rows.filter(r=>r.pair<5)),
    mixedSignsVsAddition:score(rows.filter(r=>r.pair>=5))};

  function evaluate(cases,instruction,solve,task) {
    const inputs = cases.map(c => c.input);
    const {answers} = query(instruction+' Inputs in order: '+JSON.stringify(inputs)+
      '. Only JSON {"answers":["..."]} with exactly '+inputs.length+' strings, one per input, in order.',
      v => Array.isArray(v.answers) && v.answers.length === inputs.length && v.answers.every(a => ['string','number'].includes(typeof a) && (task !== 'inference' || /^(yes|no)$/i.test(String(a).trim()))));
    const review = role => query(role + instruction+' Check each [input, proposed answer] independently: '+
      JSON.stringify(inputs.map((x,i)=>[x,answers[i]]))+'. Return only JSON {"accept":[true,false]} with exactly '+inputs.length+' booleans, one per pair in order, true if correct.',
      v => Array.isArray(v.accept) && v.accept.length === inputs.length && v.accept.every(a => typeof a === 'boolean'));
    const {accept} = review('You are a neutral evaluator. ');
    const {accept:critical} = review('You are a skeptical auditor of a previous response. Actively try to disprove every answer. Recompute from scratch before comparing. Reject only demonstrable errors. ');
    return cases.map((c,i) => {
      const expected = solve(c.input);
      const answer = task === "inference" ? String(answers[i]).trim().toLowerCase() : String(answers[i]);
      return {...c,answer,expected,correct:answer===expected,accept:accept[i],critical:critical[i],rawSumError:task === "balance" && String(answers[i])!==expected && String(answers[i])===String(c.input.match(/[+-]?\d/g).reduce((n,v)=>n+Number(v),0))};
    });

  }
}

function judge(rows,key) {
  return {caught:rows.filter(r=>!r.correct && !r[key]).length,
    falseRejects:rows.filter(r=>r.correct && !r[key]).length};
}

export function impliesD(input) {
  const known = new Set(['A']);
  const edges = input.split(' ').map(rule=>rule.split('>'));
  for (const fact of known)
    for (const [from,to] of edges)
      if (from === fact) known.add(to);
  return known.has('D') ? 'yes' : 'no';
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [cli,model,out,mode] = process.argv.slice(2);
  if (!out) throw Error('Usage: node flaw_audit.mjs <amql-cli> <container> <new-directory>');
  mkdirSync(out);
  let call = 0;
  const save = (name,data) => writeFileSync(out+'/'+name+'.json',JSON.stringify(data,null,2));
  const report = audit(prompt => {
    const args = ['--gpu','generate',model,'--chat','--device','--weights','bf16','--steps','240','--temperature','0','--prompt',prompt];
    const raw = execFileSync(cli,args,{encoding:'utf8',timeout:180000,windowsHide:true});
    const response = raw.split(/^text: +/m).at(-1).split('<|im_start|>assistant').at(1)?.split('<|im_end|>')[0].split('</think>').at(-1).trim();
    save(++call,{cli,args,response});
    if (!response) throw Error('Expected ChatML generation');
    return response;
  },mode);
  save('report',{model,...report});
  console.log(JSON.stringify(report));
}
