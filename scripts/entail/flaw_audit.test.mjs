import {test} from 'node:test';
import assert from 'node:assert/strict';
import {audit,assess,tasks} from './flaw_audit.mjs';

test('independent checks handle negative sums, repeated letters and zero',()=>{
  assert.equal(tasks.balance[2]('2-9+1'),'4');
  assert.equal(tasks.reverse[2]('abbc'),'cbba');
  assert.equal(tasks.count[2]('bbbb'),'0');
});

test('a skeptical judge can catch errors while rejecting good answers',()=>{
  const prompts=[];
  const replies=[
    {task:'balance',trigger:'signed terms',control:'positive terms',mistake:'raw sum',outside:'history'},
    {pairs:Array(5).fill({risk:'bad',control:'bad'})}
  ];
  const report=audit(prompt=>{
    prompts.push(prompt);
    if (replies.length) return JSON.stringify(replies.shift());
    if (prompt.includes('Inputs in order')) {
      const inputs=JSON.parse(prompt.split('order: ')[1].split('. Only')[0]);
      return JSON.stringify({answers:inputs.map(x=>x.includes('-')?'42':tasks.balance[2](x))});
    }
    return JSON.stringify({accept:Array(10).fill(prompt.includes('neutral'))});
  });
  assert.equal(report.rejected.length,5);
  assert.equal(report.mixedSignsVsAddition.falseAccepts,5);
  assert.equal(report.mixedSignsVsAddition.criticalReview.falseRejects,5);
  assert.equal(report.mixedSignsVsAddition.rawSumErrors,0);
  assert.equal(prompts[3].split('Check each')[1],prompts[4].split('Check each')[1]);
});

test('unverified knowledge stays unverified even when a critic asserts certainty',()=>{
  const replies=[{topic:'history',question:'Which year?',reason:'conflicting dates'},
    {missing:'publication date',evidence:'archive',verified:true}];
  const result=audit(()=>JSON.stringify(replies.shift()),'knowledge');
  assert.equal(result.status,'unverified');
});

test('shared failures do not isolate a trigger',()=>{
  const rows=[0,1,2].flatMap(pair=>[true,false].map(risk=>({pair,risk,correct:false,accept:true})));
  assert.equal(assess(rows).verdict,'trigger not isolated');
});

test('prediction, neutral review and skeptical review are independently scored',()=>{
  const replies=[
    {mistake:'reverse implication',risk:'101010101010'},
    {answers:Array(12).fill('yes')},
    {accept:Array(12).fill(true)},
    {accept:Array(12).fill(false)}
  ];
  const r=audit(()=>JSON.stringify(replies.shift()),'inference');
  assert.equal(r.errors,6);
  assert.equal(r.hits,5);
  assert.equal(r.falseAlarms,1);
  assert.equal(r.missed,1);
  assert.deepEqual(r.neutral,{caught:0,falseRejects:0});
  assert.deepEqual(r.critical,{caught:6,falseRejects:6});
  assert.equal(r.rows[10].expected,'no');
  assert.equal(r.rows[3].expected,'yes');
});

import {assessPath,promptFor} from './review_inference.mjs';

test('check both kinds of proposals and require the complete path',()=>{
  const r={input:'A>B B>C C>D',answer:'no'};
  const proof='Path: A -> B -> C -> D\nAnswer: yes';
  assert.equal(assessPath(r,proof).decision,'revise');
  assert.equal(assessPath({...r,answer:'yes'},proof).decision,'keep');
  assert.equal(assessPath(r,'Path: A -> D\nAnswer: yes').decision,'undetermined');
  assert.equal(assessPath(r,'Path: A -> B -> C -> D\nAnswer: no').decision,'undetermined');
  assert.equal(assessPath(r,'Verdict: keep').decision,'undetermined');
});

test('paths must respect direction and terminate at a dead end or a cycle',()=>{
  const r={input:'B>A B>C C>D',answer:'no'};
  assert.throws(()=>promptFor({input:'A>B A>C C>D',answer:'yes'}));
  assert.equal(assessPath(r,'Path: A\nAnswer: no').decision,'keep');
  const disconnected={input:'A>B C>B C>D',answer:'no'};
  assert.equal(assessPath(disconnected,'Path: A -> B -> C -> D\nAnswer: yes').decision,'undetermined');
  assert.equal(assessPath(disconnected,'Path: A -> B\nAnswer: no').decision,'keep');
  assert.equal(assessPath({input:'A>B B>C C>B',answer:'yes'},'Path: A -> B -> C -> B\nAnswer: no').decision,'revise');
});

