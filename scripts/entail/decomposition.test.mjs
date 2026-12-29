import {test} from 'node:test';
import assert from 'node:assert/strict';
import {library,parsePlan,assess} from './decomposition.mjs';
import {goals,parts} from './decomposition_cases.mjs';

test('an incorrect part cannot be called or advertised',()=>{
  const lib=library();
  const r=lib.admit('both',parts.both,'a or b');
  assert.equal(r.errors,2);
  assert.deepEqual(r.example,{input:[0,1],expected:false,actual:true});
  assert.equal(lib.catalogue(),'');
  assert.throws(()=>lib.compose(goals.routes,'both(a,b)'),/Unverified/);
  assert.equal(lib.admit('both',parts.both,'a and b').total,4);
  assert.throws(()=>lib.admit('both',parts.both,'a and b'),/duplicate/);
});

test('local truth does not certify the wrong global wiring',()=>{
  const lib=library();
  lib.admit('both',parts.both,'a and b');
  lib.admit('either',parts.either,'a or b');
  const wrong=lib.compose(goals.routes,'either(both(a,c),both(b,d))');
  assert.equal(wrong.errors,4);
  assert.equal(wrong.steps.length,3);
  const good=lib.compose(goals.routes,'either(both(a,b),both(c,d))');
  assert.equal(good.errors,0);
  assert.equal(good.total,16);
  assert.equal(lib.compose(goals.routes,'both(a,a)').steps[0].reachable,2);
});

test('intermediate digits feed predicates followed by a Boolean result',()=>{
  const lib=library();
  lib.admit('gap',parts.gap,'max(a,b)-min(a,b)');
  lib.admit('large',parts.large,'a>=3');
  lib.admit('either',parts.either,'a or b');
  const r=lib.compose(goals.threshold,'either(large(gap(a,c)),large(gap(b,d)))');
  assert.equal(r.total,10000);
  assert.equal(r.errors,0);
  assert.deepEqual(r.steps.map(s=>s.reachable),[100,10,100,10,4]);
  assert.throws(()=>lib.compose(goals.threshold,'either(a,b)'),/Wrong/);
  assert.throws(()=>lib.compose(goals.threshold,'gap(a,b)'),/result type/);
  assert.throws(()=>lib.compose(goals.threshold,'large(a,b)'),/arity/);
  assert.throws(()=>lib.compose(goals.threshold,'large(e)'),/missing input/);
  assert.throws(()=>lib.compose(goals.threshold,'large(either(a,b))'),/result type/);
});

test('reusing the same operation at two levels preserves slot bindings',()=>{
  const lib=library();
  lib.admit('gap',parts.gap,'max(a,b)-min(a,b)');
  assert.equal(lib.compose(goals.spread,'gap(gap(a,b),gap(c,d))').errors,0);
});

test('reject invalid contracts and non-plan syntax',()=>{
  for (const bad of ['a','fn(a,b);foo()','fn(a,2)','fn(a,b','foo()','fn(a).x','fn('.repeat(10)+'a'+')'.repeat(10)])
    assert.throws(()=>parsePlan(bad));
  assert.throws(()=>assess(['b','bool','',()=>1],true),/reference/);
});

import {searchPairs} from './decomposition.mjs';
import {parsePlain} from './typed_entail.mjs';

test('filtering keeps only constructible functions that can feed the goal',()=>{
  const lib=library();
  lib.admit('both',parts.both,'a and b');
  lib.admit('gap',parts.gap,'max(a,b)-min(a,b)');
  lib.admit('large',parts.large,'a>=3');
  assert.doesNotMatch(lib.catalogue(goals.routes),/large|gap/);
  assert.doesNotMatch(lib.catalogue(goals.spread),/both|large/);
  assert.match(lib.catalogue(goals.threshold),/large/);
});
test('bounded search uses only verified parts and can fail closed',()=>{
  const lib=library();
  lib.admit('both',parts.both,'a and b');
  assert.equal(searchPairs(lib,goals.routes).status,'exhausted');
  lib.admit('either',parts.either,'a or b');
  assert.equal(searchPairs(lib,goals.routes,1).status,'budget');
  const result=searchPairs(lib,goals.routes);
  assert.equal(result.status,'verified');
  assert.equal(result.errors,0);
  assert.equal(result.steps.length,3);
});
test('absolute value is opt-in and preserves signed intermediates',()=>{
  assert.throws(()=>parsePlain('abs(a-b)',true));
  assert.equal(assess(parts.gap,parsePlain('abs(a-b)',true,true)).errors,0);
});
