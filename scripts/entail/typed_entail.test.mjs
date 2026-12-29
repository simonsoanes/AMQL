import {test} from 'node:test';
import assert from 'node:assert/strict';
import {compileTyped,parsePlain,domain} from './typed_entail.mjs';

test('slot and result types, arity, bounds and node budget',()=>{
  for (const bad of [['not','b'],['eq','a',0],['and','a','a',true],['or','a','c'],
    ['__proto__','a'],['le','b',false],['and',1,'a']])
    assert.throws(()=>compileTyped('bd','bool',bad));
  assert.throws(()=>compileTyped('d','digit',['add','a',1]),/9 => 10/);
  assert.throws(()=>compileTyped('d','digit',['sub',0,'a']),/1 => -1/);
  assert.throws(()=>compileTyped('b','bool',parsePlain('not '.repeat(20)+'a')),/budget/);
  assert.throws(()=>compileTyped('ddddd','digit','a'));
});
test('parser rejects trailing statements, arbitrary calls and chained comparisons',()=>{
  for (const bad of ['a; b','a or eval(b)','1 <= a <= 2','a.b','a[1]','a()','min(a,b,c)','a > b'])
    assert.throws(()=>parsePlain(bad));
});
test('conditional result preserves integer values and zero',()=>{
  const {evaluate}=compileTyped('bd','digit',['if','a',0,'b']);
  assert.equal(evaluate([0,9]),9);
  assert.equal(evaluate([1,9]),0);
});
test('Boolean precedence over the complete domain',()=>{
  const {evaluate}=compileTyped('bbbb','bool',parsePlain('a and b or c and not d'));
  for (const xs of domain('bbbb')) {
    const [a,b,c,d]=xs;
    assert.equal(evaluate(xs),!!((a&&b)||(c&&!d)));
  }
});
test('extended syntax lowers to the same operations',()=>{
  assert.deepEqual(parsePlain('min(a,b,c)',true),['min',['min','a','b'],'c']);
  const {evaluate}=compileTyped('dd','bool',parsePlain('a > b or a >= b and not a < b',true));
  for (const [a,b] of domain('dd')) assert.equal(evaluate([a,b]),a>=b);
});
test('digit clamping permits negative intermediates',()=>{
  const {evaluate}=compileTyped('ddd','digit',parsePlain('max(0,min(9,a+b-c))'));
  assert.equal(evaluate([0,1,9]),0);
  assert.equal(evaluate([8,5,4]),9);
});
