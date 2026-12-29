import {compileTyped,domain,parsePlain} from './typed_entail.mjs';

// Reference functions belong to the harness. A model may propose expressions
// or call trees, never a reference function or an approval flag.
export function assess(spec,expr) {
  const [types,output,,oracle]=spec;
  const compiled=compileTyped(types,output,expr);
  let errors=0,total=0,example;
  for (const xs of domain(types)) {
    const expected=oracle(...xs);
    if (output==='bool' ? typeof expected!=='boolean' :
      !Number.isInteger(expected)||expected<0||expected>9) throw Error('Invalid reference result');
    const actual=compiled.evaluate(xs);
    total++;
    if (expected!==actual) {
      errors++;
      example ??= {input:xs,expected,actual};
    }
  }
  return {total,errors,example};
}

// Plans are trees of named, fixed-arity calls. Inlining substitutes a local
// slot once; an inserted subtree must never be rebound in the caller.
export function parsePlan(text) {
  if (typeof text!=='string' || text.length>1024) throw Error('Plan too long');
  const tokens=text.match(/[a-z]+|\S/g)??[];
  let pos=0;
  function read(depth) {
    if (depth>8) throw Error('Plan too deep');
    const name=tokens[pos++];
    if (!name || !/^[a-z]+$/.test(name)) throw Error('Expected a name');
    if (tokens[pos]!=='(') return name;
    pos++;
    const call=[name,read(depth+1)];
    while (tokens[pos]===',') { pos++; call.push(read(depth+1)); }
    if (tokens[pos++]!==')') throw Error('Expected )');
    return call;
  }
  const plan=read(0);
  if (!Array.isArray(plan)||pos!==tokens.length) throw Error('Expected one complete function call');
  return plan;
}

export function library() {
  const verified=new Map();
  function admit(name,spec,expression) {
    if (!/^[a-z]{2,24}$/.test(name)||verified.has(name)) throw Error('Invalid or duplicate name');
    const expr=parsePlain(expression,true);
    const result=assess(spec,expr);
    if (!result.errors) {
      const [types,output,description]=spec;
      const truth=new Map();
      for (const xs of domain(types)) truth.set(xs.join(''),spec[3](...xs));
      verified.set(name,{types,output,description,expr,truth});
    }
    return result;
  }
  function catalogue(goal) {
    let entries=[...verified];
    if (goal) {
      // Forward type reachability, followed by backward relevance.
      const available=new Set(goal[0]);
      const result=f=>f.output==='bool'?'b':'d';
      const possible=f=>[...f.types].every(t=>available.has(t));
      for (const _ of entries)
        for (const [,f] of entries) if (possible(f)) available.add(result(f));
      entries=entries.filter(([,f])=>possible(f));
      const needed=new Set([goal[1]==='bool'?'b':'d']);
      for (const _ of entries)
        for (const [,f] of entries) if (needed.has(result(f)))
          for (const t of f.types) needed.add(t);
      entries=entries.filter(([,f])=>needed.has(result(f)));
    }
    return entries.map(([name,{types,output,description}])=>{
      const args=[...types].map(t=>t==='b'?'bool':'digit');
      return name+'('+args.join(',')+') -> '+output+' : '+description;
    }).join('\n');
  }
  function compose(spec,text) {
    const [types,output]=spec;
    if (!/^[bd]{1,4}$/.test(types)) throw Error('Invalid goal input types');
    const steps=[];
    let budget=96;
    function expand(node,want) {
      if (typeof node==='string') {
        const i='abcd'.indexOf(node);
        if (node.length!==1||i<0||types[i]!==want) throw Error('Wrong or missing input '+node);
        return {expr:node,value:xs=>xs[i]};
      }
      const [name,...args]=node;
      const fn=verified.get(name);
      if (!fn) throw Error('Unverified operation '+name);
      if (args.length!==fn.types.length) throw Error('Wrong arity for '+name);
      if ((fn.output==='bool'?'b':'d')!==want) throw Error('Wrong result type for '+name);
      const children=args.map((arg,i)=>expand(arg,fn.types[i]));
      function bind(term) {
        if (--budget<0) throw Error('Expansion budget exceeded');
        if (typeof term==='string') return children['abcd'.indexOf(term)].expr;
        if (!Array.isArray(term)) return term;
        return [term[0],...term.slice(1).map(bind)];
      }
      const expr=bind(fn.expr);
      const result=compileTyped(types,fn.output,expr);
      // Check each wiring against the local contract on the reachable
      // tuples. The final goal oracle checks whether the wiring was useful.
      const key=xs=>children.map(c=>Number(c.value(xs))).join('');
      const value=xs=>fn.truth.get(key(xs));
      const seen=new Set();
      for (const xs of domain(types)) {
        seen.add(key(xs));
        if (value(xs)!==result.evaluate(xs)) throw Error('Binding mismatch for '+name);
      }
      steps.push({name,call:node,output:fn.output,reachable:seen.size});
      return {expr,value};
    }
    const {expr}=expand(parsePlan(text),output==='bool'?'b':'d');
    return {expr,steps,...assess(spec,expr)};
  }
  function operations() {
    return [...verified].map(([name,f])=>({
      name,types:f.types,type:f.output==='bool'?'b':'d',
      lookup:args=>f.truth.get(args.join(''))
    }));
  }
  return {admit,catalogue,compose,operations};
}
// Bounded synthesis over two disjoint pairs and one final binary operation.
// This is a separate comparator. It uses the goal checker to select a plan.
export function searchPairs(lib,spec,limit=2000) {
  const [types,output,,oracle]=spec;
  if (!/^[bd]{4}$/.test(types)) throw Error('Search requires four inputs');
  const ops=lib.operations();
  function apply(op,args) {
    return {
      type:op.type,
      call:op.name+'('+args.map(a=>a.call).join(',')+')',
      value:xs=>op.lookup(args.map(a=>Number(a.value(xs))))
    };
  }
  const inputs=[...types].map((type,i)=>({type,call:'abcd'[i],value:xs=>xs[i]}));
  function* pairs(i,j) {
    for (const f of ops) {
      if (f.types!==types[i]+types[j]) continue;
      const node=apply(f,[inputs[i],inputs[j]]);
      yield node;
      for (const g of ops) if (g.types===node.type) yield apply(g,[node]);
    }
  }
  const rows=[...domain(types)].map(xs=>[xs,oracle(...xs)]);
  let tried=0;
  const want=output==='bool'?'b':'d';
  for (let i=0;i<4;i++) for (let j=0;j<4;j++) {
    if (i===j) continue;
    for (let k=0;k<4;k++) {
      if (k===i||k===j) continue;
      const l=6-i-j-k;
      for (const left of pairs(i,j)) for (const right of pairs(k,l)) {
        for (const f of ops) {
          if (f.type!==want||f.types!==left.type+right.type) continue;
          if (tried>=limit) return {tried,status:'budget'};
          tried++;
          const node=apply(f,[left,right]);
          if (rows.every(([xs,y])=>node.value(xs)===y)) {
            const result=lib.compose(spec,node.call);
            if (result.errors) throw Error('Search disagrees with compilation');
            return {tried,status:'verified',text:node.call,...result};
          }
        }
      }
    }
  }
  return {tried,status:'exhausted'};
}
