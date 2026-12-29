// Only this module writes Entail. No string from the expression becomes source.
const ops = new Map([
  ['and',['bbb',(a,b)=>a&&b]], ['or',['bbb',(a,b)=>a||b]],
  ['not',['bb',a=>!a]], ['le',['bii',(a,b)=>a<=b]], ['eq',['bii',(a,b)=>a===b]],
  ['add',['iii',(a,b)=>a+b]], ['sub',['iii',(a,b)=>a-b]],
  ['min',['iii',Math.min]], ['max',['iii',Math.max]],
  ['if',['ibii',(f,a,b)=>f?a:b]]
]);

export function* domain(types, prefix=[]) {
  if (!types.length) { yield prefix; return; }
  for (let i=0;i<(types[0]==='b'?2:10);i++)
    yield* domain(types.slice(1),[...prefix,i]);
}

export function compileTyped(types,output,expr) {
  if (typeof types!=='string' || !/^[bd]{1,4}$/.test(types) || !['bool','digit'].includes(output))
    throw Error('Expected one to four bit/digit slots and bool or digit output');
  const lines = ['program typed_rule','state val, num, colon, startmark, asked, valid, started',
    'for i in 0 to 9','  token "{i}" means val = i, num = 1','end',
    'token ":" means colon = 1','token "@" means startmark = 1','token "?" means asked = 1',
    'attend back '+2*types.length,'  started <- startmark','end'];
  const guards=['started','asked'];
  for (let i=0;i<types.length;i++) {
    const back=2*(types.length-i)-1;
    lines.push('state slot'+i+', known'+i,'attend back '+back,
      '  slot'+i+' <- val','  known'+i+' <- num','end');
    guards.push('known'+i);
    if (types[i]==='b') guards.push('slot'+i+' <= 1');
    if (i) {
      lines.push('state sep'+i,'attend back '+(back+1),'  sep'+i+' <- colon','end');
      guards.push('sep'+i);
    }
  }
  lines.push('entail valid when '+guards.join(', '));
  let count=0;
  function visit(node,want,path,depth) {
    if (++count>96 || depth>12) throw Error('Expression exceeds node or depth budget');
    const dest='term'+count;
    const check=got=>{
      if (got!==want) throw Error(path+' expected '+(want==='b'?'Boolean':'integer'));
    };
    if (typeof node==='string' && /^[a-d]$/.test(node)) {
      const i='abcd'.indexOf(node);
      if (i>=types.length) throw Error(path+' unknown slot');
      check(types[i]==='b'?'b':'i');
      return {ref:'slot'+i,run:xs=>types[i]==='b'?Boolean(xs[i]):xs[i]};
    }
    lines.push('state '+dest);
    if (typeof node==='boolean' || (Number.isInteger(node)&&node>=0&&node<=9)) {
      check(typeof node==='boolean'?'b':'i');
      lines.push('entail '+dest+' = '+Number(node));
      return {ref:dest,run:()=>node};
    }
    if (!Array.isArray(node)||!ops.has(node[0])) throw Error(path+' unknown expression');
    const [op,...args]=node;
    const [sig,fn]=ops.get(op);
    check(sig[0]);
    if (args.length!==sig.length-1) throw Error(path+' wrong arity for '+op);
    const children=args.map((v,i)=>visit(v,sig[i+1],path+'['+(i+1)+']',depth+1));
    const [x,y,z]=children.map(c=>c.ref);
    const emit=s=>lines.push('entail '+dest+' '+s);
    function choose(flag,left,right) {
      emit('= '+left+' when '+flag);
      emit('= '+right+' when not '+flag);
    }
    switch(op) {
      case 'and': emit('when '+x+', '+y); break;
      case 'or': emit('when '+x+' + '+y+' >= 1'); break;
      case 'not': emit('when not '+x); break;
      case 'eq': case 'le': emit('when '+x+' - '+y+(op==='eq'?' == 0':' <= 0')); break;
      case 'add': case 'sub': emit('= '+x+(op==='add'?' + ':' - ')+y); break;
      case 'if': choose(x,y,z); break;
      case 'min': case 'max': {
        const flag='pick'+dest;
        lines.push('state '+flag,'entail '+flag+' when '+x+' - '+y+' <= 0');
        if (op==='min') choose(flag,x,y);
        else choose(flag,y,x);
        break;
      }
    }
    return {ref:dest,run:xs=>fn(...children.map(c=>c.run(xs)))};
  }
  const root=visit(expr,output==='bool'?'b':'i','$',0);
  if (output==='bool') {
    lines.push('state yes, no','entail yes when valid, '+root.ref,
      'entail no when valid, not '+root.ref,'emit "Y" when yes','emit "N" when no');
  } else {
    for (const xs of domain(types)) {
      const v=root.run(xs);
      if (v<0 || v>9) throw Error('Digit out of range on '+xs.join(':')+' => '+v);
    }
    lines.push('state o[10]','for i in 0 to 9','  entail o[i] when valid, '+root.ref+' == i',
      '  emit "{i}" when o[i]','end');
  }
  return {source:lines.join('\n')+'\n',evaluate:root.run};
}

// A small expression grammar. Model text is never passed to Python or eval.
export function parsePlain(text,expanded=false,allowAbs=false) {
  if (typeof text!=='string'||text.length>2048) throw Error('Expected a short expression');
  const tokens=text.match(/[a-zA-Z_]+|[0-9]+|<=|>=|==|\S/g)??[];
  if (tokens.length>256) throw Error('Token budget exceeded');
  let pos=0;
  function eat(t) {
    if (tokens[pos]!==t) return false;
    pos++;
    return true;
  }
  function need(t) {
    if (!eat(t)) throw Error('Expected '+t+' at token '+pos);
  }
  function atom() {
    if (eat('(')) {
      const value=disjunction();
      need(')');
      return value;
    }
    const t=tokens[pos++];
    if (allowAbs && t==='abs') {
      need('(');
      const value=disjunction();
      need(')');
      return ['max',value,['sub',0,value]];
    }
    if (t==='min'||t==='max') {
      need('(');
      const a=disjunction();
      need(',');
      let value=[t,a,disjunction()];
      while (expanded && eat(',')) value=[t,value,disjunction()];
      need(')');
      return value;
    }
    if (/^[a-d]$/.test(t)) return t;
    if (/^[0-9]$/.test(t)) return Number(t);
    if (t==='True'||t==='False') return t==='True';
    throw Error('Expected atom at token '+(pos-1));
  }
  function sum() {
    let node=atom();
    while (tokens[pos]==='+'||tokens[pos]==='-')
      node=[tokens[pos++]==='+'?'add':'sub',node,atom()];
    return node;
  }
  function condition() {
    if (eat('not')) return ['not',condition()];
    const left=sum();
    if (eat('<=')) return ['le',left,sum()];
    if (eat('==')) return ['eq',left,sum()];
    if (expanded && eat('>')) return ['not',['le',left,sum()]];
    if (expanded && eat('<')) return ['not',['le',sum(),left]];
    if (expanded && eat('>=')) return ['le',sum(),left];
    return left;
  }
  function conjunction() {
    let node=condition();
    while (eat('and')) node=['and',node,condition()];
    return node;
  }
  function disjunction() {
    let node=conjunction();
    while (eat('or')) node=['or',node,conjunction()];
    return node;
  }
  const expr=disjunction();
  if (pos!==tokens.length) throw Error('Unexpected token '+tokens[pos]+' at '+pos);
  return expr;
}
