// Evaluation only. Reference functions and task inputs never enter training.
export const goals = {
  routes:['bbbb','bool','A is true. a enables A to B, b enables B to D, c enables A to C, d enables C to D. These are the only directed edges. Is D reachable?',
    (a,b,c,d)=>!!((a&&b)||(c&&d))],
  exclusive:['bbbb','bool','Two devices each need power and a key. a and c are the power and key for device one; b and d are the power and key for device two. Return true if exactly one device works.',
    (a,b,c,d)=>a*c+b*d===1],
  distance:['dddd','digit','The points are (a,b) and (c,d). Return the Manhattan distance between them, capped at nine.',
    (a,b,c,d)=>Math.min(9,Math.abs(a-c)+Math.abs(b-d))],
  spread:['dddd','digit','Compare the unsigned gaps within pairs (a,b) and (c,d). Return the absolute difference between these two gaps.',
    (a,b,c,d)=>Math.abs(Math.abs(a-b)-Math.abs(c-d))],
  threshold:['dddd','bool','Two sensors report pairs (a,c) and (b,d). Alarm if at least one pair differs by three or more in either direction.',
    (a,b,c,d)=>Math.max(Math.abs(a-c),Math.abs(b-d))>=3]
};
export const parts = {
  both:['bb','bool','Both switches a and b must be on for the circuit to work. Does it work?',(a,b)=>a+b===2],
  either:['bb','bool','At least one of a and b must be on. Is this satisfied?',(a,b)=>a+b>=1],
  unique:['bb','bool','Return true when exactly one of a and b is on.',(a,b)=>a+b===1],
  gap:['dd','digit','Return the unsigned distance between a and b on the number line.',(a,b)=>Math.abs(a-b)],
  capped:['dd','digit','Add a and b. If the result exceeds 9 return 9.',(a,b)=>Math.min(a+b,9)],
  large:['d','bool','Return true when a is at least 3.',a=>a>=3]
};
export function question([types,result,task]) {
  const variables='abcd'.slice(0,types.length).split('').join(', ');
  const syntax=types[0]==='b'?'Boolean variables. Use only and, or, not and parentheses.':'integer digits. Use only +, -, min(x,y), max(x,y), <=, ==, and, or, not, parentheses and single digit constants.';
  return 'Write a single Python expression for the following problem. Inputs '+variables+' are '+syntax+
    ' Return a '+(result==='bool'?'Boolean':'digit from 0 to 9')+'. No assignment, code fences or explanation.\n'+task;
}
