// Declarative training curriculum. First event is required, second carries the
// rest of the evidence. Removing the first must make execution return X.
import {writeFileSync} from 'node:fs';
const domains=Object.entries({
    programming:['compiler tests','debugger checks','patch suite'],
    scientific:['physics tests','chemistry suite','astronomy checks'],
    writing:['editing suite','translation tests','summary benchmarks'],
    mathematics:['algebra tests','geometry suite','calculus checks'],
    planning:['calendar tests','scheduling suite','route planner'],
    retrieval:['citation checks','search benchmarks','lookup tests']
}).map(([family,item])=>({family,item,who:['Sam','Rae','Alex']}));
function face(name,letter,description,needs,first,second,queries,values={x:[0,9],y:[0,9]}) {
    const id=name.replaceAll('-','_');
    const data={program:id,label:id,description,needs,frame:'@3'+letter,values,length:[2,2],
        events:[first,second].map(([role,encode,...phrases],i)=>({role,encode,phrases,once:true,
            ...(i===0?{required:true,position:'first'}:{})})),
        query:{encode:'9a0',phrases:queries},invalid:['X'],domains};
    const variant=(role,encode,...phrases)=>data.events.push({role,encode,phrases,once:true});
    if(name==='coverage')
        variant('all','2a{y}2b0','A and B each ran {y} times.','{who} exercised both groups in {y} passes.');
    if(name==='entail-lint') {
        delete data.events[0].required;
        delete data.needs;
        variant('duplicate','1a{y}','Line {y} redeclares a.');
        variant('unbound','2c{y}','Line {y} reads undeclared c.');
        variant('end','4a{y}','Line {y} closes another block.');
        variant('open','3a{y}','Line {y} starts another block with no end.');
    }
    if(name==='error-classify') {
        variant('timeout','1c11d{y}','The run timed out after {y} seconds.');
        variant('malformed','1c21d{y}','The reply failed parsing at position {y}.');
        variant('empty','1c31d{y}','Nothing came back after {y} retries.');
    }
    writeFileSync(new URL('./self-improvement/'+name+'.interface.json',import.meta.url),JSON.stringify(data,null,2)+'\n');
}
face('error-classify','E','classify an evaluation outcome as pass, wrong answer, timeout, malformed or missing','the expected answer',
    ['expected','1a{x}','The answer key in the {item} says {x}.','{who} expected {x}.','The gold value was {x}.'],
    ['reply','1b{y}1c0','The model returned {y}.','We got a well-formed reply of {y}.','The run produced {y}.'],
    ['How should I label this evaluation outcome?','Did the model give the wrong answer?','Which error bucket fits?']);
face('regression','R','compare a candidate score to the previous baseline, higher is better','a baseline score',
    ['baseline','1a{x}','The {item} previously scored {x}.','Our baseline got {x}.','The old build scored {x}.'],
    ['candidate','1b{y}','The new build scores {y}.','This revision got {y}.','{who} measured {y} after the change.'],
    ['Have we regressed?','Did this improve on the old score?','Which build did better?']);
face('coverage','C','determine whether every required test category ran','the required categories',
    ['required','1a01b0','Both groups A and B must run for the {item}.','The plan requires suites A and B.','{who} requires both test groups A and B.'],
    ['ran','2a{y}','We ran only A for {y} iterations.','Group A ran {y} times and B never ran.','{who} executed A alone {y} times.'],
    ['What is the coverage status?','Have we exercised every required group?','Is the test plan fully covered?'],{y:[1,9]});
face('invariants','I','check whether a measurement lies within an inclusive interval','the permitted bounds',
    ['limits','1a{x}1b{z}','The {item} allow {x} through {z} inclusive.','The invariant is a range from {x} to {z}.','{who} set limits of {x} and {z}.'],
    ['sample','1c{y}','We measured {y}.','The reading was {y}.','{who} saw a value of {y}.'],
    ['Was the invariant broken?','Does that stay within bounds?','Is that reading allowed?'],{x:[0,4],z:[5,9],y:[0,9]});
face('adapter-conflict','A','check whether two adapters force incompatible tokens for an identical trigger','both trigger IDs',
    ['triggers','1a{x}1b{z}','In the {item} the adapter triggers are {x} and {z}.','Their activation IDs are {x} and {z}.','{who} assigned trigger IDs {x} and {z}.'],
    ['outputs','1c{y}1d{w}','The forced tokens are {y} and {w}.','They override with token {y} and token {w}.','The two adapters emit {y} and {w}.'],
    ['Can these overrides collide?','Are the adapters in conflict?','Will they force contradictory outputs?'],{x:[0,2],z:[0,2],y:[0,9],w:[0,9]});
face('experiment','T','track a hypothesis and trial and compare the result to its success criterion','hypothesis and trial IDs',
    ['identity','1a{x}1b{z}','For the {item}, hypothesis {x} is on trial {z}.','{who} ran trial {z} of hypothesis {x}.','This is hypothesis {x}, experiment number {z}.'],
    ['result','1c{y}1d{w}','We needed at least {y} and observed {w}.','The target was {y} or higher. We got {w}.','{who} set a minimum of {y} and measured {w}.'],
    ['Did the trial meet its objective?','Was the experiment successful?','Did this hypothesis pass its test?'],{x:[0,9],z:[0,9],y:[0,9],w:[0,9]});
face('entail-lint','L','lint an Entail symbol and block trace for structural errors','the declaration and block trace',
    ['trace','1a03a02a04a0','The {item} show a declaration of a, a block opening, a read of a, then end.','{who} declared a, opened a block, read a and closed it.','Trace: declare a, begin, read a, end.'],
    ['context','1b{y}','Then there was a declaration of b on line {y}.','Line {y} declares b.','{who} added a declaration of b at line {y}.'],
    ['Will this Entail trace pass lint?','Is the symbol and block structure valid?','Are there declaration or scope errors?'],{y:[1,9]});
face('promotion','P','check a candidate against minimum score and maximum regressions for promotion','the release thresholds',
    ['thresholds','1a{x}1c{z}','For the {item} we require at least {x} points and at most {z} regressions.','The release floor is {x} and the regression cap is {z}.','{who} requires a score of {x} or better with no more than {z} losses.'],
    ['results','1b{y}1d{w}','It scored {y} with {w} regressions.','We got {y} points and {w} losses.','{who} counted {w} regressions at score {y}.'],
    ['Does this qualify for promotion?','Would it pass the release gate?','Is the candidate eligible?'],{x:[0,9],z:[0,4],y:[0,9],w:[0,4]});
