import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
const [file,...reports] = process.argv.slice(2);
const truth = readFileSync(file,'utf8').trim().split('\n').map(line=>JSON.parse(line));
for(const report of reports) {
    const {cases} = JSON.parse(readFileSync(report));
    assert.equal(cases.length, truth.length);
    const groups = {};
    cases.forEach(({prompt,reply,said},i)=>{
        const {category,completion,answer} = truth[i];
        assert.equal(prompt,truth[i].prompt);
        const expected = completion.replace('<|im_end|>','');
        const actual = reply.trim();
        for (const name of category === 'control' ? [category] : [category,'tools']) {
            const g = groups[name] ??= {n:0,triggered:0,frame:0,final:0,exact:0};
            g.n++;
            g.triggered += +(said>0);
            g.frame += +(category!=='control' && actual.split('\n')[0]===expected.split('\n')[0]);
            g.final += +(category==='control' ? actual.replace(/^\*\*([0-9])\*\*$/, '$1')===expected :
                /(?:^|\n)Answer:\s*([0-9])$/i.exec(actual)?.[1]===String(answer));
            g.exact += +(actual===expected);
        }
    });
    console.log(report);
    console.table(groups);
}
