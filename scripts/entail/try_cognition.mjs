// One trusted request on stdin. Null means leave the original request to the model.
import {readFileSync} from 'node:fs';
import {answer} from './route_cognition.mjs';
const result=answer(readFileSync(0,'utf8'),undefined,process.argv[2]);
console.log(JSON.stringify({handled:result!==null,result}));
