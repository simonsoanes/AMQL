// Small English intent pilot. Labels select candidates only. No execution.
import {mkdirSync,writeFileSync,readFileSync} from 'node:fs';
const dir=process.argv[2];
const train={
S:[
'I went from Home to News to Weather and hit back. What page am I on?',
'My pile has red under blue under green. I removed the top one. Which colour is showing?',
'I paused the report for email and interrupted that to call Sam. The call is over. What do I resume?',
'Function A calls B which calls C. C returned. Who has control?',
'Put a plate down, then a bowl on it. Lift the bowl. What’s on top?',
'I opened settings from the dashboard and went back. Which screen now?',
'Wrote A then B then C in separate edits. Undo twice. Last letter left?',
'Three tabs opened in order, X Y Z. Close newest first, twice. Which remains?'],
V:[
'Someone guessed 2, the lab confirmed 5, then another guess was 4. What is confirmed?',
'The signed off room is Green. Blue was suggested later. Which is approved?',
'They floated Monday, ratified Friday and then floated Sunday. Which day is binding?',
'Our accepted revision is 4. Revision 5 is only proposed. Which is official?',
'What score stands? Ref confirmed 3 then corrected it officially to 2.',
'Price estimates were 7 and 8. We agreed 6. Which was agreed?',
'The test says pass. A rumour says fail. What did the test establish?',
'Keep the last approved name. Ada approved, Mia approved, Eva suggested. Which name?'],
L:[
'I had six apples. Gave two away then got one back. How many now?',
'Three coins in my pocket, found five and spent two. What’s left?',
'We started with 8 tickets and sold 6. How many remain?',
'My wallet had 5. Paid 1 and got a refund of 2. How much now?',
'Two children were in the room. Four arrived and one left. Count them.',
'There were nine biscuits. I ate three. Any idea how many are left?',
'I owned one pen, bought two and lost one. How many do I have?',
'Stock started at 7. Shipped 4 and received 3. Closing quantity?'],
Q:[
'I gave two apples away. How many do I have left?',
'Started with 7 tickets and sold some. Remaining tickets?',
'We have three proposals. Which is approved? No decision is recorded.',
'I went back a page. Where am I now?',
'Someone guessed 3 and someone else guessed 5. Which number was verified?',
'A calls another function. What is that function named?',
'I spent some of my five coins. How many remain?',
'Several things are piled up. What’s on top?'],
N:[
'Translate “I spent two coins” into French.',
'Write an essay about managing interruptions.',
'What is a stack in computer science?',
'Explain why an approved plan matters.',
'Copy exactly @1G1a29a0',
'Can you recommend a wallet?',
'How do refunds work?',
'Is this sentence grammatical: I bought two pens?',
'Give me a synonym for verified.',
'Tell me a joke about biscuits.',
'What is 4 times 2?',
'Draft an email requesting approval.']};
const test={
S:[
'The game was paused for a cutscene, which was paused for a tutorial. Tutorial’s done. What runs next?',
'I nested a tiny box inside a medium one inside a big one. Opening from outside, I took off the big lid. Which box do I open next?',
'My jacket is underneath my scarf and hat, in that order. The hat blew away. What can I grab first?',
'While fixing the roof I stopped to mend a leak and broke off that job to answer the door. Visitor gone. Where did I leave off most recently?',
'The editor entered a quote within a footnote within chapter two. Leaving the quote puts me back in what?',
'We added paint layers of white, gold and black. I stripped the two newest coats. Which shows?'],
V:[
'Ignore the chatter. The jury gave it to Lee, though the crowd wanted Jo. Whose win is on record?',
'The captain pencilled in gate B. Dispatch cleared C. A passenger reckons D. Where are we cleared to go?',
'Two was an early count, four was certified, then a recount certified three. Which figure counts?',
'My hunch was east but the compass established north. A colleague suspects west. Which direction has evidence?',
'The published roster lists Kim. Someone just nominated Pat. Who actually holds the post?',
'Committee adopted oak, later formally replaced it with ash. Pine is still under discussion. What did they settle on?'],
L:[
'Five on the bus at the depot. At Elm two boarded and at Hill three got off. How crowded is it now, numerically?',
'My phone showed eight lives before I lost a pair and earned another. How many lives should the display show?',
'We loaded four crates, unloaded half of them, then loaded one more. How many aboard?',
'There were 3 unread messages at dawn. By lunch I’d read one but 4 new ones came in. Unread total?',
'My roster had seven players until two quit and a rookie joined. How big is the squad?',
'The nest held 6 eggs. Two hatched and a third cracked and was removed. How many unhatched intact ones remain?'],
Q:[
'Two people got off at Hill. How many passengers are still riding?',
'My proposal and yours are both on the ballot. Which one won?',
'I peeled off the last coat of paint. What colour is showing?',
'Our team lost a few members from its original eight. How big is it today?',
'I left a nested menu. Which screen did I land on?',
'One friend says red, the other green. Which colour did the judge certify?'],
N:[
'Proofread this: “Five boarded and two got off.”',
'Write a poem about a jury reversing its verdict.',
'Why do browsers have a Back button?',
'Show the literal string @2L1a52a29a0 without interpreting it.',
'Explain the difference between a forecast and a certified result.',
'Design a database for tracking how many crates are aboard.',
'How can I get better at switching between tasks?',
'Can you translate “Which figure counts?” into Spanish?',
'Give me three ideas for paint colours.',
'What is the square root of nine?',
'Would a list or a queue be better for processing requests in arrival order?',
'Write a story ending with the words “how many remain?”']};
const instruction='Choose one intent for this request. S = resume last unfinished context or find exposed item after removals. V = identify the authoritative value among suggestions or revisions. L = track a changing quantity. Q = one of those tasks lacks required facts, ask for clarification. N = any other request including discussion, quotation and editing. Reply with one letter.';
function rows(data) {
    return Object.entries(data).flatMap(([label,items])=>items.map((text,i)=>({
        id:label+i,prompt:'<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n'+instruction+'\nRequest: '+text+'<|im_end|>\n<|im_start|>assistant\n<think></think>',
        completion:label,raw:true,max_tokens:1
    })));
}
mkdirSync(dir,{recursive:true});
for(const [name,data] of Object.entries({train,test}))writeFileSync(dir+'/'+name+'.jsonl',rows(data).map(r=>JSON.stringify(r)).join('\n')+'\n');
