// Run: node tools/test_inverse_replay.js <generated replay.html>
// Regression for a freeze at shared phase/impact timestamps and UI smoke test.
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const html = fs.readFileSync(process.argv[2], 'utf8');
const script = html.split('<script>')[1].split('</script>')[0];
const elements = {};
const commands = [];
const context = new Proxy({}, {get: (o,k) => o[k] || ((...a) => commands.push([k,...a]))});
const env = {
  document:{getElementById(id){return elements[id] ||= {value:id==='speed'?'.5':'0',add(){},getContext(){return context}}}},
  Option: function(){}, performance:{now:()=>0}, requestAnimationFrame(){}, console, assert
};
vm.createContext(env); vm.runInContext(script, env);
vm.runInContext(`
for (let i=0;i<data.length;i++) {
  use(i);
  const d=data[i], a=d.frames;
  const duplicates=a.filter((v,k)=>k>0&&v[0]===a[k-1][0]);
  assert(duplicates.length>=1);
  for(const v of duplicates){
    const boundary=v[0], before=sampleAt(a,boundary-.01), after=sampleAt(a,boundary+.01);
    assert(Math.abs(after[0]-(boundary+.01))<1e-8);
    assert(Math.abs(before[0]-(boundary-.01))<1e-8);
    assert(after[0]>before[0]);
  }
  const pre=sampleAt(a,-.05), hit=sampleAt(a,0), post=sampleAt(a,.05);
  const distance=(x,y)=>Math.hypot(...x.map((v,k)=>v-y[k]));
  assert(distance(pre[5],hit[5])>.1,'racket must move into contact');
  assert(distance(hit[5],post[5])>.1,'racket must move after contact');
  assert(distance(sampleAt(d.path,0).slice(1),d.contact)<1e-10);
  assert(distance(sampleAt(d.path,.05).slice(1),d.contact)>.1);
  el('impact').onclick();assert(t===0);
  for(const x of [-d.prep,-.1,-.05,0,.025,.05,d.post,d.duration]){t=x;draw()}
  console.log(d.title+': swing and follow-through verified');
}
`,env);
assert(commands.length>0);
