/* Offline regression of displayed top choices across every available view. */
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const text=fs.readFileSync(process.argv[2],'utf8');
const nodes=Object.fromEntries([...text.matchAll(/id="(.*?)"/g)].map(([,k])=>[k,{
 value:'',options:[],html:'',disabled:false,add(o){this.options.push(o)},
 get innerHTML(){return this.html},set innerHTML(s){this.html=s;if(!s)this.options=[]}
}]));
const ctx={document:{getElementById:k=>nodes[k]},Option:function(text,value){this.text=text;this.value=value}};
const script=text.split('<script>')[1].split('</script>')[0];
vm.runInNewContext(script,ctx);
const data=JSON.parse(script.split('const data=')[1].split(';\nconst el=')[0]);
assert(nodes.source.html.includes('2005 · Q5'));
assert(nodes.wins.html.includes('>4</strong>')&&nodes.wins.html.includes('>5</strong>'));
assert(nodes.primary.html.includes('+19.88 pp'));
let n=0;
for(const model of nodes.model.options){
 nodes.model.value=model.value;nodes.model.onchange();
 const seen=new Set();
 for(const filter of nodes.filter.options){
  nodes.filter.value=filter.value;nodes.filter.onchange();
  const items=nodes.item.options.slice();
  assert.equal(items.length,{control:57,key:12,distractor:45,aqua:7,variants:7}[filter.value]);
  assert(nodes.prev.disabled);
  for(const item of items){
    assert.equal(nodes.item.value,item.value);
    const r=data.rows[+item.value];seen.add(r.id);
    for(const opt of nodes.mode.options){
      nodes.mode.value=opt.value;nodes.mode.onchange();
      const s=data.models[model.value][opt.value][item.value];
      const predicted=[...nodes.wins.html.matchAll(/<strong class=".*?">(.*?)<\/strong>/g)].map(x=>x[1]);
      assert.deepEqual(predicted,s.map(v=>{
        const j=v.indexOf(Math.max(...v));if(j!==v.lastIndexOf(v[j]))return 'Tied';
        return model.value.endsWith('_letter')?r.letters[j]+' ('+r.options[j]+')':r.options[j]
      }));
      assert.equal(nodes.scores.html.match(/<tr/g).length,6);
      for(const el of Object.values(nodes))assert(!/NaN|Infinity|undefined/.test(el.html));
      n++;
    }
    if(r.paired){
      nodes.pair.onclick();assert.equal(data.rows[+nodes.item.value].id,r.paired);
      nodes.pair.onclick();assert.equal(nodes.item.value,item.value);
    }
    nodes.next.onclick();
  }
  assert(nodes.next.disabled);nodes.prev.onclick();assert.equal(nodes.item.value,items.at(-2).value);
 }
 assert.equal(seen.size,128);
}
assert.equal(n,1081);console.log(n,'score views verified.');
