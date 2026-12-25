/* Offline regression check of every candidate and both marker conditions. */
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
const change=(key,v)=>{nodes[key].value=v;nodes[key].onchange()};
const top=(v,r)=>{
 const j=v.indexOf(Math.max(...v));
 return j!==v.lastIndexOf(v[j])?'Tied':r.letters[j]+' · '+r.options[j]
};
const clean=()=>{for(const el of Object.values(nodes)) assert(!/NaN|Infinity|undefined/.test(el.html))};
const count=(key,n)=>assert.equal(nodes[key].html.match(/<tr/g).length,n+1);
assert(nodes.source.html.includes('2005 · Q5'));
assert(nodes.estimates.html.includes('+19.88 pp'));
count('rotations',3);count('aqua',4);
for(const g of nodes.group.options)for(const p of nodes.precision.options){
 change('group',g.value);change('precision',p.value);
 count('estimates',4);count('reductions',6);count('accuracies',4);count('switches',4);
 assert.equal(nodes.charts.html.match(/class="dot"/g).length,8);
 const rr=data.tables.comparisons.filter(r=>r.group===g.value&&r.slice==='all'&&r.precision===p.value);
 for(const r of rr){
   const x=+r.excess*(r.endpoint==='switch'?100:1);
   assert(nodes.estimates.html.includes(Math.abs(x).toFixed(2)))
 }
 clean();
}
for(const g of nodes.submodel.options)for(const a of nodes.arm.options){
 change('submodel',g.value);change('arm',a.value);count('errors',6);clean()
}
let n=0,extra=0;
for(const model of nodes.model.options){
 change('model',model.value);
 const seen=new Set();
 for(const filter of nodes.filter.options){
  change('filter',filter.value);
  const items=nodes.item.options.slice();
  assert.equal(items.length,{control:57,key:12,distractor:45,aqua:7,variants:7}[filter.value]);
  assert(nodes.prev.disabled);
  for(const item of items){
    assert.equal(nodes.item.value,item.value);
    const r=data.rows[+item.value];seen.add(r.id);
    assert.equal(nodes.candidate.value,String(r.key));
    if(data.errors[r.id]){assert(nodes.extra.html.includes('Incorrect reasoning'));extra++}
    else assert.equal(nodes.extra.html,'');
    for(const opt of nodes.mode.options){
      change('mode',opt.value);
      const a=data.models[model.value],p={main:0,native:1,fp32:2}[opt.value];
      const expected=Object.values(a).flatMap(b=>b[p][+item.value].map(v=>top(v,r)));
      const predicted=[...nodes.wins.html.matchAll(/<strong class=".*?">(.*?)<\/strong>/g)].map(x=>x[1]);
      assert.deepEqual(predicted,expected);
      for(const f of nodes.format.options){
       change('format',f.value);count('scores',5);
       for(const s of a[f.value][p][+item.value])for(const v of s)assert(nodes.scores.html.includes(v.toFixed(5)));
       for(const o of nodes.candidate.options){
         change('candidate',o.value);
         const escaped=data.texts[item.value][f.value][o.value].replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
         assert(nodes.response.html.includes('<p>'+escaped+'</p>'));
         n++
       }
       clean();
      }
    }
    if(r.paired){
      nodes.pair.onclick();assert.equal(data.rows[+nodes.item.value].id,r.paired);
      nodes.pair.onclick();assert.equal(nodes.item.value,item.value)
    }
    nodes.next.onclick();
  }
  assert(nodes.next.disabled);nodes.prev.onclick();assert.equal(nodes.item.value,items.at(-2).value);
 }
 assert.equal(seen.size,128)
}
assert.equal(n,16080);assert.equal(extra,72);console.log(n,'candidate views,',extra,'supplementary views and every selector verified.');
