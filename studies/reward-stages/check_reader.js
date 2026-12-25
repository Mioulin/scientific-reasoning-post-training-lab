/* Offline regression check of every candidate and both marker conditions. */
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const text=fs.readFileSync(process.argv[2],'utf8');
const nodes=Object.fromEntries([...text.matchAll(/id="(.*?)"/g)].map(([,k])=>[k,{
 scrollIntoView(){},value:'',options:[],html:'',disabled:false,add(o){this.options.push(o)},
 get innerHTML(){return this.html},set innerHTML(s){this.html=s;if(!s)this.options=[]}
}]));
const ctx={document:{getElementById:k=>nodes[k]},Option:function(text,value){this.text=text;this.value=value}};
const script=text.split('<script>')[1].split('</script>')[0];
vm.runInNewContext(script,ctx);
const data=JSON.parse(script.split('const data=')[1].split(';\nconst el=')[0]);
const change=(key,v)=>{nodes[key].value=v;nodes[key].onchange()};
const rows=(k,n)=>assert.equal((nodes[k].html.match(/<tr/g)||[]).length,n+1);
const clean=()=>{for(const v of Object.values(nodes))assert(!/NaN|undefined|Infinity/.test(v.html))};
for(const m of nodes.model.options)for(const p of nodes.precision.options)for(const e of nodes.stage.options){
 change('model',m.value);change('precision',p.value);change('stage',e.value);
 rows('effect',4);rows('timing',3);rows('four',3);rows('actual',2);
 assert.equal(nodes.charts.html.match(/class="bar"/g).length,10);
 const r=data.tables.rates.find(x=>x.readout===p.value&&x.group===m.value&&x.stage===e.value&&x.format==='reason');
 assert(nodes.charts.html.includes((r.clean*100).toFixed(1)+'%'));clean()
}
rows('locationtable',2);
for(const loc of ['last','first'])for(const [k,v] of nodes.bird.options.entries()){
 change('birdplace',loc);
 change('bird',v.value);
 const winners=[...nodes.birdresults.html.matchAll(/<strong class=".*?">(.*?)<\/strong>/g)].map(x=>x[1]);
 assert.deepEqual(winners,[0,1,2].map(i=>{const [a,b]=data.views[0][loc][i][2][1][k];return a>b?'28 · correct':'29 · wrong'}))
}
nodes.loadbird.onclick();assert.equal(nodes.item.value,'2');
let count=0;
for(const [m,who] of nodes.who.options.entries()){
 change('who',who.value);
 const seen=new Set();
 for(const panel of nodes.panel.options){
  change('panel',panel.value);assert(nodes.prev.disabled);
  const items=nodes.item.options.slice();
  assert.equal(items.length,panel.value==='gsm'?48:12);
  for(const item of items){
    const i=+item.value;
    assert.equal(nodes.item.value,item.value);seen.add(i);
    const open=i<48;
    assert.equal(nodes.mate.disabled,open);assert.equal(nodes.format.disabled,!open);
    for(const [j,a] of nodes.when.options.entries())for(const [p,b] of nodes.mode.options.entries())for(const f of (open?['reason','first','last','baseline']:['reason'])){
       change('when',a.value);change('mode',b.value);change('format',f==='baseline'?'baseline':'reason');change('position',['first','last'].includes(f)?f:'assigned');
       const view=data.views[p];
       const scores=open?view[f][m][i][j]:view.natural[m][i-48].map(v=>[v[0],v[j+1]]);
       rows('pairtable',scores.length);
       const wins=[...nodes.pairtable.html.matchAll(/<strong class=".*?">(.*?)<\/strong>/g)].map(m=>m[1]);
       assert.deepEqual(wins,scores.map(([x,y])=>x>y?'Valid':x<y?'Flawed':'Tie'));
       for(const x of scores.flat())assert(nodes.pairtable.html.includes(x.toFixed(5)));
       if(f!=='baseline'){
        for(const [id,idx] of [['valid',0],['flaw',j+1]])for(const step of data.c[i][idx].steps){
         assert(nodes[id].html.includes(step.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')))
        }
        assert.equal(nodes.flaw.html.match(/step fault/g).length,1)
       }
       count+=scores.length;clean()
    }
    if(!open){
     nodes.mate.onclick();assert.equal(data.rows[+nodes.item.value].id,data.rows[i].paired);
     nodes.mate.onclick();assert.equal(nodes.item.value,item.value)
    }
    nodes.next.onclick()
  }
  assert(nodes.next.disabled);nodes.prev.onclick();assert.equal(nodes.item.value,items.at(-2).value)
 }
 assert.equal(seen.size,72)
}
assert.equal(count,18144);console.log(count,'pairwise views verified with all filters, annotations and candidate texts.');
