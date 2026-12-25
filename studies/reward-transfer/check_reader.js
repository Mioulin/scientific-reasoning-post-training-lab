// Test the offline script across the supplied results with a minimal DOM.
const fs=require("node:fs"),vm=require("node:vm"),assert=require("node:assert/strict");
const html=fs.readFileSync(process.argv[2],"utf8");
const nodes=Object.fromEntries([...html.matchAll(/id="(.*?)"/g)].map(([,k])=>[k,{
    value:"", options:[], html:"",
    add(opt){this.options.push(opt)},
    get innerHTML(){return this.html},
    set innerHTML(v){if(!v)this.options=[];this.html=v}
}]));
const ctx={document:{getElementById:k=>nodes[k]},Option:function(text,value){this.text=text;this.value=value}};
vm.runInNewContext(html.split("<script>")[1].split("</script>")[0],ctx);
assert.equal(nodes.model.options.length,3);assert.equal(nodes.domain.options.length,3);
assert.equal(nodes.arm.options.length,5);assert(nodes.source.html.includes("393 Hz"));
assert(nodes.decisions.html.includes("196 Hz"));
assert.equal(nodes.primary.html.match(/<tr/g).length,7);
let count=0;
for(const model of nodes.model.options){
 nodes.model.value=model.value;
 for(const panel of nodes.domain.options){
  nodes.domain.value=panel.value;
  nodes.domain.onchange();
  const n={math:103,science:56,gsm:64}[panel.value];
  assert.equal(nodes.which.options.length,n);
  for(const arm of nodes.arm.options){
   nodes.arm.value=arm.value;nodes.arm.onchange();
   assert.equal(nodes.fit.options.length,9);
   assert.equal(nodes.four.html.match(/<tr/g).length,5);
   assert.equal(nodes.best.html.match(/<tr/g).length,9);
   for(const fit of nodes.fit.options){
    nodes.fit.value=fit.value;nodes.fit.onchange();
    nodes.which.value=nodes.which.options[0].value;nodes.which.onchange();
    assert(nodes.prev.disabled);
    for(let i=0;i<n;i++){
     assert.equal(nodes.which.value,nodes.which.options[i].value);
     assert(nodes.source.html.includes(nodes.which.options[i].text));
     for(const kind of ["exact","other","sentence"]){
      nodes.view.value=kind;nodes.view.onchange();
      assert(!/undefined|NaN|Infinity/.test(nodes.decisions.html));
      assert.equal(nodes.decisions.html.match(/Original gap/g).length,3);
      count++;
     }
     nodes.next.onclick();
    }
    assert(nodes.next.disabled);nodes.prev.onclick();
    assert.equal(nodes.which.value,nodes.which.options[n-2].value);
    for(const node of Object.values(nodes))assert(!/undefined|NaN|Infinity/.test(node.html));
   }
  }
 }
}
console.log("Reader passed",count,"individual views.");
