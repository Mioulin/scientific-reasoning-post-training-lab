// Offline smoke test. Exercise the same JavaScript as the reader without a network connection.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const html = fs.readFileSync(process.argv[2], "utf8");
assert(!/[\u0400-\u04FF]/.test(html));
const script = html.split("<script>")[1].split("</script>")[0];
const nodes = Object.fromEntries([...html.matchAll(/id="(.*?)"/g)].map(([,key])=>[key,{
    value:"", html:"", options:[],
    get innerHTML(){ return this.html; },
    set innerHTML(s){ if(!s)this.options=[]; this.html=s; },
    add(opt){ this.options.push(opt); }
}]));
const context = {Option:function(text,value){this.text=text;this.value=value;},
    document:{getElementById:key=>nodes[key]}};
vm.runInNewContext(script,context);
function check(){
    for (const n of Object.values(nodes)) assert(!/NaN|undefined|Infinity/.test(n.html));
}
check();
assert.equal(nodes.model.options.length,3);
assert.equal(nodes.arm.options.length,7);
assert.equal(nodes.which.options.length,192);
assert.equal(nodes.gridSelect.options.length,96);
assert(nodes.stats.html.includes("23.3%"));
assert(nodes.overview.html.includes("88.0%"));
let fits=0, main=0, grids=0;
for(const model of nodes.model.options){
    nodes.model.value=model.value;
    for (const arm of nodes.arm.options){
        nodes.arm.value=arm.value;
        nodes.arm.onchange();
        assert.equal(nodes.all.html.match(/<tr/g).length,9);
        assert.equal(nodes.preserve.html.match(/<tr/g).length,5);
        for(const fit of nodes.fit.options){
            nodes.fit.value=fit.value;
            fits++;
            nodes.view.value="exact";
            nodes.which.value="0";
            nodes.fit.onchange();
            assert(nodes.previous.disabled);
            for(let j=0;j<192;j++){
                assert.equal(+nodes.which.value,j);
                assert.equal(nodes.examples.html.match(/Correct answer/g).length,4);
                assert(nodes.examples.html.includes(nodes.which.options[j].text.split(" · ")[1].split(" / ")[0]));
                main++;
                if(j<96){
                    nodes.gridSelect.value=""+j;
                    nodes.gridSelect.onchange();
                    assert.equal(nodes.gridCases.html.match(/Candidates/g).length,4);
                    grids++;
                }
                nodes.next.onclick();
            }
            assert(nodes.next.disabled);
            for (const view of ["shift","relevant","direction"]){
                nodes.view.value=view;
                nodes.view.onchange();
                assert.equal(nodes.examples.html.match(/Correct answer/g).length,view==="direction"?2:4);
                check();
            }
            nodes.previous.onclick();
            assert.equal(nodes.which.value,"190");
        }
    }
}
assert.equal(fits,141);
console.log("Reader verified.",fits,"intervention settings,",main,"main blocks and",grids,"arithmetic grids.");
