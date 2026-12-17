import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';
const text=await readFile(new URL('../web/reference_inputs.js',import.meta.url),'utf8');
const {syncReferenceInputs,configureReferenceInputs}=await import('data:text/javascript;base64,'+Buffer.from(text).toString('base64'));
function node(counts=[3,0,0],inputs=[]) {
  return {inputs,widgets:['image_count','video_count','audio_count'].map((name,i)=>({name,value:counts[i]})),
    comfyDynamic:{autogrow:{trailing:'wrong'}},graph:{links:new Map()},
    addInput(name,type,options){this.inputs.push({name,type,link:null,...options});},
    removeInput(i){this.inputs.splice(i,1);},computeSize(){return [200,100];},setSize(v){this.size=v;},setDirtyCanvas(){}};
}
test('all three media caps have stable order and no image/video index collision',()=>{
  const n=node([9,3,3]);configureReferenceInputs(n);
  assert.deepEqual(n.inputs.map(i=>i.name),[
    ...Array.from({length:9},(_,i)=>`images.图片${i+1}`),
    ...Array.from({length:3},(_,i)=>`videos.视频${i+1}`),
    ...Array.from({length:3},(_,i)=>`audios.音频${i+1}`)]);
  assert.deepEqual(n.comfyDynamic.autogrow,{});
  for(const w of n.widgets) w.value=0;
  syncReferenceInputs(n);assert.equal(n.inputs.length,0);
});
test('reducing sliders preserves connected high slots, metadata and target indices',()=>{
  const image={name:'images.图片9',type:'IMAGE',link:1,metadata:'original'};
  const audio={name:'audios.音频3',type:'AUDIO',link:2};
  const n=node([0,0,0],[audio,image,{name:'videos.视频3',type:'VIDEO',link:null}]);
  n.graph.links.set(1,{target_slot:1});n.graph.links.set(2,{target_slot:0});
  configureReferenceInputs(n);
  assert.deepEqual(n.widgets.map(w=>w.value),[9,0,3]);
  assert.equal(n.inputs[8],image);assert.equal(n.inputs[11],audio);
  assert.equal(n.graph.links.get(1).target_slot,8);assert.equal(n.graph.links.get(2).target_slot,11);
  assert.equal(image.metadata,'original');
  configureReferenceInputs(n);n.widgets[0].value=6;n.widgets[0].callback();
  assert.equal(n.inputs[8],image);
});
test('reload restores chosen counts and accepts older object-backed link maps',()=>{
  const n=node([6,2,2],[{name:'audios.音频2',type:'AUDIO',link:7}]);
  n.graph.links={7:{target_slot:0}};
  configureReferenceInputs(n);
  assert.equal(n.inputs.length,10);assert.equal(n.graph.links[7].target_slot,9);
  assert.deepEqual(n.widgets.map(w=>w.value),[6,2,2]);
  assert.equal(n.inputs[6].name,'videos.视频1');
});
