import fs from "node:fs";
const data = JSON.parse(fs.readFileSync("training-data.json","utf8"));
const input=256, hidden=32, labels=[...new Set(data.map(x=>x.intent))];
let seed=20261128;
function random(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296}
const matrix=(r,c)=>Array.from({length:r},()=>Array.from({length:c},()=>((random()*2)-1)*.08));
const model={version:1,input,hidden,labels,w1:matrix(hidden,input),b1:Array(hidden).fill(0),w2:matrix(labels.length,hidden),b2:Array(labels.length).fill(0),trained:0,trainedAt:new Date().toISOString()};
const tokens=s=>(String(s).toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f]/g,"").match(/[a-z0-9äöüß]+/g)||[]).filter(w=>w.length>1);
function hash(w){let h=2166136261;for(let i=0;i<w.length;i++)h=Math.imul(h^w.charCodeAt(i),16777619);return(h>>>0)%input}
function vec(s){const x=Array(input).fill(0);for(const w of tokens(s))x[hash(w)]++;const n=Math.hypot(...x)||1;return x.map(v=>v/n)}
function fwd(x){const h=model.w1.map((r,i)=>Math.tanh(r.reduce((a,w,j)=>a+w*x[j],model.b1[i])));const z=model.w2.map((r,i)=>r.reduce((a,w,j)=>a+w*h[j],model.b2[i]));const mx=Math.max(...z),e=z.map(v=>Math.exp(v-mx)),sum=e.reduce((a,b)=>a+b,0);return{h,p:e.map(v=>v/sum)}}
function train(item){const x=vec(item.text),target=labels.indexOf(item.intent);if(target<0)return;const {h,p}=fwd(x),d=p.map((v,i)=>v-(i===target?1:0));const dh=model.b1.map((_,j)=>{let v=0;for(let k=0;k<d.length;k++)v+=d[k]*model.w2[k][j];return v*(1-h[j]*h[j])});for(let k=0;k<d.length;k++){for(let j=0;j<hidden;j++)model.w2[k][j]-=.035*d[k]*h[j];model.b2[k]-=.035*d[k]}for(let j=0;j<hidden;j++){for(let k=0;k<input;k++)model.w1[j][k]-=.035*dh[j]*x[k];model.b1[j]-=.035*dh[j]}model.trained++}
for(let epoch=0;epoch<80;epoch++)for(const item of data)train(item);
let correct=0;for(const item of data){const p=fwd(vec(item.text)).p,guess=labels[p.indexOf(Math.max(...p))];if(guess===item.intent)correct++}
fs.writeFileSync("model.json",JSON.stringify(model));
const report={trainedAt:model.trainedAt,examples:model.trained,accuracyOnTrainingData:Number((correct/data.length).toFixed(3)),note:"Training-set score only; not an independent benchmark.",model:"AI PRO small neural intent classifier v1"};
fs.writeFileSync("training-report.json",JSON.stringify(report,null,2)+"\n");
console.log(JSON.stringify(report));
