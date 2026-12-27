import {create, step, predict, choose, greedy, route, roles, names, bots, scripted} from "./engine.js";

const $ = id => document.getElementById(id);
const ctx = $("board").getContext("2d");
const colors = ["#ff806b","#50dfcd"];
let maps, weights, g, player, family, timer, rng, map=0;
const isBot=()=>Object.hasOwn(bots,$("model").value);

function random(seed) {
  return () => {
    seed=(Math.imul(1664525,seed)+1013904223)>>>0;
    return seed/4294967296;
  };
}

function reset() {
  pause();
  const model=$("model").value;
  player=model==="jerry"?1:0;
  family=model==="q"?"q":"ppo";
  const data=maps[family];
  map%=data.maps.length;
  g=create(data.maps[map],family==="q"?4:7);
  rng=random(100000+map);
  $("map").textContent="MAP "+(100000+map);
  $("details").textContent=data.steps.toLocaleString("en-US")+" training samples · "+(family==="q"?"Full board":"5×5 view · 3 frames");
  if(isBot())$("details").textContent="Scripted strategy · Full board";
  $("human").textContent="Play as "+roles[1-player];
  $("human").style.color=colors[1-player];
  $("goal").textContent=player ? "Catch Jerry before the last piece of cheese disappears or time runs out." : "Collect all the cheese or survive "+g.limit+" turns. Avoid Tom, even when you swap tiles.";
  $("sampling").hidden=family==="q";
  for(const key of ["policy","values"]){
    $(key).disabled=isBot();
    if(isBot())$(key).checked=false;
  }
  $("status").textContent=roles[player]+" is ready. Move or start a match.";
  render();
}

function changeModel() {
  reset();
  const options=family==="q"?[]:[new Option("PPO · "+roles[1-player],"ppo")];
  $("rival").replaceChildren(...options,...Object.entries(bots).map(([key,name])=>new Option(name,key)));
}

function policy(i,state=g,probe=false) {
  return predict(state,i,weights[family==="q"?"q":roles[i].toLowerCase()],probe);
}

function agentMove(i){
  if(i===player && isBot())return scripted(g,i,$("model").value,rng);
  return choose(policy(i).scores,rng,family==="ppo" && $("sample").checked);
}

function rivalMove(i){
  if($("rival").value==="ppo")return agentMove(i);
  return scripted(g,i,$("rival").value,rng);
}

function advance(manual) {
  if(!g || g.result)return;
  const a=[];
  a[player]=agentMove(player);
  a[1-player]=manual??rivalMove(1-player);
  step(g,a);
  const results={capture:"Tom wins · Capture",completion:"Jerry wins · All cheese collected",timeout:"Jerry wins · Time expired"};
  $("status").textContent=results[g.result]??("Tom → "+names[a[0]]+"    /    Jerry → "+names[a[1]]);
  if(g.result)pause();
  render();
}

function pause() {
  clearInterval(timer);
  timer=null;
  $("watch").textContent="▶ Watch vs";
}

function manual(a){
  pause();
  advance(a);
}

function square(x,y,r,fill,radius=12) {
  ctx.fillStyle=fill;
  ctx.beginPath();ctx.roundRect(x-r,y-r,2*r,2*r,radius);ctx.fill();
}
function dot(x,y,r,fill){
  ctx.fillStyle=fill;ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);ctx.fill();
}
function text(x,y,str,color,size){
  ctx.fillStyle=color;ctx.textAlign="center";ctx.textBaseline="middle";
  ctx.font="bold "+size+"px system-ui";ctx.fillText(str,x,y);
}

function drawTile(p) {
  if(g.walls.includes(p)){
    square(0,0,58,"#38495c");
    square(0,-4,54,"#4a5e72");
    for(let k=-1;k<=1;k++)square(k*24,-3,5,"#35465b",3);
  }
  if(g.cheese.includes(p)){
    ctx.fillStyle="#ffcc54";ctx.beginPath();
    ctx.moveTo(-34,4);ctx.lineTo(8,-32);ctx.quadraticCurveTo(29,-27,34,3);
    ctx.lineTo(34,23);ctx.lineTo(-34,23);ctx.fill();
    ctx.fillStyle="#f29b38";ctx.fillRect(-34,3,68,20);
    dot(-15,12,5,"#b75c23");dot(16,14,7,"#b75c23");dot(6,-10,6,"#d88229");
  }
  if(g.traps.includes(p))text(0,1,"×","#ff86be",82);
  if(g.doors.includes(p)){
    square(0,0,33,"#d39a65",6);square(0,0,26,"#664532",4);dot(12,0,5,"#ffd79e");
  }
  if(g.entrance.includes(p)||g.exit.includes(p)){
    dot(0,0,37,"#b4a2ff");dot(0,0,31,"#241e41");
    text(0,2,g.entrance.includes(p)?"A":"B","#e3d9ff",35);
  }
}

function render(){
  const n=g.size;
  $("turn").textContent="TURN "+g.turn+" / "+g.limit;
  const total=n===7?2:1;
  $("count").textContent="CHEESE "+(total-g.cheese.length)+" / "+total;
  ctx.setTransform(7/n,0,0,7/n,0,0);
  ctx.clearRect(0,0,n*140,n*140);
  const center=p=>[p%n*140+70,Math.floor(p/n)*140+70];
  const field=new Map();
  if(!g.result && ($("values").checked||$("policy").checked)){
    for(let p=0;p<n*n;p++){
      if(g.walls.includes(p))continue;
      const pos=g.pos.slice();pos[player]=p;
      field.set(p,policy(player,{...g,pos},true));
    }
  }
  const scale=Math.max(.00001,...Array.from(field.values(),v=>Math.abs(v.value)));
  for(let p=0;p<n*n;p++){
    ctx.save();ctx.translate(...center(p));
    square(0,0,65,"#202e3e",14);
    if(field.has(p)&&$("values").checked){
      const v=field.get(p).value/scale;
      ctx.globalAlpha=Math.abs(v)*.68;
      square(0,0,65,v>0?"#26b782":"#eb5856",14);ctx.globalAlpha=1;
    }
    drawTile(p);
    if(field.has(p)&&$("policy").checked){
      text(43,-43,["↑","↓","←","→","•"][greedy(field.get(p).scores)],"#ecf7ff",30);
    }
    ctx.restore();
  }
  if($("route").checked&&!g.result){
    ctx.beginPath();
    for(const p of route(g,player))ctx.lineTo(...center(p));
    ctx.strokeStyle="#d2e0ed";ctx.lineWidth=4;ctx.setLineDash([10,12]);ctx.stroke();ctx.setLineDash([]);
  }
  g.pos.forEach((p,i)=>{
    if($("trails").checked)g.trails[i].slice(-9,-1).forEach((q,k)=>dot(...center(q),4+k,colors[i]));
    const [x,y]=center(p);
    const dx=g.pos[0]===g.pos[1]?i*42-21:0;
    if(g.frozen[i])dot(x+dx,y,47,"white");
    dot(x+dx,y+5,41,"#0c1521");dot(x+dx,y,41,colors[i]);
    text(x+dx,y+2,roles[i][0],"#122032",48);
  });
}

async function asset(path,bytes){
  const response=await fetch("./models/"+path);
  if(!response.ok)throw new Error(path);
  if(!bytes)return response.json();
  const data=await response.arrayBuffer();
  if(data.byteLength!==bytes)throw new Error(path);
  return new Float32Array(data);
}
async function start(){
  const [boards,tom,jerry,q]=await Promise.all([asset("boards.json"),asset("tom.bin",822296),asset("jerry.bin",822296),asset("q.bin",81920)]);
  maps=boards;weights={tom,jerry,q};
  const group=document.createElement("optgroup");
  group.label="Scripted opponents";
  for(const [key,title] of Object.entries(bots))group.append(new Option(title+" · Tom",key));
  $("model").append(group);
  changeModel();
  $("settings").disabled=false;
  $("model").onchange=changeModel;
  $("retry").onclick=reset;
  $("next").onclick=()=>{map++;reset()};
  $("watch").onclick=()=>{
    if(timer)return pause();
    if(g.result)reset();
    $("watch").textContent="Ⅱ Pause";
    timer=setInterval(()=>advance(),360);
  };
  for(const b of document.querySelectorAll("[data-a]"))b.onclick=()=>manual(+b.dataset.a);
  for(const id of ["route","trails","policy","values"])$(id).onchange=render;
  document.addEventListener("keydown",e=>{
    if(e.target.matches("select,input") || (e.target.matches("button")&&e.key===" "))return;
    const a=["ArrowUp","ArrowDown","ArrowLeft","ArrowRight"," "].indexOf(e.key);
    if(a>=0){e.preventDefault();if(!e.repeat)manual(a)}
  });
}
start().catch(error=>{
  $("status").textContent="Model load failed. Refresh to retry.";
  console.error(error);
});
