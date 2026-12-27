// The bundled presets use four cardinal moves and wait. Tiles are row-major.
export const moves = [[0,-1],[0,1],[-1,0],[1,0],[0,0]];
export const names = ["Up","Down","Left","Right","Wait"];
export const roles = ["Tom","Jerry"];

export function create(layout, size) {
  const [walls,t,j,cheese,traps,entrance,exit,doors] = layout;
  const game = {size, walls, pos:[t[0],j[0]], cheese, traps, entrance, exit, doors,
    limit:size===7 ? 80 : 24, turn:0, result:"", frozen:[false,false], history:[], trails:[[t[0]],[j[0]]]};
  remember(game);
  return game;
}

export function destination(g, tile, a, role) {
  const [dx,dy] = moves[a], n=g.size;
  const x=tile%n+dx, y=Math.floor(tile/n)+dy, target=y*n+x;
  if(x<0 || x>=n || y<0 || y>=n || g.walls.includes(target)) return tile;
  return role===1 && target===g.entrance[0] ? g.exit[0] : target;
}

export function step(g, actions, record=true) {
  if(g.result) return;
  const old=g.pos;
  g.pos=old.map((p,i)=>g.frozen[i]?p:destination(g,p,actions[i],i));
  const [t,j]=g.pos;
  const capture=t===j || (t===old[1] && j===old[0]);
  if(!capture) g.cheese=g.cheese.filter(p=>p!==j);
  g.turn++;
  g.result=capture?"capture":!g.cheese.length?"completion":g.turn>=g.limit?"timeout":"";
  g.pos.forEach((p,i)=>{
    g.frozen[i]=g.traps.includes(p)||g.doors.includes(p);
    g.traps=g.traps.filter(q=>q!==p);
    g.doors=g.doors.filter(q=>q!==p);
    g.trails[i].push(p);
  });
  if(record)remember(g);
}

// Sparse indices of active bits in the padded [10,7,7] observation.
function frame(g,i) {
  const center=g.pos[i], cx=center%7, cy=Math.floor(center/7);
  const bits=[], channels=[g.walls,[g.pos[0]],[g.pos[1]],g.cheese,g.traps,g.entrance,g.exit,g.doors];
  const rival=g.pos[1-i];
  const visible=Math.abs(rival%7-cx)<=2 && Math.abs(Math.floor(rival/7)-cy)<=2;
  for(let y=0;y<5;y++) for(let x=0;x<5;x++) {
    const px=cx+x-2, py=cy+y-2, offset=y*7+x;
    if(px<0 || px>=7 || py<0 || py>=7) {bits.push(offset); continue;}
    channels.forEach((cells,k)=>{if(cells.includes(py*7+px))bits.push(k*49+offset)});
    for(let k=0;k<2;k++) if(g.frozen[k] && (k===i || visible)) bits.push((8+k)*49+offset);
  }
  return bits;
}

function remember(g) {
  if(g.size!==7)return;
  const pair=[frame(g,0),frame(g,1)];
  g.history.push(pair);
  if(g.history.length>3)g.history.shift();
  while(g.history.length<3)g.history.push(pair);
}

// Two ReLU layers followed by independent policy and critic heads.
export function predict(g, i, weights, probe=false) {
  if(g.size===4){
    const at=(256*g.pos[0]+16*g.pos[1]+g.cheese[0])*5;
    const scores=weights.subarray(at,at+5);
    return {scores,value:Math.max(...scores)};
  }
  const frames=probe?Array(3).fill(frame(g,i)):g.history.map(pair=>pair[i]);
  const hidden=new Float32Array(128);
  for(let r=0;r<128;r++){
    let v=weights[1470*128+r];
    for(let k=0;k<3;k++){
      const start=r*1470+k*490;
      for(const bit of frames[k])v+=weights[start+bit];
    }
    hidden[r]=Math.max(0,v);
  }
  let offset=1471*128;
  function dense(input,count){
    const out=new Float32Array(count);
    for(let r=0;r<count;r++){
      let v=weights[offset+128*count+r];
      for(let k=0;k<128;k++)v+=input[k]*weights[offset+r*128+k];
      out[r]=v;
    }
    offset+=129*count;
    return out;
  }
  const h=dense(hidden,128).map(v=>Math.max(0,v));
  return {scores:dense(h,5),value:dense(h,1)[0]};
}

export function greedy(scores){return scores.indexOf(Math.max(...scores))}
export function choose(scores,rng,sample){
  if(!sample)return greedy(scores);
  const max=Math.max(...scores), weights=scores.map(v=>Math.exp(v-max));
  let threshold=rng()*weights.reduce((a,b)=>a+b,0);
  for(let i=0;i<weights.length;i++) if((threshold-=weights[i])<0)return i;
  return 4;
}

export function route(g,i) {
  const queue=[[g.pos[i]]], visited=new Set([g.pos[i]]);
  const targets=i?g.cheese:[g.pos[1]];
  for(const path of queue){
    const p=path.at(-1);
    if(targets.includes(p))return path;
    for(let a=0;a<4;a++){
      const q=destination(g,p,a,i);
      if(!visited.has(q)){visited.add(q);queue.push([...path,q])}
    }
  }
  return [];
}

export const bots={random:"Random",greedy:"Greedy",bfs:"BFS",astar:"A*",threat:"Threat-aware A*",minimax:"Minimax"};

function distance(g,a,b) {
  const n=g.size;
  return Math.sqrt((a%n-b%n)**2+(Math.floor(a/n)-Math.floor(b/n))**2);
}

function plan(g,i,kind) {
  const targets=i?g.cheese:[g.pos[1]], start=g.pos[i];
  const queue=[{p:start,cost:0,priority:0}], cost=new Map([[start,0]]);
  while(queue.length){
    queue.sort((a,b)=>a.priority-b.priority || a.cost-b.cost || a.p-b.p);
    const node=queue.shift();
    if(node.cost>cost.get(node.p))continue;
    if(targets.includes(node.p))return node.action??0;
    for(let a=0;a<4;a++){
      const q=destination(g,node.p,a,i);
      let next=node.cost+1;
      if(kind==="threat"){
        if(g.traps.includes(q)||g.doors.includes(q))next++;
        if(i)next+=Math.max(0,3-distance(g,q,g.pos[0]))**2;
      }
      if(next>=(cost.get(q)??Infinity))continue;
      cost.set(q,next);
      // A portal may shorten Jerry's path, so bound the estimate by that detour.
      const heuristic=kind==="bfs"?0:Math.min(...targets.map(goal=>{
        const n=g.size;
        const direct=Math.max(Math.abs(q%n-goal%n),Math.abs(Math.floor(q/n)-Math.floor(goal/n)));
        return i && g.entrance.length ? Math.min(direct,(distance(g,q,g.entrance[0])+distance(g,g.exit[0],goal))/Math.SQRT2) : direct;
      }));
      queue.push({p:q,cost:next,priority:next+heuristic,action:node.action??a});
    }
  }
  return 0;
}

function minimax(g,i,depth=2,alpha=-Infinity,beta=Infinity){
  let best=-Infinity,action=0;
  for(let a=0;a<5;a++){
    let worst=Infinity;
    for(let b=0;b<5;b++){
      const child={...g,frozen:g.frozen.slice(),trails:[[],[]]};
      step(child,i?[b,a]:[a,b],false);
      const [t,j]=child.pos;
      let score;
      if(child.result==="capture")score=1000+depth;
      else if(child.result==="completion")score=-1000-depth;
      else if(child.result==="timeout")score=-500;
      else if(depth>1)score=minimax(child,i,depth-1,alpha,Math.min(beta,worst)).score*(1-2*i);
      else score=-distance(g,t,j)+Math.min(...child.cheese.map(p=>distance(g,p,j)))+10*child.cheese.length;
      worst=Math.min(worst,score*(1-2*i));
      if(worst<=alpha)break;
    }
    if(worst>best){best=worst;action=a}
    alpha=Math.max(alpha,worst);
    if(alpha>=beta)break;
  }
  return {score:best,action};
}

export function scripted(g,i,kind,rng){
  if(kind==="random")return Math.floor(rng()*5);
  if(kind==="minimax")return minimax(g,i).action;
  if(kind==="greedy"){
    const targets=i?g.cheese:[g.pos[1]];
    return greedy(moves.map((_,a)=>-Math.min(...targets.map(p=>distance(g,destination(g,g.pos[i],a,i),p)))));
  }
  return plan(g,i,kind);
}
