"""Local, turn-based browser client. One game per server."""

from base64 import b64encode
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from urllib.parse import parse_qs, urlsplit

from .agents import load
from .baselines import BOTS
from .env import ROLES, Pursuit
from .evaluation import move, sampling_rng
from .viz import draw

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Pursuit · Field lab</title>
<style>
*{box-sizing:border-box}body{background:#080f1b;color:#e4edf8;font:16px/1.6 system-ui;margin:0}
main{max-width:930px;margin:7vh auto;padding:24px;display:grid;grid-template-columns:1.4fr 1fr;gap:40px;align-items:center}
img{width:100%;border:1px solid #2d4259;border-radius:18px}
h1{line-height:1.1;font-size:38px;margin:12px 0}small{color:#54e5c1;letter-spacing:3px;font-weight:700}
p{color:#a4b7ce}button,select{padding:10px 16px;background:#21344e;color:white;border:1px solid #365272;border-radius:9px;cursor:pointer;font:inherit}
button:hover{background:#365272}label{display:inline-block;margin:4px 12px 4px 0}input{accent-color:#54e5c1}
nav{display:flex;gap:6px;flex-wrap:wrap;margin:16px 0}b{color:#ff7868}strong{color:#54e5c1}
@media(max-width:720px){main{grid-template-columns:1fr;margin:0;gap:12px}h1{font-size:26px}}
</style><main><img id="board" alt="Live pursuit grid"><section>
<small>FIELD LAB &nbsp; / &nbsp; 02</small><h1>Play as HUMAN</h1>
<p><b>T</b> catches <strong>J</strong>. Collect every gold wedge as <strong>J</strong> or survive the clock. Pink traps and bronze doors cost one turn. Only <strong>J</strong> can travel from A to B.</p>
<nav id="keys"></nav>
<label><input type=checkbox value=t checked>Trails</label>
<label><input type=checkbox value=p>Agent route</label>
<div id="policy"><label><input type=checkbox value=h>Values</label>
<label><input type=checkbox value=a>Policy</label></div>
<p>Move with the arrow keys. Use the space bar to wait when enabled.</p>
<button onclick="send('reset')">New map ↻</button> <button onclick="send('retry')">Retry</button>
<nav><button id="auto">Watch vs</button><select aria-label="Spectator opponent" id="rival">OPTIONS</select></nav>
</section></main><script>
const keys=KEYS;
let busy=false,timer;
const auto=document.getElementById('auto');
function pause(){
 clearInterval(timer);timer=null;auto.textContent="Watch vs";
}
auto.onclick=()=>{
 if(timer){pause();return}
 auto.textContent="Pause";
 timer=setInterval(()=>send('auto'),320);
};
async function send(action=''){
 if(action!==''&&action!=='auto')pause();
 if(busy)return; busy=true;
 const layers=Array.from(document.querySelectorAll('input:checked'),el=>el.value).join('');
 try{const response=await fetch('/turn?action='+action+'&layers='+layers+'&rival='+document.getElementById('rival').value,{method:'POST'});
 if(response.headers.get('X-Result'))pause();
 document.getElementById('board').src='data:image/png;base64,'+await response.text()}finally{busy=false}
}
keys.forEach((key,i)=>{const b=document.createElement('button');b.textContent=key;b.onclick=()=>send(i);document.getElementById('keys').append(b)});
document.querySelectorAll('input').forEach(el=>el.onchange=()=>send());
document.onkeydown=e=>{const k=['ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].indexOf(e.key);
if(k>=0||e.key===' '){e.preventDefault();if(!e.repeat)send(k<0?keys.indexOf('Wait'):k)}};
send('retry')
</script></html>"""


def serve(args):
    i = ROLES.index(args.role)
    agent = load(args.checkpoint, args.role) if args.checkpoint else None
    env = Pursuit(agent.cfg["active_world"] if agent else {}, opponent=None)
    seed = args.seed
    rng = sampling_rng(seed, agent, args.sample)
    obs, _ = env.reset(seed=seed)
    keys = (
        ["↑", "↓", "←", "→"]
        + (["↖", "↗", "↙", "↘"] if env.cfg.diagonal else [])
        + (["Wait"] if env.cfg.stay else [])
    )
    page = PAGE.replace("KEYS", repr(keys)).replace("HUMAN", ROLES[1 - i].title())
    page = page.replace(
        "OPTIONS",
        "".join(f'<option value="{bot}">{bot.title()}</option>' for bot in BOTS),
    )
    if not agent:
        page = page.replace('id="policy"', "hidden")

    class Handler(BaseHTTPRequestHandler):
        def respond(self, data, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Result", env.reason)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/":
                return self.send_error(404)
            self.respond(page.encode(), "text/html; charset=utf-8")

        def do_POST(self):
            nonlocal seed, obs, rng
            url = urlsplit(self.path)
            if url.path != "/turn":
                return self.send_error(404)
            query = parse_qs(url.query)
            action = query.get("action", [""])[0]
            if action in ("reset", "retry"):
                seed += int(action == "reset")
                obs, _ = env.reset(seed=seed)
                rng = sampling_rng(seed, agent, args.sample)
            elif not env.reason and (
                action == "auto" or action in map(str, range(len(keys)))
            ):
                rival = query.get("rival", ["random"])[0]
                if rival not in BOTS:
                    return self.send_error(400)
                actions = [0, 0]
                actions[1 - i] = (
                    move(env, obs, 1 - i, rival) if action == "auto" else int(action)
                )
                actions[i] = move(env, obs, i, agent or args.bot, rng)
                obs, *_ = env.step(actions)
            buf = BytesIO()
            draw(env, query.get("layers", [""])[0], agent, i).save(buf, "PNG")
            self.respond(b64encode(buf.getvalue()), "text/plain")

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Open http://127.0.0.1:{args.port} • Ctrl+C to stop", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
