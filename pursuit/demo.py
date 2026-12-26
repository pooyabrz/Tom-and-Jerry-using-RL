"""Local, turn-based browser client. One game per server."""

from base64 import b64encode
from functools import lru_cache
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

from .agents import load
from .baselines import BOTS
from .env import ROLES, Pursuit
from .evaluation import move, sampling_rng
from .viz import draw

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Pursuit · Field lab</title>
<style>
*{box-sizing:border-box}body{background:#080f1b;color:#e4edf8;font:16px/1.6 system-ui;margin:0}
main{max-width:930px;margin:3vh auto;padding:24px;display:grid;grid-template-columns:1.4fr 1fr;gap:40px;align-items:center}
img{width:100%;border:1px solid #2d4259;border-radius:18px}
#model{width:100%;border-color:#54e5c1;margin:4px 0 6px}
#status{color:#ffcf57;font-size:14px;min-height:1.6em}
.detail{font-size:14px;color:#a4b7ce}
#auto{color:#080f1b;background:#54e5c1;font-weight:bold}
h1{line-height:1.1;font-size:38px;margin:12px 0}small{color:#54e5c1;letter-spacing:3px;font-weight:700}
p{color:#a4b7ce}button,select{padding:10px 16px;background:#21344e;color:white;border:1px solid #365272;border-radius:9px;cursor:pointer;font:inherit}
button:hover{background:#365272}label{display:inline-block;margin:4px 12px 4px 0}input{accent-color:#54e5c1}
nav{display:flex;gap:6px;flex-wrap:wrap;margin:16px 0}b{color:#ff7868}strong{color:#54e5c1}
@media(max-width:720px){main{grid-template-columns:1fr;margin:0;gap:12px}h1{font-size:26px}}
</style><main><img id="board" alt="Live pursuit grid"><section>
<label for="model"><small>COMPUTER PLAYER</small></label>
<select id="model">MODELS</select>
<div class="detail">DETAILS</div>
<div id="status" aria-live="polite">Loading board…</div>
<h1>Play as HUMAN</h1>
<nav><button id="auto">Watch vs</button><select aria-label="Spectator opponent" id="rival">OPTIONS</select></nav>
<p><b>T</b> catches <strong>J</strong>. Collect every gold wedge as <strong>J</strong> or survive the clock. Pink traps and bronze doors cost one turn. Only <strong>J</strong> can travel from A to B.</p>
<nav id="keys"></nav>
<label><input type=checkbox value=t checked>Trails</label>
<label><input type=checkbox value=p>Agent route</label>
<div id="policy"><label><input type=checkbox value=h>Values</label>
<label><input type=checkbox value=a>Policy</label></div>
<p>Move with the arrow keys. Use the space bar to wait when enabled.</p>
<button onclick="send('reset')">New map ↻</button> <button onclick="send('retry')">Retry</button>
</section></main><script>
const keys=KEYS;
let busy=false,timer,ended=false;
const model=document.getElementById('model');
const statusLine=document.getElementById('status');
model.onchange=()=>{pause(); location.search=new URLSearchParams({model:model.value})};
const auto=document.getElementById('auto');
function pause(){
 clearInterval(timer);timer=null;auto.textContent="Watch vs";
}
auto.onclick=async ()=>{
 if(timer){pause();return}
 if(ended)await send("retry");
 auto.textContent="Pause";
 timer=setInterval(()=>send('auto'),320);
};
async function send(action=''){
 if(action!==''&&action!=='auto')pause();
 if(busy)return; busy=true;
 const layers=Array.from(document.querySelectorAll('input:checked'),el=>el.value).join('');
 const params=new URLSearchParams({action,layers,model:model.value,rival:document.getElementById('rival').value});
 try{const response=await fetch('/turn?'+params,{method:'POST'});
 if(!response.ok)throw new Error("Unable to load this turn");
 ended=Boolean(response.headers.get('X-Result'));
 statusLine.textContent=response.headers.get('X-Status');
 if(ended)pause();
 document.getElementById('board').src='data:image/png;base64,'+await response.text()}catch(error){pause();statusLine.textContent=error.message}finally{busy=false}
}
keys.forEach((key,i)=>{const b=document.createElement('button');b.textContent=key;b.onclick=()=>send(i);document.getElementById('keys').append(b)});
document.querySelectorAll('input').forEach(el=>el.onchange=()=>send());
document.onkeydown=e=>{if(e.target.tagName==="SELECT")return;const k=['ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].indexOf(e.key);
if(k>=0||e.key===' '){e.preventDefault();if(!e.repeat)send(k<0?keys.indexOf('Wait'):k)}};
send('retry')
</script></html>"""


def bundled_models():
    for directory in (Path(__file__).resolve().parents[1], Path.cwd()):
        root = directory / "saved_models"
        if (root / "q/config.json").is_file() or (root / "ppo/config.json").is_file():
            return root
    return None


def choices(args):
    """Map public option IDs to trusted local files or scripted strategies."""
    options = {}
    root = bundled_models()
    if args.checkpoint:
        options["custom"] = ("Selected checkpoint", args.role, Path(args.checkpoint))
    if root and find_spec("torch") and (root / "ppo/config.json").is_file():
        for role in ROLES:
            if (root / "ppo" / role).is_file():
                options["ppo-" + role] = ("PPO", role, root / "ppo")
    if root and (root / "q/tom").is_file() and (root / "q/config.json").is_file():
        options["q-tom"] = ("Q-learning", "tom", root / "q")
    for bot in BOTS:
        options[bot] = (bot.title(), args.role, None)
    if args.checkpoint:
        default = "custom"
    elif args.bot:
        default = args.bot
    elif "ppo-" + args.role in options:
        default = "ppo-" + args.role
    elif args.role == "tom" and "q-tom" in options:
        default = "q-tom"
    else:
        default = "astar"
    return options, default


class Game:
    def __init__(self, key, options, seed, sample, policy):
        self.key = key
        self.seed = seed
        _, role, path = options[key]
        self.i = ROLES.index(role)
        self.role = role.title()
        self.agent = policy(path, role) if path else None
        self.env = Pursuit(
            self.agent.cfg["active_world"] if self.agent else {}, opponent=None
        )
        self.sample = sample
        self.rivals = {bot: bot.title() for bot in BOTS}
        other = ROLES[1 - self.i]
        opposite = "ppo-" + other
        if (
            opposite in options
            and path
            and path.resolve() == options[opposite][2].resolve()
        ):
            self.rivals = {opposite: "PPO · " + other.title(), **self.rivals}
        self.keys = (
            ["↑", "↓", "←", "→"]
            + (["↖", "↗", "↙", "↘"] if self.env.cfg.diagonal else [])
            + (["Wait"] if self.env.cfg.stay else [])
        )
        self.reset()

    def reset(self):
        self.obs, _ = self.env.reset(seed=self.seed)
        self.rng = sampling_rng(self.seed, self.agent, self.sample)
        self.rival_rng = np.random.default_rng([self.seed, 2])
        self.status = f"{self.role} ready | Map {self.seed}"

    def page(self, options):
        def option(key, label, selected=False):
            return f'<option value="{key}"{" selected" if selected else ""}>{escape(label)}</option>'

        models = "".join(
            option(k, f"{name} · {role.title()}", self.key == k)
            for k, (name, role, path) in options.items()
        )
        rivals = "".join(option(k, label) for k, label in self.rivals.items())
        page = PAGE.replace("KEYS", repr(self.keys)).replace(
            "HUMAN", ROLES[1 - self.i].title()
        )
        details = "Scripted strategy"
        if self.agent:
            cfg = self.agent.cfg
            details = (
                f"Trained RL · {cfg['algorithm'].upper()} · {cfg['steps']:,} samples"
            )
            if self.sample:
                details += " · Sampled"
        else:
            page = page.replace('id="policy"', "hidden")
        if not any(k.startswith("ppo-") for k in options) and not find_spec("torch"):
            details += " <br>Install the deep extra and restart to enable PPO."
        return (
            page.replace("MODELS", models)
            .replace("OPTIONS", rivals)
            .replace("DETAILS", details)
        )

    def step(self, action, rival):
        if action in ("reset", "retry"):
            self.seed += int(action == "reset")
            self.reset()
        elif action and not self.env.reason:
            actions = [0, 0]
            other = 1 - self.i
            if action == "auto":
                actions[other] = move(
                    self.env,
                    self.obs,
                    other,
                    rival,
                    None if isinstance(rival, str) else self.rival_rng,
                )
            else:
                actions[other] = int(action)
            actions[self.i] = move(
                self.env, self.obs, self.i, self.agent or self.key, self.rng
            )
            self.obs, *_ = self.env.step(actions)
            labels = ["up", "down", "left", "right"]
            if self.env.cfg.diagonal:
                labels += ["up-left", "up-right", "down-left", "down-right"]
            labels.append("wait")
            self.status = (
                f"{self.role} chose {labels[actions[self.i]]} | Turn {self.env.t}"
            )


def serve(args):
    options, default = choices(args)
    policy = lru_cache(maxsize=4)(load)

    @lru_cache(maxsize=2)
    def game(key):
        sample = args.sample if key == "custom" else key.startswith("ppo-")
        return Game(key, options, args.seed, sample, policy)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, data, kind, current):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Result", current.env.reason)
            self.send_header("X-Status", current.status)
            self.send_header("X-Model", current.key)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path != "/":
                return self.send_error(404)
            key = parse_qs(url.query).get("model", [default])[0]
            if key not in options:
                return self.send_error(400)
            current = game(key)
            self.respond(
                current.page(options).encode(), "text/html; charset=utf-8", current
            )

        def do_POST(self):
            url = urlsplit(self.path)
            if url.path != "/turn":
                return self.send_error(404)
            query = parse_qs(url.query)
            key = query.get("model", [default])[0]
            if key not in options:
                return self.send_error(400)
            current = game(key)
            action = query.get("action", [""])[0]
            rival = query.get("rival", ["random"])[0]
            if rival not in current.rivals or action not in (
                "",
                "auto",
                "reset",
                "retry",
                *map(str, range(len(current.keys))),
            ):
                return self.send_error(400)
            if action == "auto" and rival not in BOTS:
                _, role, path = options[rival]
                rival = policy(path, role)
            current.step(action, rival)
            buf = BytesIO()
            draw(
                current.env, query.get("layers", [""])[0], current.agent, current.i
            ).save(buf, "PNG")
            self.respond(b64encode(buf.getvalue()), "text/plain", current)

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(
            f"Open http://127.0.0.1:{server.server_port} • Ctrl+C to stop", flush=True
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
