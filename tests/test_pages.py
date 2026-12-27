"""Exercise the static demo under a project URL with real Python policy outputs."""

import json
import shutil
import subprocess
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import numpy as np
import pytest

from pursuit.agents import load
from pursuit.baselines import BOTS, act
from pursuit.env import Pursuit
from pursuit.training import pad

ROOT = Path(__file__).resolve().parents[1]


def reference_cases():
    rng = np.random.default_rng(128)
    cases = []
    for family in ("ppo", "q"):
        agents = [
            load(ROOT / "saved_models" / family, role)
            for role in (("tom", "jerry") if family == "ppo" else ("tom",))
        ]
        env = Pursuit(agents[0].cfg["active_world"], opponent=None)
        for seed in range(100000, 100010):
            obs, _ = env.reset(seed=seed)
            expected_bots = {
                bot: [act(env, i, bot) for i in (0, 1)]
                for bot in BOTS
                if bot != "random"
            }
            turns = []
            for _ in range(12):
                vectors = []
                for i, agent in enumerate(agents):
                    batch = pad(obs[i : i + 1], agent.cfg["shape"])
                    scores = agent.values(batch)[0]
                    value = agent.critic(batch)[0] if family == "ppo" else max(scores)
                    vectors.append([*scores.tolist(), float(value)])
                actions = rng.integers(5, size=2)
                obs, *_ = env.step(actions)
                turns.append(
                    [
                        vectors,
                        actions.tolist(),
                        [y * env.cfg.width + x for y, x in env.pos],
                        env.reason,
                    ]
                )
                if env.reason:
                    break
            cases.append([family, seed - 100000, expected_bots, turns])
    return cases


def test_static_demo(tmp_path):
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if not chrome:
        pytest.skip("Chrome or Chromium required")
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    site = tmp_path / "Tom-and-Jerry-using-RL"
    shutil.copytree(ROOT / "docs", site)
    (site / "cases.json").write_text(json.dumps(reference_cases()))
    (
        site / "test.html"
    ).write_text("""<!doctype html><iframe src="./"></iframe><script type=module>
import {create, predict, step, scripted} from "./engine.js";
function check(condition, message) { if (!condition) throw new Error(message); }
try {
 const data=await (await fetch("models/boards.json")).json();
 const weights={};
 for(const role of ["tom","jerry","q"]) weights[role]=new Float32Array(await (await fetch("models/"+role+".bin")).arrayBuffer());
 const cases=await (await fetch("cases.json")).json();
 for(const [family,index,expectedBots,turns] of cases) {
   const g=create(data[family].maps[index],family==="ppo"?7:4);
   for(const [name,choices] of Object.entries(expectedBots)) {
     choices.forEach((expected,i)=>check(scripted(g,i,name)===expected,"bot "+name+" "+family+" "+index+" "+i));
   }
   for(const [vectors,actions,pos,result] of turns) {
     vectors.forEach((expected,i)=>{
       const {scores,value}=predict(g,i,weights[family==="q"?"q":i?"jerry":"tom"]);
       check([...scores,value].every((v,k)=>Math.abs(v-expected[k])<0.00002),"prediction "+family+" "+index+" "+g.turn);
     });
     step(g,actions);
     check(g.pos.join()===pos.join() && g.result===result,"world mismatch");
   }
 }
 const page=document.querySelector("iframe").contentDocument;
 const el=id=>page.getElementById(id);
 for(let i=0;i<100 && (!el("settings")||el("settings").disabled);i++) await new Promise(r=>setTimeout(r,50));
 check(el("model").value==="tom" && !el("settings").disabled,"initial load");
 el("watch").click();
 await new Promise(r=>setTimeout(r,500));
 check(el("turn").textContent==="TURN 1 / 80","watch");
 el("watch").click();
 for(const key of ["jerry","q","tom"]) {
   el("model").value=key;
   el("model").dispatchEvent(new Event("change"));
   el("values").click(); el("policy").click();
   page.body.dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowLeft",bubbles:true}));
   check(el("turn").textContent.startsWith("TURN 1 /"),"keyboard "+key);
   el("next").click(); el("retry").click();
   check(el("turn").textContent.startsWith("TURN 0 /"),"reset "+key);
 }
 document.body.textContent="PASSED";
} catch(error){ document.body.textContent="FAILED "+error.stack; }
</script>""")
    with ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    ) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = subprocess.run(
                [
                    chrome,
                    "--headless",
                    "--disable-gpu",
                    "--no-first-run",
                    "--disable-background-networking",
                    f"--user-data-dir={tmp_path / 'profile'}",
                    "--virtual-time-budget=10000",
                    "--dump-dom",
                    f"http://127.0.0.1:{server.server_port}/{site.name}/test.html",
                ],
                capture_output=True,
                timeout=45,
                text=True,
                check=True,
            )
            assert "<body>PASSED</body>" in result.stdout, result.stdout[:600]
        finally:
            server.shutdown()
            thread.join()
