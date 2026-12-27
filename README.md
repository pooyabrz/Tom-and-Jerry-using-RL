# Pursuit RL

A two-player Gymnasium grid benchmark with a turn-based browser lab. Tom (T) tries to intercept Jerry (J). Jerry can win by collecting all the cheese or surviving the clock.

[Open the GitHub Pages demo](https://pooyabrz.github.io/Tom-and-Jerry-using-RL/)

Select **Watch vs** to watch the trained PPO agents or use the arrow keys to take over. The static demo runs both PPO networks and the Q table in your browser, with 100 pre-generated maps per board size. Map IDs match the Python environment seeds. The browser uses its own deterministic sampler, so sampled action sequences can differ from Python.

![Q-learning replay on a 4 by 4 grid](docs/example/replay.gif)

[Example results](docs/example/results.json) · [Elo curve](docs/example/elo.png) · [Policy comparison](docs/example/comparison.png)

The 40,000-sample Q preset won 85 of 100 games against Random and none against minimax on seeds 100000–100099. Two CPU runs produced identical tables. The win rate varied across checkpoints. This is a small-board benchmark, and these numbers do not establish generalization to larger worlds.

The 100,000-sample PPO curriculum ended on 7×7 procedural boards with a two-tile vision radius and three stacked frames. On 20 held-out seeds against Random, [greedy play](docs/example/ppo-greedy.json) won 8 games and stalled in 5. [Seeded sampling](docs/example/ppo-sampled.json) won 11 and stalled in 0. Sampled PPO won only 1 of 20 against minimax. This is one run per setting.

## Play a pretrained model

From the repository root in a Python 3.12 virtual environment, install the deep learning dependencies and start a game against the trained PPO pursuer.

```sh
python -m pip install -e ".[deep]"
python -m pursuit play
```

Open [the local demo](http://127.0.0.1:8765). **Computer player** defaults to **PPO · Tom** when PyTorch is installed. Click **Watch vs** to see the two trained PPO agents play each other. Choose **PPO · Jerry** or **Q-learning · Tom** from the same menu to switch policies. Each selection starts a fresh game on the model's board. The panel shows the training sample count and the last action chosen. **Values** and **Policy** display the active model's predictions.

With only the base dependencies, the demo starts with Q-learning Tom. Install the deep extra and restart the server to enable PPO. If the menu is missing after an update, stop the old server and restart it from the repository root.

To evaluate the bundled models without starting the browser, run either command below.

```sh
python -m pursuit eval --checkpoint saved_models/ppo --sample --episodes 20 --out runs/ppo-eval
python -m pursuit eval --checkpoint saved_models/q --episodes 100 --out runs/q-eval
```

| Directory | Included files | Training |
| --- | --- | --- |
| [saved_models/ppo](saved_models/ppo) | `tom` and `jerry` PyTorch weights with `config.json`, plus Tom's `policy.pt` TorchScript export and `policy.json` | 100,000 environment transitions across three stages |
| [saved_models/q](saved_models/q) | Tom's JSON table in `tom` with `config.json` | 40,000 environment transitions |

The Q table only requires the base installation (`python -m pip install -e .`). To play the TorchScript export, use `--checkpoint saved_models/ppo/policy.pt`. Keep each model with its configuration. These files support inference. Training writes logs and intermediate checkpoints to the ignored `runs/` directory.

## First experiment

From the repository root in a Python 3.10+ virtual environment, run the scripted gauntlet with one command.

```sh
python -m pip install -e . && python -m pursuit eval --episodes 5
```

This plays A* against six opponents and writes a replay GIF and JSON report under `runs/eval`. To play as Jerry against the same agent, run `python -m pursuit play --bot astar` and open [the local demo](http://127.0.0.1:8765). Use `--role jerry` to play as Tom. The role argument always selects the computer player. The server binds to loopback, shares one game across tabs and stops with Ctrl+C.

## Train and inspect a policy

```sh
python -m pursuit train configs/q.json runs/table
python -m pursuit eval --checkpoint runs/table --out runs/report --episodes 20 --curve --play
```

Choose a fresh directory for each training run. The Q preset trains on a clear 4×4 grid against Random. Change `algorithm` to `sarsa` for on-policy temporal difference updates. Tables use the entire observation as a key, so larger procedural worlds are better suited to neural policies.

Install the optional deep learning extra for Double Dueling DQN, clipped PPO with generalized advantage estimation, or categorical SAC with twin critics and a fixed entropy coefficient. The presets use CPU. To use an available GPU, set `device` to `cuda` in the training JSON.

```sh
python -m pip install -e ".[deep]"
python -m pursuit train configs/dqn.json runs/dqn
python -m pursuit train configs/ppo.json runs/league
tensorboard --logdir runs
```

To try SAC, use `"algorithm": "sac"` in the DQN preset. Tune `alpha` (entropy weight) and `tau` (target update rate). TensorBoard is opt-in via `tensorboard`. Each run writes `metrics.jsonl` with episode outcomes, returns, lengths and cumulative samples per second. Its root and `step-*` subdirectories hold resolved configs and role weights for inference. Optimizer state and replay memory are not saved.

### Curriculum and self-play

- Stage `world` overrides the base world. The learner zero-pads observations to the largest channel, height and width across stages. Keep the same action set throughout.
- Each stage runs for `steps` environment transitions rounded up to a vector step. Set `win_rate` and `window` (default 100 episodes) for early progression. Exploration decays within each stage. `snapshot` and PPO `horizon` count vector steps.
- Set `opponent` to `random`, `greedy`, `bfs`, `astar`, `threat` or `minimax`. Scripted policies have full map access. Threat-aware A* charges for traps, doors and proximity to the pursuer when escaping. Minimax searches two simultaneous turns with alpha-beta pruning.
- `self` updates both roles against their latest policies. `pfsp` splits workers by learner role, freezes a historical opponent per episode and samples from the latest `pool` snapshots with weight `0.01 + (1 - smoothed_win_rate)^2`. It requires at least two workers. Self-play logs the configured focal role. PFSP logs each worker's learner.
- `async` enables Gymnasium subprocess workers. Worker seeds start at `seed + stage_index * workers + worker_index` and subsequent resets advance each worker's generator. Use matching versions, device, config and seed for repeat runs. Timings vary.

### Evaluation and export

```sh
python -m pursuit eval --checkpoint runs/league --prior runs/league/step-000010000 --episodes 20 --out runs/league-report --curve --target 1100
python -m pursuit play --checkpoint runs/league-report/policy.pt
```

Use a prior containing the opposite role with compatible actions and observation dimensions. Neural evaluations write a TorchScript `policy.pt` and adjacent `policy.json`. Keep the pair together and load only trusted files. Python 3.12 is recommended for TorchScript. PyTorch 2.16 on Python 3.14 warns that scripting and loading are unsupported. A compatibility fallback uses the internal JIT imports on versions lacking the public entry points. The module maps a batch of padded channel-first observations to action scores. The bundled PPO choices in the browser sample actions. Explicit `--checkpoint` paths and the evaluator default to greedy actions. Pass `--sample` to either command to sample the focal PPO or SAC policy. This uses a separate seed stream and leaves opponents unchanged. Compare both settings because argmax can turn a stochastic policy into a stationary one.

- `results.json` records the common seed range (default start 100000), player win rate, capture and completion rates, cheese fraction, timeout rate, mean length, unique tiles and visitation entropy in bits. A stall means at least eight turns with at least 75% of positions on one tile. Active wins exclude stalls and timeouts.
- Gauntlet Elo starts each participant at 1000 with K=24 and updates both sides in listed opponent order. Ratings depend on role and schedule. Compare runs with identical settings. The reported gap compares Random win rate on the final stage's first map per worker with evaluation seeds. This small sample is a diagnostic.
- `--curve` evaluates each snapshot on the final world with the same seeds against Random anchored at 1000. Each point starts at 1000. `elo.png` shows this progression and `samples_to_target` records the first qualifying snapshot. `comparison.png` compares the earliest and final policies. `replay.gif` shows the first Random match.
- Use **Watch vs** for an automated match against a selected bot. A manual move resumes human control. In the browser toggle trails, the agent's BFS route, values and greedy arrows. Green indicates positive values, red negative, scaled per board. Values use max Q or the actor-critic value estimate. Each cell is probed by placing the agent there with repeated initial frames. These probes can include unreachable states. The human sees the entire board even when the agent has local vision.

## Environment contract

```python
from pursuit.env import Pursuit

env = Pursuit({"radius": 2, "stack": 3}, opponent=None, render_mode="rgb_array")
obs, info = env.reset(seed=7)
obs, reward, terminated, truncated, info = env.step([0, 3])
frame = env.render()
env.close()
```

Omit `opponent=None` for single-agent play against Random. Joint observations and actions follow Tom, Jerry order. Gym returns the focal scalar reward and `info["rewards"]` contains both. Info also includes reason, steps, cheese count, traps and path lengths. Without a reward profile the environment uses sparse outcomes. [Reward settings](configs/rewards.json) add signed Euclidean distance changes, time, idle, immediate backtrack, trap and pickup terms.

- Actions are up, down, left, right, optional diagonals (NW, NE, SW, SE), then optional stay. Diagonals check the destination only. Moves resolve simultaneously. Sharing a destination or swapping cells captures Jerry, taking precedence over cheese and timeout. Timeout is a truncation and ends the training return.
- Generated walls preserve four-way connectivity. The one-way A→B entrance cannot disconnect the remaining floor. Traps and breakable doors disappear on entry and cost one subsequent turn. `tom_period` slows the pursuer. See [World](pursuit/env.py) for all settings.
- Each binary frame contains walls, Tom, Jerry, cheese, traps, entrance, exit, doors, Tom immobilized and Jerry immobilized. A radius crops to a centered square with wall padding. Stacked frames run oldest to newest. Joint mode adds a leading role axis.

## Tests and legacy scripts

```sh
python -m pip install -e ".[test,deep]"
python -m pytest -q tests
```

The [original prototype](LEGACY.md), root scripts, `requirements.txt`, YAML and saved models remain separate. Use a separate legacy environment for them. The new observation format is incompatible with legacy Q tables.


## GitHub Pages

The static site lives in `docs/` and uses relative asset URLs. Under **Settings → Pages**, choose **Deploy from a branch**, select **main** and **/docs**, then save. Subsequent pushes publish the checked-in files. Only the static site, browser models and example reports are served.

To preview locally, run `python -m http.server 8000 --bind 127.0.0.1 --directory docs` and open [localhost](http://127.0.0.1:8000/). After changing the bundled checkpoints, install the deep extra and run `python -m pursuit.export_pages` to refresh `docs/models/`. With Chrome or Chromium installed, `python -m pytest -q tests/test_pages.py` compares the JavaScript policies and gameplay against the Python implementation.
