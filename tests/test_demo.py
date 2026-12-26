import base64
from http.server import HTTPServer
from io import BytesIO
from threading import Thread
from types import SimpleNamespace
from urllib.request import urlopen

import pytest
from PIL import Image

from pursuit import demo


def test_play_and_spectate(monkeypatch):
    # Use an ephemeral loopback port and shut down after the last request.
    class ClientTestServer(HTTPServer):
        def serve_forever(self):
            worker = Thread(target=super().serve_forever, daemon=True)
            worker.start()
            base = f"http://127.0.0.1:{self.server_port}/"

            def turn(action):
                with urlopen(
                    base + "turn?layers=tp&rival=greedy&action=" + action,
                    data=b"",
                    timeout=5,
                ) as response:
                    data = base64.b64decode(response.read())
                with Image.open(BytesIO(data)) as frame:
                    frame.verify()
                return data

            try:
                with urlopen(base, timeout=5) as response:
                    html = response.read()
                    assert b"Play as Tom" in html and b"Watch vs" in html
                with urlopen(base + "?model=q-tom", timeout=5) as response:
                    assert b"Q-learning" in response.read()
                    assert response.headers["X-Model"] == "q-tom"
                with urlopen(
                    base + "turn?model=q-tom&action=1", data=b"", timeout=5
                ) as response:
                    assert "Tom chose" in response.headers["X-Status"]
                    with Image.open(
                        BytesIO(base64.b64decode(response.read()))
                    ) as frame:
                        assert frame.width == 280
                first = turn("retry")
                assert turn("auto") != first
                assert turn("retry") == first
                assert turn("1") != first
                assert turn("reset") != first
            finally:
                self.shutdown()
                worker.join()

    monkeypatch.setattr(demo, "HTTPServer", ClientTestServer)
    demo.serve(
        SimpleNamespace(
            role="jerry", bot="bfs", checkpoint=None, port=0, seed=5, sample=False
        )
    )


def test_browser_default_without_torch(monkeypatch):
    monkeypatch.setattr(demo, "find_spec", lambda _: None)
    args = SimpleNamespace(role="tom", bot=None, checkpoint=None)
    options, key = demo.choices(args)
    assert key == "q-tom" and "ppo-tom" not in options
    args.bot = "astar"
    assert demo.choices(args)[1] == "astar"


def test_bundled_ppo_match():
    pytest.importorskip("torch")
    options, key = demo.choices(SimpleNamespace(role="tom", bot=None, checkpoint=None))
    assert key == "ppo-tom"
    game = demo.Game(key, options, 100000, True, demo.load)
    assert next(iter(game.rivals)) == "ppo-jerry"
    assert "100,000 samples" in game.page(options)
    _, role, path = options["ppo-jerry"]
    rival = demo.load(path, role)
    game.step("auto", rival)
    assert game.env.t == 1 and "Tom chose" in game.status
    first = game.env.pos
    game.reset()
    game.step("auto", rival)
    assert game.env.pos == first
