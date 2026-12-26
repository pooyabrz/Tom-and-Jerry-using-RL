import base64
from http.server import HTTPServer
from io import BytesIO
from threading import Thread
from types import SimpleNamespace
from urllib.request import urlopen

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
