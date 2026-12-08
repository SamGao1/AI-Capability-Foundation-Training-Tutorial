"""Run the local course with python -m src.tutorial."""
import json
import re
from pathlib import Path
from wsgiref.simple_server import make_server

from .hardware import snapshot

ROOT = Path(__file__).resolve().parent
ASSETS = {"index.html": "text/html", "style.css": "text/css", "app.js": "text/javascript",
          "xor.js": "text/javascript"}


def application(environ, start_response):
    path = environ["PATH_INFO"]
    status = "200 OK"
    if path == "/tutorial/hardware":
        data = json.dumps(snapshot()).encode()
        mime = "application/json"
    elif path == "/tutorial/chapters":
        chapters = []
        for folder in ROOT.parent.iterdir():
            match = re.fullmatch(r"ch(\d+)(?:_[\w-]+)?", folder.name)
            if folder.is_dir() and match:
                chapters.append({"id": folder.name, "number": int(match[1])})
        data = json.dumps(sorted(chapters, key=lambda item: (item["number"], item["id"]))).encode()
        mime = "application/json"
    else:
        name = "index.html" if path in ("/", "/tutorial", "/tutorial/") else path.removeprefix("/tutorial/")
        if name in ASSETS and (path.startswith("/tutorial/") or name == "index.html"):
            folder = ROOT.parent / "ch1_neural_network" if name == "xor.js" else ROOT
            data = (folder / name).read_bytes()
            mime = ASSETS[name]
        else:
            data, mime, status = b"Not found", "text/plain", "404 Not Found"
    start_response(status, [("Content-Type", mime + "; charset=utf-8"), ("Content-Length", str(len(data)))])
    return [data]


if __name__ == "__main__":
    with make_server("127.0.0.1", 8080, application) as server:
        print("http://127.0.0.1:8080/tutorial", flush=True)
        server.serve_forever()

