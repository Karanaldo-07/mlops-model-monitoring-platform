import json
import time
from urllib.request import Request, urlopen


def exercise():
    def fetch(route, body=None):
        req = Request(
            "http://127.0.0.1:8000/" + route,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=15) as res:
            return json.load(res)

    for j in range(60):
        try:
            v = fetch("health")["version"]
            break
        except OSError:
            if j == 59:
                raise
            time.sleep(3)
    payload = {"pixels": [3] * 64}
    rows = fetch("batch", [payload, payload])
    assert len(rows) == 2 and rows[0]["version"] == v == fetch("report")["rollback"]
    assert fetch("predict", payload)["digit"] == rows[0]["digit"]
    assert fetch("monitor")["n"] > 0


if __name__ == "__main__":
    exercise()
