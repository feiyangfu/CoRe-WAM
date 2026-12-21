import json
from pathlib import Path

from corewam.rpc.websocket_client_policy import WebsocketClientPolicy


def connect(args):
    if args.episodes < 1:
        raise ValueError("Expected at least one episode.")
    return WebsocketClientPolicy(args.host, args.port)


def options(parser, default_dir):
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=29536)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs") / default_dir)
    return parser.parse_args()


def record(path, successes, total):
    path.parent.mkdir(parents=True, exist_ok=True)
    result = {"succ_num": successes, "total_num": total, "succ_rate": successes / total}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result) + "\n")
    tmp.replace(path)
    print(f"{path}: {successes}/{total} ({successes / total:.2%})", flush=True)
