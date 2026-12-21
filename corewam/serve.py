import argparse
import os

import torch.distributed as dist

from .config import SUITES, make_config
from .distributed.util import init_distributed
from .policy import ACTION_STEPS, Policy
from .rpc.websocket_policy_server import WebsocketPolicyServer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base-model")
    parser.add_argument(
        "--nfe",
        choices=ACTION_STEPS,
        default="1v1a",
        help="Recurrent steps (default: 1v1a). The first chunk always uses 1v2a.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=29536)
    args = parser.parse_args()
    cfg = make_config(args.suite)
    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        parser.error("Start one server process per GPU.")
    if "LOCAL_RANK" in os.environ:
        init_distributed(1, 0, 0)
    try:
        model = Policy(cfg, args.checkpoint, args.base_model, nfe=args.nfe)
        WebsocketPolicyServer(model, host=args.host, port=args.port).serve_forever()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
