"""Inspect or drop the KV cache a weight cache daemon retains.

python -m sglang.srt.weight_cache.status --gpu-id 0 --kv-status
python -m sglang.srt.weight_cache.status --gpu-id 0 --kv-drop [--force]
"""

import argparse
import socket
import sys
from typing import Any, Dict, List, Optional

from sglang.srt.weight_cache.protocol import get_socket_path, recv_msg, send_msg

TIMEOUT_S = 30.0


def request(socket_path: str, msg: Dict[str, Any]) -> Dict[str, Any]:
    """Send one request to the daemon at ``socket_path`` and return its reply."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(TIMEOUT_S)
        sock.connect(socket_path)
        send_msg(sock, msg)
        return recv_msg(sock)


def _resolve_socket(args: argparse.Namespace) -> str:
    if args.socket:
        return args.socket
    from sglang.srt.platforms import current_platform

    return get_socket_path(current_platform.get_device_uuid(args.gpu_id))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gpu-id", type=int, default=0, help="GPU of the daemon.")
    parser.add_argument("--socket", help="Daemon socket path (overrides --gpu-id).")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--kv-status", action="store_true", help="Show retained KV.")
    action.add_argument(
        "--kv-drop", action="store_true", help="Free the retained KV cache."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="With --kv-drop: also drop while a server is attached (cuts its session).",
    )
    args = parser.parse_args(argv)
    if args.force and not args.kv_drop:
        parser.error("--force only applies to --kv-drop")

    try:
        path = _resolve_socket(args)
        reply = request(
            path,
            (
                {"type": "kv_drop", "force": args.force}
                if args.kv_drop
                else {"type": "kv_status"}
            ),
        )
    except (OSError, ConnectionError) as e:
        print(f"cannot reach the weight cache daemon: {e}", file=sys.stderr)
        return 2

    status = reply.get("status")
    if args.kv_drop:
        if status == "ok":
            print("KV cache dropped")
            return 0
        if status == "busy":
            print(
                "a server is attached to the retained KV cache; stop it or "
                "pass --force",
                file=sys.stderr,
            )
            return 1
        print(f"unexpected reply: {reply}", file=sys.stderr)
        return 2
    if status != "ok":
        print(f"unexpected reply: {reply}", file=sys.stderr)
        return 2
    if not reply["retained"]:
        print("no KV cache retained")
        return 0
    print(
        f"retained KV cache: {reply['buffers']} buffers, "
        f"{reply['bytes'] / 2**30:.2f} GiB, {reply['token_capacity']} tokens, "
        f"{reply['cached_pages']} cached pages, "
        f"server {'attached' if reply['server_attached'] else 'not attached'}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
