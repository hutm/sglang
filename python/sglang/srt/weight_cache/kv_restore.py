# SPDX-License-Identifier: Apache-2.0
"""KV restore: the weight cache daemon keeps an engine's KV cache alive.

Opt-in with ``--weight-cache-kv-restore`` (client mode) on engines that load
weights from a weight cache daemon. The engine allocates its KV buffers as
exportable CUDA VMM memory and hands the daemon their POSIX fds; holding an fd keeps the
memory alive after the engine exits. The engine also streams a page-level
directory of its radix cache. A later engine with the same weights and KV
layout maps the same buffers and adopts the directory into its radix cache,
so it starts with the previous engine's prefix cache instead of a cold one.

Session protocol on one persistent connection (the open connection is the
writer lease; only one engine writes to a pool at a time):

    engine -> {"type": "kv_attach", "key": {...}}
    writer: daemon -> {"status": "restore", <handover>} + one fd per buffer, or
                      {"status": "fresh"} / {"status": "busy"}
    fresh:  engine -> {"type": "kv_deposit", "desc": desc} + fd   (per buffer)
            engine -> {"type": "kv_layout_done", "count": n, "token_capacity": t}
    writer: engine -> {"type": "kv_commit", "pages": [...]}
            engine -> {"type": "kv_evict", "page_ids": [...]}
            engine -> {"type": "kv_clear"}
            engine -> {"type": "kv_live", "add": [...], "remove": [...], "reset": b}

<handover> is {"buffers", "token_capacity", "directory", "live",
"writer_gone_s"}: the committed directory, the pages the previous writers
allocated but did not commit, and how long ago the last one disconnected.

A writer's GPU work can outlive its connection: the socket closes early in
exit() while its kernels may still store into the pool. So a restarted writer
adopts only committed pages and quarantines the rest: it claims the pages the
previous writers had allocated (``live``) out of its allocator until a grace
period after the last disconnect.
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import msgspec
import torch

from sglang.srt.weight_cache.protocol import recv_msg, send_msg
from sglang.srt.weight_cache.transport import recv_fds, send_fds

logger = logging.getLogger(__name__)

KV_RESTORE_VERSION = 1
NO_PARENT_PAGE = -1

# (shape, dtype name, nbytes)
BufferDesc = Tuple[Tuple[int, ...], str, int]
# (page_id, parent_page_id, token_ids, extra_key, cache_salt)
PageEntry = Tuple[int, int, Tuple[int, ...], Optional[str], Optional[str]]


def buffer_desc(shape, dtype: torch.dtype, nbytes: int) -> BufferDesc:
    return (tuple(int(s) for s in shape), str(dtype).replace("torch.", ""), nbytes)


# ===== Daemon side =====


class _Session:
    """One engine connection; ``live`` is what it allocated and not freed."""

    def __init__(self, conn: socket.socket):
        self.conn = conn
        self.live: Set[int] = set()
        # Predecessors' pages this writer took over in quarantine; passed on
        # if it dies before they were surely released.
        self.inherited: Set[int] = set()


class _KvPool(msgspec.Struct):
    key: Dict[str, Any]
    fds: List[int] = []
    descs: List[BufferDesc] = []
    complete: bool = False
    token_capacity: int = 0
    directory: Dict[int, PageEntry] = {}
    writer: Optional[_Session] = None
    # The last writer that disconnected: its live pages and when (monotonic).
    last_writer_live: Set[int] = set()
    last_writer_eof: Optional[float] = None


class KvRestoreStore:
    """The daemon's KV pool: buffer fds, page directory and the writer lease.

    Holds plain fds only; the daemon makes no CUDA calls for KV.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._pool: Optional[_KvPool] = None

    def serve_session(self, conn: socket.socket, attach: Dict[str, Any]) -> None:
        """Run one engine's session until it disconnects. Owns ``conn``."""
        session = _Session(conn)
        try:
            pool = self._attach(session, attach["key"])
            if pool is not None:
                self._session_loop(session, pool)
        except (ConnectionError, OSError) as e:
            logger.info(f"[KvRestore] session ended: {e}")
        finally:
            conn.close()

    def _attach(self, session: _Session, key: Dict[str, Any]) -> Optional[_KvPool]:
        conn = session.conn
        with self._cond:
            pool = self._pool
            if pool is not None and pool.writer is not None:
                send_msg(conn, {"status": "busy"})
                return None
            if pool is not None and pool.complete and pool.key == key:
                pool.writer = session
                handover = self._handover(pool)
                session.inherited = set(handover["live"])
                send_msg(conn, {"status": "restore", **handover})
                send_fds(conn, pool.fds)
                logger.info(
                    f"[KvRestore] restoring {len(pool.fds)} KV buffers and "
                    f"{len(pool.directory)} cached pages"
                )
                return pool
            if pool is not None:
                self._close_pool(pool)
            pool = _KvPool(key=key, writer=session)
            self._pool = pool
            send_msg(conn, {"status": "fresh"})
            return pool

    @staticmethod
    def _handover(pool: _KvPool) -> Dict[str, Any]:
        """What a new writer of ``pool`` adopts and quarantines."""
        gone = None
        if pool.last_writer_eof is not None:
            gone = time.monotonic() - pool.last_writer_eof
        return {
            "buffers": list(pool.descs),
            "token_capacity": pool.token_capacity,
            "directory": list(pool.directory.values()),
            "live": sorted(pool.last_writer_live - pool.directory.keys()),
            "writer_gone_s": gone,
        }

    def _session_loop(self, session: _Session, pool: _KvPool) -> None:
        conn = session.conn
        conn.settimeout(None)
        try:
            while True:
                msg = recv_msg(conn)
                with self._cond:
                    self._apply(session, pool, msg)
        finally:
            with self._cond:
                self._end_session(session, pool)

    def _apply(self, session: _Session, pool: _KvPool, msg: Dict[str, Any]) -> None:
        kind = msg["type"]
        if kind == "kv_commit":
            for entry in msg["pages"]:
                pool.directory[entry[0]] = tuple(entry)
        elif kind == "kv_evict":
            for page_id in msg["page_ids"]:
                pool.directory.pop(page_id, None)
        elif kind == "kv_clear":
            pool.directory.clear()
        elif kind == "kv_live":
            if msg.get("reset"):
                session.live.clear()
            session.live.difference_update(msg["remove"])
            session.live.update(msg["add"])
        elif kind == "kv_deposit":
            pool.fds.extend(recv_fds(session.conn, 1))
            pool.descs.append(tuple(msg["desc"]))
        elif kind == "kv_layout_done":
            # A pool with no buffers holds no KV; never hand it over.
            pool.complete = msg["count"] == len(pool.fds) > 0
            pool.token_capacity = msg["token_capacity"]
        else:
            raise ValueError(f"unknown KV restore message {kind!r}")

    def _end_session(self, session: _Session, pool: _KvPool) -> None:
        if pool.writer is not session:
            return
        pool.writer = None
        pool.last_writer_live = session.live | session.inherited
        pool.last_writer_eof = time.monotonic()
        if not pool.complete:
            # Died while depositing: the layout is unusable.
            self._close_pool(pool)
            if self._pool is pool:
                self._pool = None

    @staticmethod
    def _close_pool(pool: _KvPool) -> None:
        for fd in pool.fds:
            os.close(fd)
        pool.fds = []
        pool.directory = {}

    def close(self) -> None:
        with self._cond:
            if self._pool is not None:
                self._close_pool(self._pool)
                self._pool = None


# ===== Engine side =====
