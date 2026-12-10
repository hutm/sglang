"""Weight cache KV restore: daemon session protocol, directory adoption and
commit/evict ordering (CPU)."""

import os
import socket
import threading
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.weight_cache import kv_restore
from sglang.srt.weight_cache.protocol import recv_msg, send_msg
from sglang.srt.weight_cache.transport import recv_fds, send_fds
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

PAGE = 4
KEY = {"model_path": "m", "tp_rank": 0}
DESC = ((8, 2), "bfloat16", 32)


def _session(store):
    engine, daemon = socket.socketpair()
    send_msg(engine, {"type": "kv_attach", "key": KEY})
    attach = recv_msg(daemon)
    thread = threading.Thread(target=store.serve_session, args=(daemon, attach))
    thread.start()
    return engine, thread, recv_msg(engine)


def _deposit(engine, payload: bytes):
    read_fd, write_fd = os.pipe()
    os.write(write_fd, payload)
    os.close(write_fd)
    send_msg(engine, {"type": "kv_deposit", "desc": DESC})
    send_fds(engine, [read_fd])
    os.close(read_fd)


def _end(engine, thread):
    engine.close()
    thread.join(timeout=10)


def test_pool_and_directory_outlive_the_engine_session():
    store = kv_restore.KvRestoreStore()
    engine, thread, reply = _session(store)
    assert reply == {"status": "fresh"}
    _deposit(engine, b"kv0")
    send_msg(engine, {"type": "kv_layout_done", "count": 1, "token_capacity": 16})
    pages = [(5, -1, (1, 2, 3, 4), None, None), (6, 5, (5, 6, 7, 8), None, None)]
    send_msg(engine, {"type": "kv_commit", "pages": pages})
    send_msg(engine, {"type": "kv_evict", "page_ids": [6]})

    # While the lease is held, a second engine cannot take the pool.
    other, other_thread, busy = _session(store)
    assert busy == {"status": "busy"}
    _end(other, other_thread)
    _end(engine, thread)  # engine dies: the daemon keeps the pool

    engine, thread, reply = _session(store)
    assert reply["status"] == "restore"
    assert reply["buffers"] == [DESC]
    assert reply["token_capacity"] == 16
    assert reply["directory"] == [pages[0]]
    (fd,) = recv_fds(engine, 1)
    with os.fdopen(fd, "rb") as f:
        assert f.read() == b"kv0"  # the same buffer the first engine deposited
    _end(engine, thread)
    store.close()


def test_engine_dying_before_the_layout_is_sealed_drops_the_pool():
    store = kv_restore.KvRestoreStore()
    engine, thread, _ = _session(store)
    _deposit(engine, b"partial")
    _end(engine, thread)
    engine, thread, reply = _session(store)
    assert reply == {"status": "fresh"}
    _end(engine, thread)
    store.close()


def test_pool_without_buffers_is_never_handed_over():
    # A writer that sealed a layout with no KV buffers holds no KV: the next
    # writer must start fresh, not adopt a directory over unrelated memory.
    store = kv_restore.KvRestoreStore()
    engine, thread, _ = _session(store)
    send_msg(engine, {"type": "kv_layout_done", "count": 0, "token_capacity": 16})
    _end(engine, thread)
    engine, thread, reply = _session(store)
    assert reply == {"status": "fresh"}
    _end(engine, thread)
    store.close()


def _fake_daemon(replies):
    """A unix socket serving ``replies`` (one per connection) and recording the
    request each connection sent."""
    import tempfile

    path = os.path.join(tempfile.mkdtemp(), "d.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen(4)
    seen = []

    def serve():
        for reply, fds in replies:
            conn, _ = server.accept()
            seen.append(recv_msg(conn))
            send_msg(conn, reply)
            if fds:
                send_fds(conn, fds)
            conn.close()
        server.close()

    thread = threading.Thread(target=serve)
    thread.start()
    return path, seen, thread


def test_session_attach_follows_the_daemons_answer():
    # fresh: the session writes a new pool
    path, seen, thread = _fake_daemon([({"status": "fresh"}, None)])
    session = kv_restore.KvRestoreSession(path, KEY, page_size=PAGE)
    session.attach()
    thread.join(timeout=10)
    assert session.mode == "fresh" and session.restored_bytes == 0
    assert seen[0]["type"] == "kv_attach" and seen[0]["key"]["model_path"] == "m"

    # restore: the daemon's buffers (and their fds) are mapped instead
    read_fd, write_fd = os.pipe()
    os.close(write_fd)
    reply = {
        "status": "restore",
        "buffers": [DESC],
        "token_capacity": 16,
        "directory": [],
        "live": [],
        "writer_gone_s": None,
    }
    path, seen, thread = _fake_daemon([(reply, [read_fd])])
    session = kv_restore.KvRestoreSession(path, KEY, page_size=PAGE)
    session.attach()
    thread.join(timeout=10)
    os.close(read_fd)
    assert session.mode == "restore"
    assert session.restored_bytes == DESC[2]
    assert session.restored_token_capacity == 16
    for fd in session._restore_fds:
        os.close(fd)


def test_session_is_off_when_the_pool_is_busy_or_the_daemon_is_gone(tmp_path):
    path, _, thread = _fake_daemon([({"status": "busy"}, None)])
    session = kv_restore.KvRestoreSession(path, KEY, page_size=PAGE)
    session.attach()
    thread.join(timeout=10)
    assert session.mode == "off"
    # Off sessions hand out plain memory and never touch the daemon.
    tensor = session.allocate((2, 2), torch.float32, "cpu")
    assert tensor.shape == (2, 2)

    session = kv_restore.KvRestoreSession(
        str(tmp_path / "missing.sock"), KEY, page_size=PAGE
    )
    session.attach()
    assert session.mode == "off"


def _paged(num_pages: int = 16):
    return PagedTokenToKVPoolAllocator(
        size=num_pages * PAGE,
        page_size=PAGE,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=SimpleNamespace(),
        need_sort=True,
    )


def _tokens(*pages):
    return [t for p in pages for t in range(p * 10, p * 10 + PAGE)]


class _FakeEvent:
    done = False

    def record(self, stream):
        pass

    def query(self):
        return _FakeEvent.done


def _node(value, tokens, parent):
    node = SimpleNamespace(key=RadixKey(tokens), parent=parent, component_data={})
    node.component_data = [SimpleNamespace(value=None) for _ in ComponentType]
    node.component_data[ComponentType.FULL].value = (
        None if value is None else torch.tensor(value)
    )
    return node


def test_commit_waits_for_the_forward_and_eviction_cancels_it(monkeypatch):
    # A chunked prefill can be inserted while its forward still runs; its pages
    # must not reach the daemon until that forward finished, and an eviction
    # in between must win.
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    sent = []
    listener = kv_restore.DirectoryListener(
        send=sent.append, page_size=PAGE, stream=None
    )
    listener._stream = object()  # record events, flush by hand
    root = _node([], [], None)
    a = _node(list(range(8, 16)), _tokens(2, 3), root)  # pages 2, 3
    b = _node(list(range(20, 24)), _tokens(5), a)  # page 5
    _FakeEvent.done = False
    listener.on_device_store(a)
    listener.on_device_store(b)
    listener._flush_locked()
    assert sent == []
    listener.on_device_remove(b)
    _FakeEvent.done = True
    listener._flush_locked()
    assert sent[0] == {"type": "kv_evict", "page_ids": [5]}
    assert sent[1]["type"] == "kv_commit"
    assert [p[:2] for p in sent[1]["pages"]] == [(2, -1), (3, 2)]
    assert len(sent) == 2


def test_live_pages_report_frees_with_the_next_allocation():
    # Allocations are sent at once (before the KV is written); frees ride the
    # next allocation, which they must precede so a reused page stays live.
    sent = []
    listener = kv_restore.LivePageListener(send=sent.append)
    allocator = _paged()
    allocator.page_listener = listener
    first = allocator.alloc(2 * PAGE)
    allocator.free(first)
    assert len(sent) == 1
    second = allocator.alloc(PAGE)
    assert sent[1]["remove"] == sorted(sent[0]["add"])
    assert sent[1]["add"] == (second[::PAGE] // PAGE).tolist()
    allocator.clear()
    assert sent[-1]["reset"] is True
