"""Weight cache KV restore: daemon session protocol, directory adoption and
commit/evict ordering (CPU)."""

import os
import socket
import threading
import time
from array import array
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.weight_cache import kv_restore
from sglang.srt.weight_cache.protocol import recv_msg, send_msg
from sglang.srt.weight_cache.transport import recv_fds, send_fds
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.tree_slots import tree_slots_of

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


def _attach_with(store, key):
    engine, daemon = socket.socketpair()
    send_msg(engine, {"type": "kv_attach", "key": key})
    attach = recv_msg(daemon)
    thread = threading.Thread(target=store.serve_session, args=(daemon, attach))
    thread.start()
    return engine, thread, recv_msg(engine)


def test_a_different_page_size_or_kv_dtype_never_restores_the_pool():
    store = kv_restore.KvRestoreStore()
    base = dict(KEY, kv_layout={"page_size": 4, "kv_cache_dtype": "auto"})
    engine, thread, reply = _attach_with(store, base)
    assert reply == {"status": "fresh"}
    _deposit(engine, b"kv0")
    send_msg(engine, {"type": "kv_layout_done", "count": 1, "token_capacity": 16})
    send_msg(
        engine, {"type": "kv_commit", "pages": [(5, -1, (1, 2, 3, 4), None, None)]}
    )
    _end(engine, thread)

    different = [
        dict(base, kv_layout={"page_size": 8, "kv_cache_dtype": "auto"}),
        dict(base, kv_layout={"page_size": 4, "kv_cache_dtype": "fp8_e4m3"}),
    ]
    for key in different:
        engine, thread, reply = _attach_with(store, key)
        # The old pool is dropped and its directory is not handed over.
        assert reply == {"status": "fresh"}
        _end(engine, thread)
        engine, thread, reply = _attach_with(store, base)
        assert reply == {"status": "fresh"}  # nothing was kept for the old key
        _deposit(engine, b"kv0")
        send_msg(engine, {"type": "kv_layout_done", "count": 1, "token_capacity": 16})
        _end(engine, thread)
    # The same layout does restore.
    engine, thread, reply = _attach_with(store, base)
    assert reply["status"] == "restore"
    _end(engine, thread)
    store.close()


def test_kv_layout_key_has_the_page_size_and_kv_formats(monkeypatch):
    from sglang.srt import runtime_context

    def key(page_size, dtype):
        monkeypatch.setattr(
            runtime_context,
            "get_schedule",
            lambda: SimpleNamespace(page_size=page_size),
        )
        monkeypatch.setattr(
            runtime_context,
            "get_model",
            lambda: SimpleNamespace(kv_cache_dtype=dtype, indexer_kv_cache_dtype=None),
        )
        return kv_restore.kv_layout_key()

    assert key(64, "auto") == key(64, "auto")
    assert key(64, "auto") != key(128, "auto")
    assert key(64, "auto") != key(64, "fp8_e4m3")


def _restoring_session(store, descs):
    """A KvRestoreSession in restore mode against a real store session."""
    engine, thread, reply = _attach_with(store, KEY)
    assert reply == {"status": "fresh"}
    for _ in descs:
        _deposit(engine, b"kv")
    send_msg(
        engine, {"type": "kv_layout_done", "count": len(descs), "token_capacity": 16}
    )
    _end(engine, thread)
    conn, daemon = socket.socketpair()
    send_msg(conn, {"type": "kv_attach", "key": KEY})
    attach = recv_msg(daemon)
    thread = threading.Thread(target=store.serve_session, args=(daemon, attach))
    thread.start()
    session = kv_restore.KvRestoreSession("unused", KEY, page_size=PAGE)
    reply = recv_msg(conn)
    assert reply["status"] == "restore"
    session._conn = conn
    session._mode = "restore"
    session._restore_descs = [tuple(d) for d in reply["buffers"]]
    session._restore_fds = recv_fds(conn, len(session._restore_descs))
    session._restore_token_capacity = reply["token_capacity"]
    session._handover = reply
    return session, conn, thread


def test_a_kv_buffer_that_does_not_fit_the_retained_pool_drops_it(monkeypatch):
    store = kv_restore.KvRestoreStore()
    session, conn, thread = _restoring_session(store, [DESC])

    class _FreshPath(Exception):
        pass

    def fresh(*args, **kwargs):
        raise _FreshPath

    monkeypatch.setattr(kv_restore, "_posix_fd_allocation", fresh)
    # First buffer: a different KV dtype with the same byte count.
    with pytest.raises(_FreshPath):  # continued as a fresh writer
        session.allocate((8, 2), torch.float16, "cuda:0")
    assert session.mode == "fresh" and session.restored_bytes == 0
    assert session.restored_token_capacity is None
    _wait_for_pool_gone(store)
    conn.close()
    thread.join(timeout=10)
    store.close()


def test_a_later_kv_buffer_that_does_not_fit_drops_the_pool_and_fails(monkeypatch):
    store = kv_restore.KvRestoreStore()
    session, conn, thread = _restoring_session(store, [DESC, DESC])
    session._buffers = [1]  # buffer 0 is mapped and in use
    with pytest.raises(RuntimeError, match="dropped"):
        session.allocate((8, 2), torch.float16, "cuda:0")
    _wait_for_pool_gone(store)
    conn.close()
    thread.join(timeout=10)
    store.close()


def _wait_for_pool_gone(store, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with store._cond:
            pool = store._pool
            if pool is None or (not pool.fds and not pool.complete):
                return
        time.sleep(0.01)
    raise AssertionError("the daemon still holds the pool")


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


def _sealed_pool(store):
    engine, thread, _ = _session(store)
    _deposit(engine, b"kv0")
    send_msg(engine, {"type": "kv_layout_done", "count": 1, "token_capacity": 16})
    send_msg(
        engine, {"type": "kv_commit", "pages": [(5, -1, (1, 2, 3, 4), None, None)]}
    )
    return engine, thread


def _wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert predicate()


def test_kv_drop_frees_the_retained_pool_once_the_writer_is_gone():
    store = kv_restore.KvRestoreStore()
    assert store.drop() == "ok"  # nothing retained
    engine, thread = _sealed_pool(store)
    _wait_for(lambda: store.status().get("cached_pages") == 1)
    assert store.drop() == "busy"  # the lease is held
    assert store.status()["retained"]
    _end(engine, thread)
    status = store.status()
    assert status["retained"] and not status["server_attached"]
    assert status["buffers"] == 1 and status["token_capacity"] == 16
    assert store.drop() == "ok"
    assert store.status() == {"retained": False}
    # The next writer starts fresh: nothing is restored after a drop.
    engine, thread, reply = _session(store)
    assert reply == {"status": "fresh"}
    _end(engine, thread)
    store.close()


def test_kv_drop_force_cuts_the_attached_writer():
    store = kv_restore.KvRestoreStore()
    engine, thread = _sealed_pool(store)
    _wait_for(lambda: store.status().get("cached_pages") == 1)
    assert store.drop(force=True) == "ok"
    assert store.status() == {"retained": False}
    thread.join(timeout=10)
    assert not thread.is_alive()  # the writer's session ended
    engine.close()
    store.close()


def test_kv_drop_is_busy_while_a_fenced_writer_is_connected():
    store = kv_restore.KvRestoreStore()
    engine, thread = _sealed_pool(store)
    _wait_for(lambda: store.status().get("cached_pages") == 1)
    _end(engine, thread)
    # A writer whose lease a promotion revoked, still connected.
    fenced_engine, fenced_conn = socket.socketpair()
    fenced = kv_restore._Session(fenced_conn)
    fenced.fenced = True
    store._pool.fenced.append(fenced)
    assert store.status()["server_attached"]
    assert store.drop() == "busy"
    assert store.drop(force=True) == "ok"
    assert store.status() == {"retained": False}
    assert fenced_engine.recv(1) == b""  # its session was cut
    fenced_engine.close()
    fenced_conn.close()
    store.close()


def test_daemon_serves_kv_status_and_kv_drop():
    from sglang.srt.weight_cache.daemon import WeightCacheDaemon

    daemon = WeightCacheDaemon.__new__(WeightCacheDaemon)
    daemon.gpu_id = 0
    daemon.kv_store = kv_restore.KvRestoreStore()

    def ask(msg):
        client, server = socket.socketpair()
        send_msg(client, msg)
        assert daemon._handle_connection(server) is False
        reply = recv_msg(client)
        client.close()
        server.close()
        return reply

    engine, thread = _sealed_pool(daemon.kv_store)
    _wait_for(lambda: daemon.kv_store.status().get("cached_pages") == 1)
    assert ask({"type": "kv_status"})["server_attached"] is True
    assert ask({"type": "kv_drop"}) == {"status": "busy"}
    assert ask({"type": "kv_drop", "force": True}) == {"status": "ok"}
    assert ask({"type": "kv_status"}) == {"status": "ok", "retained": False}
    thread.join(timeout=10)
    engine.close()


def test_status_cli_sends_kv_drop(tmp_path, capsys):
    from sglang.srt.weight_cache import status

    path = str(tmp_path / "d.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen(4)
    seen = []

    def serve(replies):
        for reply in replies:
            conn, _ = server.accept()
            seen.append(recv_msg(conn))
            send_msg(conn, reply)
            conn.close()

    replies = [
        {"status": "busy"},
        {"status": "ok"},
        {"status": "ok", "retained": False},
    ]
    thread = threading.Thread(target=serve, args=(replies,))
    thread.start()
    assert status.main(["--socket", path, "--kv-drop"]) == 1
    assert status.main(["--socket", path, "--kv-drop", "--force"]) == 0
    assert status.main(["--socket", path, "--kv-status"]) == 0
    thread.join(timeout=10)
    server.close()
    assert seen == [
        {"type": "kv_drop", "force": False},
        {"type": "kv_drop", "force": True},
        {"type": "kv_status"},
    ]
    out = capsys.readouterr()
    assert "--force" in out.err and "dropped" in out.out
    # Without a daemon the CLI fails cleanly.
    assert status.main(["--socket", path, "--kv-status"]) == 2


def _paged(num_pages: int = 16):
    return PagedTokenToKVPoolAllocator(
        size=num_pages * PAGE,
        page_size=PAGE,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=SimpleNamespace(),
        need_sort=True,
    )


def _cache(allocator):
    return UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=SimpleNamespace(),
            token_to_kv_pool_allocator=allocator,
            page_size=PAGE,
            tree_slots=tree_slots_of((ComponentType.FULL,)),
            # As in an engine with KV restore on.
            tree_core_backend="python",
        )
    )


def _tokens(*pages):
    return [t for p in pages for t in range(p * 10, p * 10 + PAGE)]


def _match_len(cache, *pages):
    match = cache.match_prefix(
        MatchPrefixParams(key=RadixKey(array("q", _tokens(*pages))))
    )
    return match.device_prefix_len


def test_directory_tree_is_adopted_with_shared_prefixes():
    # root -> 3 -> 7 -> {9, 11}; page 13's parent is missing (orphan).
    entries = [
        (3, -1, tuple(_tokens(3)), None, None),
        (7, 3, tuple(_tokens(7)), None, None),
        (9, 7, tuple(_tokens(9)), None, None),
        (11, 7, tuple(_tokens(11)), None, None),
        (13, 12, tuple(_tokens(13)), None, None),
    ]
    allocator = _paged()
    cache = _cache(allocator)
    free_before = allocator.available_size()
    adopted = kv_restore.import_directory(cache, entries, PAGE)
    assert adopted == 4 * PAGE
    # The shared prefix is claimed once, not freed as a duplicate.
    assert allocator.available_size() == free_before - 4 * PAGE
    for leaf in (9, 11):
        match = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", _tokens(3, 7, leaf))))
        )
        assert match.device_prefix_len == 3 * PAGE
        path = cache.path_device_indices(match.last_device_node)
        assert (path[::PAGE] // PAGE).tolist() == [3, 7, leaf]


def test_directory_import_skips_only_the_leaves_with_a_taken_page():
    # root -> 3 -> {5, 6}; page 6 is already in use, so only 3 -> 5 is adopted.
    entries = [
        (3, -1, tuple(_tokens(3)), None, None),
        (5, 3, tuple(_tokens(5)), None, None),
        (6, 3, tuple(_tokens(6)), None, None),
    ]
    allocator = _paged()
    cache = _cache(allocator)
    allocator.alloc_pages(torch.tensor([6]))
    free_before = allocator.available_size()
    assert kv_restore.import_directory(cache, entries, PAGE) == 2 * PAGE
    assert allocator.available_size() == free_before - 2 * PAGE
    assert 6 not in allocator.get_all_free_pages().tolist()


def test_directory_import_into_a_smaller_pool_skips_pages_beyond_it():
    # The engine maps the leading 8 pages of a 16-page pool: page 12 and its
    # child are beyond it, so only root -> 3 -> 5 is adopted.
    entries = [
        (3, -1, tuple(_tokens(3)), None, None),
        (5, 3, tuple(_tokens(5)), None, None),
        (12, 3, tuple(_tokens(12)), None, None),
        (13, 12, tuple(_tokens(13)), None, None),
    ]
    allocator = _paged(num_pages=8)
    cache = _cache(allocator)
    free_before = allocator.available_size()
    assert kv_restore.import_directory(cache, entries, PAGE) == 2 * PAGE
    assert allocator.available_size() == free_before - 2 * PAGE
    match = cache.match_prefix(
        MatchPrefixParams(key=RadixKey(array("q", _tokens(3, 5))))
    )
    assert match.device_prefix_len == 2 * PAGE


def test_smaller_pool_fits_the_leading_rows_of_the_restored_buffers():
    # Rows lead, or follow the K/V axis when K and V share one allocation.
    assert kv_restore.fits_restored(((6, 8), "bfloat16", 96), ((9, 8), "bfloat16", 144))
    assert kv_restore.fits_restored(
        ((2, 6, 8), "bfloat16", 192), ((2, 9, 8), "bfloat16", 288)
    )
    assert not kv_restore.fits_restored(
        ((2, 9, 8), "bfloat16", 288), ((2, 6, 8), "bfloat16", 192)
    )
    assert not kv_restore.fits_restored(
        ((2, 6, 4), "bfloat16", 96), ((2, 9, 8), "bfloat16", 288)
    )
    assert not kv_restore.fits_restored(
        ((6, 8), "float16", 96), ((9, 8), "bfloat16", 144)
    )


def test_directory_import_returns_pages_of_duplicate_content():
    # Two chains with the same tokens: the tree keeps one, the other's page
    # goes back to the allocator.
    entries = [
        (3, -1, tuple(_tokens(3)), None, None),
        (5, -1, tuple(_tokens(3)), None, None),
    ]
    allocator = _paged()
    cache = _cache(allocator)
    free_before = allocator.available_size()
    kv_restore.import_directory(cache, entries, PAGE)
    assert allocator.available_size() == free_before - PAGE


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


def _attach(store, role, **extra):
    engine, daemon = socket.socketpair()
    send_msg(engine, {"type": "kv_attach", "key": KEY, "role": role, **extra})
    attach = recv_msg(daemon)
    thread = threading.Thread(target=store.serve_session, args=(daemon, attach))
    thread.start()
    return engine, thread


def _writer_with_pool(store):
    writer, writer_thread = _attach(store, "writer")
    assert recv_msg(writer) == {"status": "fresh"}
    _deposit(writer, b"kv0")
    send_msg(writer, {"type": "kv_layout_done", "count": 1, "token_capacity": 16})
    return writer, writer_thread


def test_promotion_fences_a_live_writer_and_forwards_its_late_writes():
    # The old writer may be frozen in a collective, never closing its session.
    # Promotion must not wait for it: the standby becomes the writer at once,
    # the fenced writer's late evictions and allocations are forwarded for
    # quarantine, its late commits are ignored, and its EOF is announced.
    store = kv_restore.KvRestoreStore()
    standby, standby_thread = _attach(store, "standby", wait_s=10)
    writer, writer_thread = _writer_with_pool(store)
    reply = recv_msg(standby)
    assert reply == {"status": "standby", "buffers": [DESC], "token_capacity": 16}
    (fd,) = recv_fds(standby, 1)
    with os.fdopen(fd, "rb") as f:
        assert f.read() == b"kv0"

    page = (2, -1, (1, 2, 3, 4), None, None)
    send_msg(writer, {"type": "kv_live", "add": [2, 3, 9], "remove": []})
    send_msg(writer, {"type": "kv_live", "add": [4], "remove": [3]})
    send_msg(writer, {"type": "kv_commit", "pages": [page]})
    time.sleep(0.2)  # let the daemon apply them before the promotion

    send_msg(standby, {"type": "kv_promote"})
    promoted = recv_msg(standby)
    assert promoted["status"] == "promoted"
    assert promoted["directory"] == [page]
    assert promoted["live"] == [4, 9]  # live minus committed
    assert promoted["old_writer_alive"] is True
    assert promoted["writer_gone_s"] is None

    late = (7, 2, (5, 6, 7, 8), None, None)
    send_msg(writer, {"type": "kv_commit", "pages": [late]})  # ignored
    send_msg(writer, {"type": "kv_evict", "page_ids": [2]})
    assert recv_msg(standby) == {"type": "kv_quarantine", "pages": [2]}
    send_msg(writer, {"type": "kv_live", "add": [11], "remove": []})
    assert recv_msg(standby) == {"type": "kv_quarantine", "pages": [11]}
    assert store._pool.directory == {}
    _end(writer, writer_thread)
    assert recv_msg(standby) == {"type": "kv_old_writer_gone"}

    # The promoted standby holds the lease now.
    other, other_thread = _attach(store, "writer")
    assert recv_msg(other) == {"status": "busy"}
    _end(other, other_thread)
    _end(standby, standby_thread)

    # A writer restoring after both left inherits everything still live.
    writer, writer_thread = _attach(store, "writer")
    restored = recv_msg(writer)
    assert restored["status"] == "restore"
    assert restored["old_writer_alive"] is False
    assert set(restored["live"]) >= {4, 9, 11}
    assert restored["writer_gone_s"] >= 0
    _end(writer, writer_thread)
    store.close()


def test_standby_with_a_different_layout_is_refused():
    store = kv_restore.KvRestoreStore()
    writer, writer_thread = _attach(store, "writer")
    recv_msg(writer)
    _deposit(writer, b"kv0")
    send_msg(writer, {"type": "kv_layout_done", "count": 1, "token_capacity": 16})
    engine, daemon = socket.socketpair()
    send_msg(engine, {"type": "kv_attach", "key": {"other": 1}, "role": "standby"})
    thread = threading.Thread(
        target=store.serve_session, args=(daemon, recv_msg(daemon))
    )
    thread.start()
    assert recv_msg(engine) == {"status": "mismatch"}
    _end(engine, thread)
    _end(writer, writer_thread)
    store.close()


def _standby_session(cache):
    session = kv_restore.KvRestoreSession("unused", KEY, page_size=PAGE, role="standby")
    session._mode = "standby"
    session._tree_cache = cache
    allocator = cache.token_to_kv_pool_allocator
    session._held = allocator.get_all_free_pages()
    assert allocator.alloc_pages(session._held) is not None
    return session


def _wait_pending(session, pages=(), gone=False):
    q = session._quarantine
    deadline = time.time() + 5
    while time.time() < deadline:
        with q.lock:
            if set(pages) <= q.pending and (not gone or q.pending_gone):
                return
        time.sleep(0.01)
    raise AssertionError("daemon note not received")


def test_promotion_quarantines_a_fenced_writers_pages_until_it_is_gone(monkeypatch):
    # Pages the fenced old writer may still write are kept out of reuse: its
    # uncommitted pages at promotion, and pages it evicts or allocates later,
    # including pages already adopted into the radix cache, which are
    # withdrawn with their node. All return only after its session ended plus
    # the grace.
    now = [100.0]
    monkeypatch.setattr(kv_restore.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(kv_restore, "_tp_group", lambda: None)
    allocator = _paged()
    cache = _cache(allocator)
    session = _standby_session(cache)
    assert allocator.available_size() == 0  # a standby holds every page

    engine, daemon = socket.socketpair()
    session._conn = engine
    entries = [
        (3, -1, tuple(_tokens(3)), None, None),
        (4, 3, tuple(_tokens(4)), None, None),
    ]
    send_msg(
        daemon,
        {
            "status": "promoted",
            "directory": entries,
            "live": [5, 9],
            "old_writer_alive": True,
            "writer_gone_s": None,
        },
    )
    assert session.promote(timeout_s=5, grace_s=2.0) == (2, 2)
    assert recv_msg(daemon) == {"type": "kv_promote", "seq": 1}
    assert allocator.available_size() == (16 - 4) * PAGE
    assert _match_len(cache, 3, 4) == 2 * PAGE
    assert session.promote(timeout_s=5, grace_s=2.0) == (2, 2)  # idempotent

    # The fenced writer evicts adopted page 4 and allocates free page 7.
    send_msg(daemon, {"type": "kv_quarantine", "pages": [4]})
    send_msg(daemon, {"type": "kv_quarantine", "pages": [7]})
    _wait_pending(session, pages=[4, 7])
    assert session.needs_sync(now[0])
    assert not session.needs_sync(now[0])  # one per interval
    session.sync()
    assert session._quarantine.pages == {5, 7, 9, 4}
    # Page 4 shares a radix node with page 3; the whole node is withdrawn,
    # page 3 back to the free list.
    assert _match_len(cache, 3, 4) == 0
    assert allocator.alloc_pages(torch.tensor([4])) is None

    send_msg(daemon, {"type": "kv_old_writer_gone"})
    _wait_pending(session, gone=True)
    session.sync()  # starts the grace
    now[0] += 1.9
    session.sync()
    assert session._quarantine.page_count() == 4
    now[0] += 0.2
    session.sync()
    assert session._quarantine.page_count() == 0
    assert allocator.available_size() == 16 * PAGE
    engine.close()
    daemon.close()


def test_pages_held_by_a_request_are_quarantined_when_freed(monkeypatch):
    # A running request may hold a page the fenced writer evicted: it cannot
    # be withdrawn from the tree, so it must not return to the free list when
    # the request frees it.
    monkeypatch.setattr(kv_restore, "_tp_group", lambda: None)
    allocator = _paged()
    cache = _cache(allocator)
    session = _standby_session(cache)
    engine, daemon = socket.socketpair()
    session._conn = engine
    entries = [(3, -1, tuple(_tokens(3)), None, None)]
    send_msg(
        daemon,
        {
            "status": "promoted",
            "directory": entries,
            "live": [],
            "old_writer_alive": True,
            "writer_gone_s": None,
        },
    )
    session.promote(timeout_s=5, grace_s=2.0)
    match = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", _tokens(3)))))
    cache.inc_lock_ref(match.last_device_node)
    send_msg(daemon, {"type": "kv_quarantine", "pages": [3]})
    _wait_pending(session, pages=[3])
    session.sync()
    assert session._quarantine.withheld == {3}
    assert _match_len(cache, 3) == PAGE  # still cached for its user

    allocator.free(torch.arange(3 * PAGE, 4 * PAGE))  # the request lets go
    assert allocator.alloc_pages(torch.tensor([3])) is None  # not reusable
    session.sync()
    assert session._quarantine.pages == {3}
    assert session._quarantine.withheld == set()
    assert session.release_quarantine() == 1
    assert allocator.alloc_pages(torch.tensor([3])) is not None
    engine.close()
    daemon.close()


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


def _fake_world(monkeypatch, peers):
    """A TP group whose other ranks' contributions to each gather come from
    ``peers`` (one dict per rank: entries, live, ok, remaining_s, old_gone)."""
    group = SimpleNamespace(world_size=len(peers) + 1, cpu_group=None)
    monkeypatch.setattr(kv_restore, "_tp_group", lambda: group)
    rounds = []

    def all_gather_object(out, obj, group=None):
        rounds.append(obj)
        if len(rounds) == 1:  # the digest round
            others = [
                (
                    p.get("ok", True),
                    kv_restore._digest(p["entries"], p["live"]),
                    p.get("remaining_s", 2.0),
                    p.get("old_gone", True),
                )
                for p in peers
            ]
        else:  # the full lists, only when the digests differ
            others = [(sorted(p["entries"]), sorted(p["live"])) for p in peers]
        out[:] = [obj, *others]

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    return rounds


def test_tp_ranks_agree_on_an_adoption_in_one_round_when_they_match(monkeypatch):
    # Every rank's daemon saw the same commits (the usual case): one gather of
    # digests, no directory pickled across the ranks.
    a = (3, -1, (1,), None, None)
    b = (4, 3, (2,), None, None)
    rounds = _fake_world(monkeypatch, [{"entries": [a, b], "live": [7]}] * 3)
    agreed = kv_restore._agree_adoption(
        ok=True, entries=[a, b], live=[7], remaining_s=1.5, old_gone=True
    )
    assert len(rounds) == 1
    assert agreed.ok and agreed.entries == [a, b] and agreed.live == [7]
    assert agreed.remaining_s == 2.0 and agreed.all_gone  # the longest grace


def test_tp_ranks_agree_on_imported_entries_and_quarantine(monkeypatch):
    # Each rank's daemon may have seen a different last commit; every rank
    # must import the same entries and quarantine the same pages.
    a = (3, -1, (1,), None, None)
    b = (4, 3, (2,), None, None)
    rounds = _fake_world(
        monkeypatch, [{"entries": [a], "live": [8], "old_gone": False}]
    )
    agreed = kv_restore._agree_adoption(
        ok=True, entries=[a, b], live=[7], remaining_s=1.0, old_gone=True
    )
    assert len(rounds) == 2  # digests differ: the full lists follow
    assert agreed.entries == [a] and agreed.live == [7, 8]
    assert not agreed.all_gone  # one rank's predecessor is still connected


def test_a_failed_rank_fails_the_agreement_for_all(monkeypatch):
    _fake_world(monkeypatch, [{"entries": [], "live": [], "ok": False}])
    agreed = kv_restore._agree_adoption(
        ok=True, entries=[], live=[], remaining_s=0.0, old_gone=True
    )
    assert not agreed.ok


def test_restart_quarantines_the_killed_writers_live_pages_until_the_grace(
    monkeypatch,
):
    # A SIGKILLed writer's decode tail was allocated but never committed, and
    # its dying kernels may still store into those pages: the restarted writer
    # imports only committed pages and keeps the rest out of reuse until the
    # grace after the old session's end has passed.
    now = [100.0]
    monkeypatch.setattr(kv_restore.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(kv_restore, "_tp_group", lambda: None)
    store = kv_restore.KvRestoreStore()
    writer, writer_thread, _ = _session(store)
    _deposit(writer, b"kv0")
    send_msg(writer, {"type": "kv_layout_done", "count": 1, "token_capacity": 16})
    committed = (5, -1, tuple(_tokens(5)), None, None)
    send_msg(writer, {"type": "kv_commit", "pages": [committed]})
    send_msg(writer, {"type": "kv_live", "add": [5, 7], "remove": []})
    _end(writer, writer_thread)  # the daemon has read every message by now
    now[0] += 0.5

    restarted, restarted_thread, handover = _session(store)
    assert handover["live"] == [7]  # page 5 is committed, not live
    assert handover["writer_gone_s"] == 0.5
    allocator = _paged()
    cache = _cache(allocator)
    session = kv_restore.KvRestoreSession("unused", KEY, page_size=PAGE)
    session._tree_cache = cache
    assert session._adopt(handover, grace_s=2.0) == 1
    free = lambda: set(allocator.get_all_free_pages().tolist())  # noqa: E731
    assert 5 not in free() and 7 not in free()
    assert _match_len(cache, 5) == PAGE

    now[0] += 1.4  # 0.5 s already passed: 1.5 s of the 2 s grace remain
    session.sync()
    assert 7 not in free()
    now[0] += 0.2
    session.sync()
    assert 7 in free() and 5 not in free()
    _end(restarted, restarted_thread)
    store.close()


def test_warm_up_leaves_the_allocator_and_tree_unchanged():
    # The warm-up exercises adoption, withdrawal and the quarantine on scratch
    # pages at startup; it must not leave pages taken, withheld or cached.
    allocator = _paged()
    cache = _cache(allocator)
    session = kv_restore.KvRestoreSession("unused", KEY, page_size=PAGE)
    session._tree_cache = cache
    free_before = sorted(allocator.get_all_free_pages().tolist())
    session._warm_up()
    assert sorted(allocator.get_all_free_pages().tolist()) == free_before
    assert allocator.withheld_pages is None and allocator.withheld_freed == []
    assert cache.tree_core.root_node.children == {}


def test_waiting_standby_fails_when_the_writer_dies_mid_deposit():
    # A writer crashing before its pool is complete (e.g. during CUDA graph
    # capture) must not leave standbys waiting for a pool that never comes.
    store = kv_restore.KvRestoreStore()
    standby, standby_thread = _attach(store, "standby", wait_s=30)
    writer, writer_thread = _attach(store, "writer")
    assert recv_msg(writer) == {"status": "fresh"}
    _deposit(writer, b"partial")
    _end(writer, writer_thread)
    assert recv_msg(standby) == {"status": "writer_failed"}
    _end(standby, standby_thread)
    store.close()


def test_standby_attaching_after_a_failed_writer_fails_until_a_new_writer():
    store = kv_restore.KvRestoreStore()
    writer, writer_thread = _attach(store, "writer")
    assert recv_msg(writer) == {"status": "fresh"}
    _end(writer, writer_thread)
    standby, standby_thread = _attach(store, "standby", wait_s=30)
    assert recv_msg(standby) == {"status": "writer_failed"}
    _end(standby, standby_thread)
    writer, writer_thread = _attach(store, "writer")
    assert recv_msg(writer) == {"status": "fresh"}
    standby, standby_thread = _attach(store, "standby", wait_s=0.2)
    assert recv_msg(standby) == {"status": "timeout"}
    _end(standby, standby_thread)
    _end(writer, writer_thread)
    store.close()


def test_promotion_can_be_retried_after_one_rank_failed(monkeypatch):
    # TP ranks promote through their own daemons. When another rank's exchange
    # fails, this rank's daemon has already switched the lease; the retry must
    # be answered again (it used to kill the session with an unknown message).
    monkeypatch.setattr(kv_restore, "_tp_group", lambda: None)
    store = kv_restore.KvRestoreStore()
    writer, writer_thread = _writer_with_pool(store)
    page = (3, -1, tuple(_tokens(3)), None, None)
    send_msg(writer, {"type": "kv_commit", "pages": [page]})
    standby, standby_thread = _attach(store, "standby", wait_s=10)
    assert recv_msg(standby)["status"] == "standby"
    recv_fds(standby, 1)

    allocator = _paged()
    cache = _cache(allocator)
    session = _standby_session(cache)
    session._conn = standby
    real = kv_restore._agree_adoption
    calls = []

    def agree(**kwargs):  # another rank fails the first agreement
        calls.append(1)
        return real(**{**kwargs, "ok": kwargs["ok"] and len(calls) > 1})

    monkeypatch.setattr(kv_restore, "_agree_adoption", agree)
    with pytest.raises(RuntimeError, match="retry"):
        session.promote(timeout_s=5, grace_s=0.5)
    assert session.mode == "standby" and allocator.available_size() == 0
    assert session.promote(timeout_s=5, grace_s=0.5)[0] == 1
    assert session.mode == "restore"
    assert _match_len(cache, 3) == PAGE
    assert standby_thread.is_alive()  # the daemon session survived the retry
    _end(writer, writer_thread)
    _end(standby, standby_thread)
    store.close()


def test_stale_promotion_answers_are_skipped(monkeypatch):
    # A rank that timed out waiting for its answer retries; the late answer to
    # the first attempt must not be taken for the second one's.
    monkeypatch.setattr(kv_restore, "_tp_group", lambda: None)
    allocator = _paged()
    session = _standby_session(_cache(allocator))
    engine, daemon = socket.socketpair()
    session._conn = engine
    send_msg(daemon, {"status": "promoted", "seq": 1, "directory": [], "live": [3]})
    send_msg(daemon, {"status": "fenced", "seq": 2})
    session._promote_seq = 1  # the attempt whose answer is late
    with pytest.raises(RuntimeError, match="fenced"):
        session.promote(timeout_s=5, grace_s=0.5)
    engine.close()
    daemon.close()
