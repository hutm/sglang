import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.distributed import bootstrap
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeCoordinator:
    """Records the collectives the warmup runs through a coordinator."""

    def __init__(self, world_size, device_group):
        self.world_size = world_size
        self.device_group = device_group
        self.calls = []

    def all_reduce(self, tensor):
        self.calls.append(("all_reduce", tensor.numel()))

    def all_gather_into_tensor(self, output, input):
        assert output.numel() == input.numel() * self.world_size
        self.calls.append(("all_gather", input.numel()))

    def reduce_scatter_tensor(self, output, input):
        assert input.numel() == output.numel() * self.world_size
        self.calls.append(("reduce_scatter", output.numel()))


class TestPrewarmNccl(CustomTestCase):
    def test_warms_every_multi_rank_group(self):
        shared = object()
        tp = _FakeCoordinator(4, shared)
        # A coordinator sharing the TP device group, one with its own, and a
        # single-rank group that has no communicator to warm.
        moe_tp = _FakeCoordinator(4, shared)
        pp = _FakeCoordinator(2, object())
        single = _FakeCoordinator(1, object())
        reduced_groups = []
        with (
            mock.patch.object(
                bootstrap, "get_registered_groups", lambda: [tp, moe_tp, pp, single]
            ),
            mock.patch.object(
                bootstrap,
                "get_parallel",
                lambda: SimpleNamespace(tp_size=4, pp_size=2, moe_ep_size=1),
            ),
            mock.patch.object(torch.cuda, "current_device", lambda: "cpu"),
            mock.patch.object(bootstrap, "current_platform", mock.MagicMock()),
            mock.patch.object(
                bootstrap.dist,
                "all_reduce",
                lambda tensor, group: reduced_groups.append(group),
            ),
        ):
            bootstrap._prewarm_nccl()

        # Each distinct device group once; the shared one is not repeated.
        self.assertEqual(len(reduced_groups), 2)
        self.assertEqual(
            {id(g) for g in reduced_groups}, {id(shared), id(pp.device_group)}
        )
        # Every multi-rank coordinator ran all three collectives at several
        # sizes; the single-rank group was left alone.
        for group in (tp, moe_tp, pp):
            kinds = {kind for kind, _ in group.calls}
            self.assertEqual(kinds, {"all_reduce", "all_gather", "reduce_scatter"})
            self.assertGreater(len({n for _, n in group.calls}), 1)
        self.assertEqual(single.calls, [])


if __name__ == "__main__":
    unittest.main()
