# SPDX-License-Identifier: Apache-2.0
"""RBLN block transfer on a real NPU.

``test_rbln_kv_ops.py`` pins the chunk layout with CPU tensors, which never
exercises the device dispatch: the HND path's host staging buffer and the MLA
path's device staging buffer only diverge from the CPU behaviour once the
paged KV lives on ``rbln``. These tests store from device-resident paged KV
into host chunks and retrieve them into a zeroed device cache, then compare
both the chunks and the restored cache against the CPU result.

The paged KV must really be on the device. torch-rbln allocates device memory
lazily and keeps a tensor made with ``.to("rbln")`` host-latest, so a
transfer over it is served from the host copy and never crosses to the NPU.
The tests therefore bind each paged layer's device memory up front, as a
vLLM-RBLN device-tensor KV cache is, and run the transfer under
``torch.rbln.explain()`` to fail if any copy is served on the host instead.

They skip unless ``torch.rbln`` reports a usable NPU, so they run only on the
``rbln-mp-test`` Buildkite lane.
"""

# Standard
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.client.transfer_context.base import (
    gather_paged_kv_to_cpu,
    scatter_cpu_to_paged_kv,
)
from lmcache.v1.common.ops_types import PageBufferShapeDesc
from lmcache.v1.platform.devices.rbln import RblnDeviceSpec
from lmcache.v1.platform.devices.rbln.device_ops import RblnDeviceOps
from lmcache.v1.platform.devices.rbln.kv_ops import (
    gather_blocks_to_chunk_mla,
    scatter_chunk_to_blocks_mla,
)
import lmcache.lmcache_native as lmcache_native

EngineKVFormat = lmcache_native.EngineKVFormat
TransferDirection = lmcache_native.TransferDirection

NUM_LAYERS = 2
NUM_BLOCKS = 8
NUM_HEADS = 2
BLOCK_SIZE = 4
HEAD_SIZE = 8
MLA_HEAD_SIZE = 16
BLOCKS_PER_CHUNK = 2
CHUNK_TOKENS = BLOCKS_PER_CHUNK * BLOCK_SIZE
DTYPE = torch.bfloat16

pytestmark = [
    pytest.mark.rbln,
    pytest.mark.skipif(
        not RblnDeviceSpec().is_available(), reason="RBLN NPU is required"
    ),
]


def _shape_desc(kv_size: int, num_heads: int, head_size: int) -> PageBufferShapeDesc:
    """Descriptor for ``NUM_LAYERS`` x ``NUM_BLOCKS`` paged layers."""
    desc = PageBufferShapeDesc()
    desc.kv_size = kv_size
    desc.nl = NUM_LAYERS
    desc.nb = NUM_BLOCKS
    desc.bs = BLOCK_SIZE
    desc.nh = num_heads
    desc.hs = head_size
    desc.element_size = DTYPE.itemsize
    return desc


def _bound_device_tensor(source: torch.Tensor) -> torch.Tensor:
    """Copy ``source`` into a new ``rbln:0`` tensor with bound device memory."""
    tensor = torch.empty(source.shape, dtype=source.dtype, device="rbln:0")
    torch.rbln.bind_device_memory(tensor)
    tensor.copy_(source)
    return tensor


def _used_per_chiplet() -> list[int]:
    """Bytes of device memory in use on each chiplet of ``rbln:0``."""
    info = torch.rbln.mem_get_info_per_chiplet(0)
    chiplets = torch.rbln.get_device_properties("rbln:0").num_chiplet
    return [info[f"npu.0.chiplet.{c}.used"] for c in range(chiplets)]


def _on_new_thread(fn: Callable[[], None]) -> None:
    """Run ``fn`` on a thread that has not staged anything yet."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(fn).result()


def _transfer(
    layers: list[torch.Tensor],
    chunks: list[torch.Tensor],
    direction: TransferDirection,
    engine_kv_format: EngineKVFormat,
    shape_desc: PageBufferShapeDesc,
) -> None:
    """Move every block between ``layers`` and ``chunks``."""
    RblnDeviceOps().multi_layer_block_kv_transfer(
        layers,
        chunks,
        list(range(NUM_BLOCKS)),
        layers[0].device,
        direction,
        shape_desc,
        CHUNK_TOKENS,
        engine_kv_format,
        0,
    )


def _assert_device_round_trip(
    layer_shape: tuple[int, ...],
    chunk_shape: tuple[int, ...],
    engine_kv_format: EngineKVFormat,
    shape_desc: PageBufferShapeDesc,
) -> None:
    """Store and retrieve on ``rbln:0`` and compare against the CPU path."""
    torch.manual_seed(7)
    cpu_layers = [torch.randn(layer_shape, dtype=DTYPE) for _ in range(NUM_LAYERS)]
    num_chunks = NUM_BLOCKS // BLOCKS_PER_CHUNK

    expected_chunks = [torch.zeros(chunk_shape, dtype=DTYPE) for _ in range(num_chunks)]
    _transfer(
        cpu_layers,
        expected_chunks,
        TransferDirection.D2H,
        engine_kv_format,
        shape_desc,
    )

    device_layers = [_bound_device_tensor(layer) for layer in cpu_layers]
    restored = [_bound_device_tensor(torch.zeros_like(layer)) for layer in cpu_layers]
    torch.rbln.synchronize()
    chunks = [torch.zeros(chunk_shape, dtype=DTYPE) for _ in range(num_chunks)]
    with torch.rbln.explain() as region:
        _transfer(
            device_layers, chunks, TransferDirection.D2H, engine_kv_format, shape_desc
        )
        torch.rbln.synchronize()
        _transfer(restored, chunks, TransferDirection.H2D, engine_kv_format, shape_desc)
        torch.rbln.synchronize()
    assert region.verdict()["clean"], region.report()

    for chunk, expected in zip(chunks, expected_chunks, strict=True):
        assert torch.equal(chunk, expected)
    for layer, expected in zip(restored, cpu_layers, strict=True):
        assert torch.equal(layer.cpu(), expected)


def test_hnd_round_trip_on_device() -> None:
    """The 6-D HND cache survives store and retrieve on a real NPU."""
    _assert_device_round_trip(
        (NUM_BLOCKS, 2, NUM_HEADS, 1, BLOCK_SIZE, HEAD_SIZE),
        (2, NUM_LAYERS, CHUNK_TOKENS, NUM_HEADS * HEAD_SIZE),
        EngineKVFormat.NL_X_NB_TWO_NH_ONE_BS_HS,
        _shape_desc(kv_size=2, num_heads=NUM_HEADS, head_size=HEAD_SIZE),
    )


def test_kv_first_hnd_round_trip_on_device() -> None:
    """The K/V-first 6-D HND cache survives store and retrieve on a real NPU."""
    _assert_device_round_trip(
        (2, NUM_BLOCKS, NUM_HEADS, 1, BLOCK_SIZE, HEAD_SIZE),
        (2, NUM_LAYERS, CHUNK_TOKENS, NUM_HEADS * HEAD_SIZE),
        EngineKVFormat.NL_X_TWO_NB_NH_ONE_BS_HS,
        _shape_desc(kv_size=2, num_heads=NUM_HEADS, head_size=HEAD_SIZE),
    )


def test_hnd_gather_scatter_on_device() -> None:
    """The raw 6-D cache round-trips through MP gather/scatter on a real NPU.

    Adds the link the round trips above skip: ``gather_paged_kv_to_cpu`` /
    ``scatter_cpu_to_paged_kv`` detect vLLM-RBLN's ``[NB, 2, NH, 1, BS, HS]``
    as its own format and dispatch to ``RblnDeviceOps``. The chunks must match
    ``RblnDeviceOps`` run on the same KV on the CPU.
    """
    torch.manual_seed(13)
    cpu_layers = [
        torch.randn((NUM_BLOCKS, 2, NUM_HEADS, 1, BLOCK_SIZE, HEAD_SIZE), dtype=DTYPE)
        for _ in range(NUM_LAYERS)
    ]
    expected = [
        torch.zeros((2, NUM_LAYERS, CHUNK_TOKENS, NUM_HEADS * HEAD_SIZE), dtype=DTYPE)
        for _ in range(NUM_BLOCKS // BLOCKS_PER_CHUNK)
    ]
    _transfer(
        cpu_layers,
        expected,
        TransferDirection.D2H,
        EngineKVFormat.NL_X_NB_TWO_NH_ONE_BS_HS,
        _shape_desc(kv_size=2, num_heads=NUM_HEADS, head_size=HEAD_SIZE),
    )

    block_ids = list(range(NUM_BLOCKS))
    paged = {f"layer.{i}": _bound_device_tensor(t) for i, t in enumerate(cpu_layers)}
    restored = {
        name: _bound_device_tensor(torch.zeros_like(t))
        for name, t in zip(paged, cpu_layers, strict=True)
    }
    torch.rbln.synchronize()
    with torch.rbln.explain() as region:
        chunks = gather_paged_kv_to_cpu(paged, block_ids, BLOCKS_PER_CHUNK)
        torch.rbln.synchronize()
        scatter_cpu_to_paged_kv(restored, block_ids, chunks, BLOCKS_PER_CHUNK)
        torch.rbln.synchronize()
    assert region.verdict()["clean"], region.report()

    for chunk, want in zip(chunks, expected, strict=True):
        assert torch.equal(chunk, want)
    for layer, want in zip(restored.values(), cpu_layers, strict=True):
        assert torch.equal(layer.cpu(), want)


def test_mla_round_trip_on_device() -> None:
    """The MLA cache survives store and retrieve on a real NPU."""
    _assert_device_round_trip(
        (NUM_BLOCKS, BLOCK_SIZE, MLA_HEAD_SIZE),
        (NUM_LAYERS, CHUNK_TOKENS, MLA_HEAD_SIZE),
        EngineKVFormat.NL_X_NB_BS_HS,
        _shape_desc(kv_size=1, num_heads=1, head_size=MLA_HEAD_SIZE),
    )


@pytest.mark.parametrize("store", [True, False], ids=["store", "retrieve"])
def test_mla_staging_is_spread_across_the_chiplets(store: bool) -> None:
    """A thread's first MLA transfer stages on every chiplet, not on chiplet 0.

    The staging buffer is as large as the chunk. Left to the default
    placement, a store puts all of it on chiplet 0. A retrieve on a thread that
    has not stored fills it from the host, which leaves it in the runtime's
    host mirror, so the fan-out reads from host memory. Six layers over four
    chiplets also covers layer slices of unequal size.
    """
    if torch.rbln.get_device_properties("rbln:0").num_chiplet < 2:
        pytest.skip("needs an NPU with more than one chiplet")
    torch.manual_seed(17)
    num_layers, block_size, head_size = 6, 2048, 4096
    cpu_layers = [
        torch.randn((2, block_size, head_size), dtype=DTYPE) for _ in range(num_layers)
    ]
    paged = [_bound_device_tensor(layer) for layer in cpu_layers]
    chunk = torch.randn((num_layers, block_size, head_size), dtype=DTYPE)
    torch.rbln.synchronize()
    # Return the staging of earlier tests' threads, so this one allocates anew.
    torch.rbln.empty_cache()
    before = _used_per_chiplet()

    def transfer() -> None:
        if store:
            gather_blocks_to_chunk_mla(paged, [1], chunk)
        else:
            scatter_chunk_to_blocks_mla(paged, [1], chunk)
        torch.rbln.synchronize()

    _on_new_thread(transfer)

    grown = [after - b for after, b in zip(_used_per_chiplet(), before, strict=True)]
    staging_bytes = chunk.numel() * chunk.element_size()
    assert all(g > 0 for g in grown), grown
    assert grown[0] < staging_bytes // 2, grown
    if store:
        assert torch.equal(chunk, torch.stack([layer[1] for layer in cpu_layers]))
    else:
        assert torch.equal(torch.stack([layer[1].cpu() for layer in paged]), chunk)


def test_mla_round_trip_without_placement_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A torch-rbln without ``set_device_alloc`` still moves MLA KV exactly.

    torch-rbln releases before 0.12.1a0 cannot place the staging buffer, so
    it keeps the default placement.
    """
    monkeypatch.delattr(torch.rbln, "set_device_alloc")
    torch.manual_seed(19)
    cpu_layers = [
        torch.randn((NUM_BLOCKS, BLOCK_SIZE, MLA_HEAD_SIZE), dtype=DTYPE)
        for _ in range(NUM_LAYERS)
    ]
    paged = [_bound_device_tensor(layer) for layer in cpu_layers]
    restored = [_bound_device_tensor(torch.zeros_like(layer)) for layer in cpu_layers]
    chunk = torch.zeros((NUM_LAYERS, CHUNK_TOKENS, MLA_HEAD_SIZE), dtype=DTYPE)
    block_ids = list(range(BLOCKS_PER_CHUNK))

    def round_trip() -> None:
        gather_blocks_to_chunk_mla(paged, block_ids, chunk)
        scatter_chunk_to_blocks_mla(restored, block_ids, chunk)
        torch.rbln.synchronize()

    _on_new_thread(round_trip)

    for layer, want in zip(restored, cpu_layers, strict=True):
        assert torch.equal(layer[:BLOCKS_PER_CHUNK].cpu(), want[:BLOCKS_PER_CHUNK])
