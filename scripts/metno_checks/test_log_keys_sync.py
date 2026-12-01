"""Loss logging must not deadlock when ranks have different loss keys (CPU, 2 processes).

p01 (c0zh26en, k5dl97ka) hung on 2 nodes: on one rank the MEPS Haar energy loss returned
early ("no template cell near any data point", a spoofed window outside the MEPS area), so
its ..._log10ratio_L* keys were missing there. prepare_losses_for_logging() runs one
all_reduce per key: that rank ran fewer all_reduces, went on to the next step (FSDP
all-gather) while the others waited in the next all_reduce -> NCCL timeout.

Checks (gloo, 2 ranks, rank 1 lacks a key in one logged step):
  1. old code: the collectives get out of step (error or timeout within 20 s)
  2. new code: both ranks return the same keys; the missing value is NaN; shared keys are
     averaged as before; a spread that is None everywhere is not logged
"""
import datetime
import math
import os
import sys
from collections import defaultdict

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import weathergen.utils.train_logger as tl
from weathergen.train.utils import flatten_dict


def avg(x):  # gloo has no ReduceOp.AVG
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return (x / dist.get_world_size()).cpu()


def hist(rank):
    h0 = {"MEPS": {"mse": {"avg": 1.0 + rank}, "energy_log10ratio_L0": {"avg": 0.1}}}
    h1 = {"MEPS": {"mse": {"avg": 3.0 + rank}}}
    if rank == 0:  # rank 0 has the energy key in step 1 too, rank 1 not (early return)
        h1["MEPS"]["energy_log10ratio_L0"] = {"avg": 0.2}
    return [h0, h1]


def old_prepare(losses_hist):
    out = defaultdict(list)
    for d in losses_hist:
        for k, v in flatten_dict(d).items():
            out[k].append(avg(torch.tensor(float(v))).item())
    return out


def run(rank, mode, port, q):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    dist.init_process_group("gloo", rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=20))
    try:
        if mode == "old":
            old_prepare(hist(rank))
            # one more collective, as the next training step would do
            x = torch.ones(5 if rank == 1 else 1)
            dist.all_reduce(x)
            q.put((rank, "no error"))
        else:
            tl.ddp_average = avg
            stddev = [{"MEPS": {"stddev_avg": None}}, {"MEPS": {"stddev_avg": None}}]
            _, losses, sd = tl.prepare_losses_for_logging(
                [torch.tensor(1.0)], hist(rank), stddev
            )
            q.put((rank, {k: v for k, v in losses.items()}, dict(sd)))
    except Exception as e:  # noqa: BLE001
        q.put((rank, f"error: {type(e).__name__}"))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:  # noqa: BLE001
            pass


def launch(mode, port):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=run, args=(r, mode, port, q)) for r in range(2)]
    [p.start() for p in ps]
    [p.join(60) for p in ps]
    for p in ps:
        if p.is_alive():
            p.terminate()
    res = []
    while not q.empty():
        res.append(q.get())
    return sorted(res, key=lambda r: r[0])


if __name__ == "__main__":
    old = launch("old", 29531)
    print("old:", old)
    assert len(old) < 2 or any("error" in str(r[1]) and "no error" not in str(r[1]) for r in old), (
        "expected the old code to fail with mismatched keys"
    )
    print("1. old code: collectives out of step -> error / hang (as on Jupiter)")

    new = launch("new", 29533)
    assert len(new) == 2, new
    (_, l0, s0), (_, l1, s1) = new
    print("new rank 0:", l0)
    print("new rank 1:", l1)
    assert list(l0) == list(l1), "keys differ between ranks"
    k = "MEPS.energy_log10ratio_L0.avg"
    assert len(l0[k]) == 2 and math.isnan(l0[k][1]) and math.isnan(l1[k][1])
    assert abs(l0[k][0] - 0.1) < 1e-6
    assert l0["MEPS.mse.avg"] == [1.5, 3.5] == l1["MEPS.mse.avg"]
    assert s0 == {} and s1 == {}, (s0, s1)
    print("2. new code: same keys on both ranks, missing value NaN, shared keys averaged")
    print("OK")
    sys.exit(0)
