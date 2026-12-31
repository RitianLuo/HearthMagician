"""Single-node synchronous PPO. Only small summaries cross ranks, never trajectories."""
from collections import defaultdict
from contextlib import contextmanager
from datetime import timedelta
import os
import sys
import traceback

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


class Trajectory(torch.nn.Module):
    """Route the learner's custom forward through DDP without changing checkpoint keys."""
    def __init__(self, model):
        super().__init__()
        self.net = model

    def forward(self, *inputs, **kwargs):
        return self.net.forward_game_trajectory(*inputs, **kwargs)


@contextmanager
def launch(args):
    size = int(os.environ.get("WORLD_SIZE", 1))
    if size < 2 or int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != size:
        raise ValueError("--ddp needs torchrun --standalone --nproc-per-node=N (N >= 2 cards) on one node")
    if args.rollout_seeds % size or args.batch_games % size:
        raise ValueError(f"DDP needs global --rollout-seeds and --batch-games divisible by the {size} ranks")
    if args.expand_vocab_embeddings:
        raise ValueError("DDP supports PPO without vocabulary expansion")
    if args.omniscient_critic and args.batch_mode != "decisions":
        raise ValueError("DDP supports the private critic only with --batch-mode decisions")
    if args.port:
        raise ValueError("Use --port 0 so each rank can allocate its own inference ports")
    rank = int(os.environ["LOCAL_RANK"])
    if args.device == "cuda":
        torch.cuda.set_device(rank)
        args.device = f"cuda:{rank}"
        backend = "nccl"
    elif args.device == "cpu":
        backend = "gloo"
    else:
        raise ValueError("Use --device cuda (automatic local rank) or cpu")
    dist.init_process_group(backend, timeout=timedelta(minutes=30))
    try:
        yield Team(rank, args.device, size)
    except Exception:
        # destroy_process_group waits for the other ranks, and they wait for this one: say what is wrong and end at once.
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    finally:
        dist.destroy_process_group()


class Team:
    def __init__(self, rank, device, size=2):
        self.rank, self.device, self.size = rank, device, size

    def wrap(self, model):
        ids = [self.rank] if self.device != "cpu" else None
        # Static card tables are identical; optional and frozen heads need unused detection.
        return DistributedDataParallel(Trajectory(model), device_ids=ids, broadcast_buffers=False,
                                       find_unused_parameters=True)

    def shard(self, plan):
        """Split each contiguous opponent range over the ranks. The seeds left over by the division go to the ranks in
        turn, continuing where the previous range stopped, so the ranks end up at most one seed apart."""
        offset = 0
        for name, n, history in plan:
            counts = [n // self.size] * self.size
            for extra in range(n % self.size):
                counts[(offset + extra) % self.size] += 1
            start = sum(counts[:self.rank])
            stop = start + counts[self.rank]
            if stop > start:
                yield offset + start, name, stop - start, history[start:stop] if history else None
            offset += n

    def collect(self, results, pool, before, elapsed, count, decisions):
        # The same global opponent draw was made on every rank. Merge only its increments.
        increments = [(entry[1]-w, entry[2]-n) for entry, (w, n) in zip(pool, before)]
        parts = [None] * self.size
        dist.all_gather_object(parts, (dict(results), increments, elapsed, count, decisions))
        combined = defaultdict(list)
        for values, *_ in parts:
            for k, v in values.items():
                combined[k].extend(v)
        for i, (entry, (w, n)) in enumerate(zip(pool, before)):
            entry[1] = w + sum(p[1][i][0] for p in parts)
            entry[2] = n + sum(p[1][i][1] for p in parts)
        counts = [p[3] for p in parts]
        return combined, max(p[2] for p in parts), min(counts), sum(counts), sum(p[4] for p in parts)

    def batch(self, adv, values, teachers, normalize, private=0):
        """Match a concatenated minibatch despite unequal policy rows, value weights (the value and auxiliary
        losses are weighted means), teacher rows and privileged-critic rows (scales: one per count, in that order)."""
        x = adv.detach().double()
        local = x.new_tensor([x.numel(), values, teachers, private])
        stats = torch.cat((local, x.sum().view(1), x.square().sum().view(1)))
        dist.all_reduce(stats)
        n, _, _, _, total, squares = stats.unbind()
        mean = total / n.clamp_min(1)
        std = ((squares - total * mean).clamp_min(0) / (n-1).clamp_min(1)).sqrt()
        if normalize:
            adv = torch.where(n > 1, (adv - mean.float()) / (std.float() + 1e-8), adv)
        # DDP averages gradients. Undo that factor before weighting each local mean.
        scales = (self.size * local / stats[:4].clamp_min(1)).float()
        return adv, scales, mean, std

    def decision_counts(self, policy, total):
        """All ranks' policy rows, and the fewest rows on any rank (decision-level minibatches)."""
        summed = torch.tensor([policy], device=self.device, dtype=torch.float64)
        least = torch.tensor([total], device=self.device, dtype=torch.float64)
        dist.all_reduce(summed)
        dist.all_reduce(least, op=dist.ReduceOp.MIN)
        return int(summed.item()), int(least.item())

    def sum_counts(self, rows):
        """Elementwise sum of a list of integer lists over ranks."""
        t = torch.tensor(rows, device=self.device, dtype=torch.float64)
        dist.all_reduce(t)
        return [[int(v) for v in row] for row in t.tolist()]

    def sum_floats(self, values):
        """Elementwise sum of a flat float list or array over ranks."""
        t = torch.tensor(list(values), device=self.device, dtype=torch.float64)
        dist.all_reduce(t)
        return t.tolist()

    def reduce_epoch(self, updates):
        # Loss metrics have already been multiplied by the corresponding per-rank scale.
        keys = list(updates[0])
        data = torch.tensor([[u[k] for k in keys] for u in updates], device=self.device, dtype=torch.float64)
        dist.all_reduce(data)
        for i, key in enumerate(keys):
            if not key.endswith("_steps"):
                data[:, i] /= self.size
        for u, row in zip(updates, data.tolist()):
            u.update(zip(keys, row))

    def capture_rng(self):
        self.rng_states = [None] * self.size
        cuda = torch.cuda.get_rng_state(self.device) if self.device != "cpu" else None
        dist.all_gather_object(self.rng_states, (torch.get_rng_state(), cuda))

    def sync(self):
        dist.barrier()

    def sum_tensor(self, tensor):
        dist.all_reduce(tensor)
        return tensor

    def average_gradients(self, model):
        """What DDP does after backward, for gradients accumulated without it: the mean over ranks. A parameter no
        rank has a gradient for keeps None, so the optimizer leaves it alone."""
        params = [p for p in model.parameters() if p.requires_grad]
        used = torch.tensor([p.grad is not None for p in params], device=self.device, dtype=torch.int32)
        dist.all_reduce(used, op=dist.ReduceOp.MAX)
        params = [p for p, any_rank in zip(params, used.tolist()) if any_rank]
        if not params:
            return
        flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in params])
        dist.all_reduce(flat)
        flat /= self.size
        for p, part in zip(params, flat.split([p.numel() for p in params])):
            p.grad = part.view_as(p).clone()

    def max_floats(self, values):
        """Elementwise maximum of a flat float list over ranks."""
        t = torch.tensor(list(values), device=self.device, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return t.tolist()

    def peak(self, gb):
        t = torch.tensor(gb, device=self.device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return round(t.item(), 2)

