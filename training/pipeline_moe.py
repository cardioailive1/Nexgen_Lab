"""Pipeline parallelism for the Axiom MoE: the layers are cut into stages, one stage per group of GPUs, and microbatches flow through.

Layout, with world = pp x ep processes:  stage s = rank // ep, and ep_rank = rank % ep.
  - the `ep` ranks of one stage form the expert-parallel group of that stage (experts of its layers are split across them, all_to_all inside it);
    they also act as data-parallel replicas: each takes its own microbatches, and their dense gradients are averaged (the experts' are not).
  - the same ep_rank in neighbouring stages exchange activations (forward) and their gradients (backward) with send/recv.
Schedule: GPipe. All microbatches go forward, then all go backward in reverse. The idle fraction ("bubble") is (pp - 1) / (m + pp - 1) for m microbatches,
so use m >= 4 x pp. 1F1B (lower activation memory) is NOT built; activation_checkpointing reduces the memory instead.
Text-only, untied embeddings. Each stage has the same loss terms as the whole model: its own layers' balance and z-loss, and the last stage the CE.
Activations travel in float32 (no wire compression).
STATUS: tested on CPU (gloo) against the unsplit model: same loss and same gradients. Never run on GPUs.
"""
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from moe_model import MoETransformer, sync_gradients


def split_layers(n_layers, pp, sizes=None):
    """[(lo, hi)] per stage. Even split, extra layers to the earlier stages, unless `sizes` is given (it must add up to n_layers)."""
    if sizes:
        if len(sizes) != pp or sum(sizes) != n_layers or min(sizes) < 1:
            raise ValueError(f'pp_layers {sizes} must have {pp} entries of at least 1 that add up to {n_layers}')
    else:
        if pp > n_layers:
            raise ValueError(f'{pp} stages for {n_layers} layers')
        base, extra = divmod(n_layers, pp)
        sizes = [base + (1 if i < extra else 0) for i in range(pp)]
    out, lo = [], 0
    for n in sizes:
        out.append((lo, lo + n)); lo += n
    return out


def bubble_fraction(pp, microbatches):
    return (pp - 1) / (microbatches + pp - 1)


class Pipeline:
    """One process's view. Create the groups on EVERY rank in the same order (this constructor does)."""

    def __init__(self, mc, pp, world, rank, sizes=None, device='cpu'):
        if world % pp:
            raise ValueError(f'pp_size ({pp}) must divide the number of processes ({world})')
        self.pp, self.ep, self.rank, self.world, self.device, self.mc = pp, world // pp, rank, world, device, mc
        self.stage, self.er = rank // self.ep, rank % self.ep
        self.ranges = split_layers(mc.n_layers, pp, sizes)
        if mc.n_experts % self.ep:
            raise ValueError(f'n_experts ({mc.n_experts}) must divide evenly by the expert-parallel size ({self.ep}) = processes / pp_size')
        self.ep_groups = [dist.new_group(list(range(s * self.ep, (s + 1) * self.ep))) for s in range(pp)] if world > 1 else [None] * pp
        self.p2p = dist.new_group(list(range(world))) if world > 1 else None      # point-to-point traffic gets its own communicator, apart from the collectives
        self.col_groups = [dist.new_group([e + s * self.ep for s in range(pp)]) for e in range(self.ep)] if world > 1 else [None] * self.ep
        self.ep_group, self.col_group = self.ep_groups[self.stage], self.col_groups[self.er]
        self.first, self.last = self.stage == 0, self.stage == pp - 1
        self.prev = rank - self.ep if not self.first else None
        self.next = rank + self.ep if not self.last else None
        self.model = MoETransformer(mc, ep_size=self.ep, ep_rank=self.er, ep_group=self.ep_group if self.ep > 1 else None, layers=self.ranges[self.stage]).to(device)
        self.saved = []

    # ---- one microbatch forward on this stage -------------------------------------------------
    def _blocks(self, x, cos, sin):
        m, aux, z = self.model, 0.0, 0.0
        for b in m.blocks:
            if self.mc.activation_checkpointing and m.training and torch.is_grad_enabled():
                x, a, zz = checkpoint(b, x, cos, sin, use_reentrant=False)
            else:
                x, a, zz = b(x, cos, sin)
            aux, z = aux + a, z + zz
        return x, aux, z

    def forward_mb(self, ids=None, targets=None, shape=None, amp=None):
        """Returns this stage's CE (last stage only, else None). Saves what backward needs."""
        m, mc = self.model, self.mc
        B, T = shape
        if self.first:
            x_in = None
            x = m.embed(ids)
        else:
            x_in = torch.empty(B, T, mc.d_model, device=self.device)
            dist.recv(x_in, src=self.prev, tag=len(self.saved), group=self.p2p)
            x_in.requires_grad_(True)
            x = x_in
        cos, sin = m._tables(T, self.device)
        with (amp if amp is not None else torch.autocast('cpu', enabled=False)):
            x, aux, z = self._blocks(x, cos, sin)
            local = mc.aux_loss_coef * aux / mc.n_layers + mc.z_loss_coef * z / mc.n_layers
            ce = None
            if self.last:
                logits = m.lm_head(m.norm(x))
                ce = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
        if not self.last:
            dist.send(x.detach().float().contiguous(), dst=self.next, tag=len(self.saved), group=self.p2p)
        self.saved.append({'x_in': x_in, 'out': x, 'local': local, 'ce': ce, 'aux': aux.detach() if torch.is_tensor(aux) else aux})
        return None if ce is None else ce.detach()

    def backward_mb(self, scale):
        """Backward for the OLDEST saved microbatch of the reverse order: call once per microbatch, in reverse order of the forwards."""
        s = self.saved.pop()
        if self.last:
            ((s['ce'] + s['local']) * scale).backward()
        else:
            g = torch.empty_like(s['out'], dtype=torch.float32)
            dist.recv(g, src=self.next, tag=1000 + len(self.saved), group=self.p2p)
            torch.autograd.backward([s['out'], s['local']], [g.to(s['out'].dtype), torch.tensor(scale, device=self.device, dtype=s['local'].dtype)])
        if not self.first:
            dist.send(s['x_in'].grad.float().contiguous(), dst=self.prev, tag=1000 + len(self.saved), group=self.p2p)

    def run_step(self, batches, shape, amp=None):
        """GPipe step. `batches`: list of (ids, targets) per microbatch: only the first stage needs ids and only the last needs targets (others may pass None).
        shape = (batch, seq) of every microbatch. Returns the mean CE over microbatches on the last stage, else None.
        Gradients are left on the parameters, averaged over microbatches (call sync() and grad_norm_clip() next)."""
        m = len(batches)
        ces = []
        self.model.train()
        for ids, tg in batches:
            ces.append(self.forward_mb(ids=ids, targets=tg, shape=shape, amp=amp))
        for _ in range(m):
            self.backward_mb(1.0 / m)
        return (sum(float(c) for c in ces) / m) if self.last else None

    def sync(self):
        """Dense gradients averaged over this stage's data-parallel replicas; expert gradients scaled (their rows already came from every replica)."""
        sync_gradients(self.model, self.ep, group=self.ep_group)

    def grad_norm_clip(self, max_norm):
        """Clip by the norm of the whole pipeline's gradient, identical on every rank. Dense weights are replicated inside a stage (counted once, then summed over
        stages); expert weights are different on every rank (summed over all ranks)."""
        ex_ids = {id(p) for p in self.model.expert_params()}
        dense, experts = torch.zeros((), device=self.device), torch.zeros((), device=self.device)
        for p in self.model.parameters():
            if p.grad is None:
                continue
            sq = p.grad.float().pow(2).sum()
            if id(p) in ex_ids:
                experts = experts + sq
            else:
                dense = dense + sq
        if self.world > 1:
            dist.all_reduce(experts)                                          # every rank holds different experts
            dist.all_reduce(dense, group=self.col_group)                      # this column's stages hold different dense weights; replicas inside a stage are equal
        total = (dense + experts).sqrt()
        if torch.isfinite(total) and max_norm and float(total) > max_norm:
            c = max_norm / (float(total) + 1e-6)
            for p in self.model.parameters():
                if p.grad is not None:
                    p.grad.mul_(c)
        return total

    @torch.no_grad()
    def eval_batches(self, batches, shape):
        """Mean CE over the microbatches (forward only); the value is returned on every rank."""
        self.model.eval()
        B, T = shape
        tot = torch.zeros((), device=self.device)
        for ei, (ids, tg) in enumerate(batches):
            if self.first:
                x = self.model.embed(ids)
            else:
                x = torch.empty(B, T, self.mc.d_model, device=self.device)
                dist.recv(x, src=self.prev, tag=5000 + ei, group=self.p2p)
            cos, sin = self.model._tables(T, self.device)
            x, _, _ = self._blocks(x, cos, sin)
            if self.last:
                lg = self.model.lm_head(self.model.norm(x))
                tot = tot + F.cross_entropy(lg.float().view(-1, lg.shape[-1]), tg.reshape(-1), ignore_index=-100)
            else:
                dist.send(x.float().contiguous(), dst=self.next, tag=5000 + ei, group=self.p2p)
        v = tot / len(batches)
        if self.world > 1:
            dist.all_reduce(v)
            v = v / self.ep                                                   # only the last stage's ranks contributed, ep of them
        return float(v)
