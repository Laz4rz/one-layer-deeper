"""Direct recurrent/implicit Transformer comparison families.

The evaluator supplies conditional input tokens only.  Every family returns
ordinary vocabulary logits over those positions; the evaluator owns the
answer labels and target-position gathering.  There is deliberately no
diffusion canvas, corruption process, sampler, or answer extractor here.
"""

from __future__ import annotations

import math
import random

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from benchmark import (
    ModelSpec,
    OptimizerBundle,
    OptimizerSpec,
    Submission,
    TokenLossBatch,
    assert_model_state,
)


# Experiment-facing knobs.  The comparison runner overrides these before
# calling build_model/build_optimizer; a copied submission remains standalone.
MODEL_FAMILY = "fixed_loop"
D_MODEL = 256
NUM_HEADS = 8
PHYSICAL_BLOCKS = 2
TRAIN_RECURRENCE = 4
INFERENCE_RECURRENCE = 4
MAX_RECURRENCE = 32
MLP_RATIO = 4

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.03
BETAS = (0.9, 0.98)
ADAM_EPS = 1e-6
WARMUP_STEPS = 10
MAX_STEPS = 1000
LR_MIN_FACTOR = 0.1
TRAIN_BATCH_SIZE = 512
EVAL_BATCH_SIZE = 512

ACT_THRESHOLD = 0.99
ACT_PONDER_WEIGHT = 1e-3
DEQ_TOLERANCE = 1e-3
DEQ_DAMPING = 0.5
DEQ_BACKWARD_STEPS = 12
DEQ_RESIDUAL_SCALE = 0.5
DT_PROGRESSIVE_WEIGHT = 0.5
HUGINN_BACKPROP_STEPS = 4
HUGINN_LATENT_STD = 0.02
HUGINN_DEPTH_SIGMA = 0.35


class Config:
    def __init__(self, vocab_size: int, max_seq_len: int) -> None:
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len


class RMSNorm(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight)


class Block(nn.Module):
    """Bidirectional pre-norm Transformer block with residual connections."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("D_MODEL must be divisible by NUM_HEADS")
        self.width = width
        self.heads = heads
        self.attention_norm = RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.mixer_norm = RMSNorm(width)
        self.up = nn.Linear(width, MLP_RATIO * width)
        self.down = nn.Linear(MLP_RATIO * width, width)

    def forward(self, x: Tensor, attention_mask: Tensor | None) -> Tensor:
        residual = x
        normalized = self.attention_norm(x)
        batch, length, _ = normalized.shape
        q, k, v = self.qkv(normalized).chunk(3, dim=-1)
        q = q.view(batch, length, self.heads, -1).transpose(1, 2)
        k = k.view(batch, length, self.heads, -1).transpose(1, 2)
        v = v.view(batch, length, self.heads, -1).transpose(1, 2)
        mask = None
        if attention_mask is not None:
            if attention_mask.shape == (batch, length):
                mask = attention_mask[:, None, None, :]
            elif attention_mask.shape == (batch, length, length):
                mask = attention_mask[:, None, :, :]
            else:
                raise ValueError("invalid attention_mask shape")
            mask = mask.to(device=x.device, dtype=torch.bool)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        attended = attended.transpose(1, 2).contiguous().view(batch, length, self.width)
        x = residual + self.out(attended)
        return x + self.down(F.gelu(self.up(self.mixer_norm(x))))


class BlockGroup(nn.Module):
    def __init__(self, count: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(Block(D_MODEL, NUM_HEADS) for _ in range(count))

    def forward(self, x: Tensor, attention_mask: Tensor | None) -> Tensor:
        for block in self.blocks:
            x = block(x, attention_mask)
        return x


class RecallAdapter(nn.Module):
    """Mix recurrent state with an untouched copy of the input embedding."""

    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(2 * D_MODEL, D_MODEL)

    def forward(self, state: Tensor, embedded_input: Tensor) -> Tensor:
        return self.projection(torch.cat((state, embedded_input), dim=-1))


def loop_signal(step: int, x: Tensor) -> Tensor:
    """Parameter-free Universal-Transformer-style recurrence signal."""

    half = max(1, x.shape[-1] // 2)
    frequencies = torch.exp(
        -math.log(10_000.0)
        * torch.arange(half, device=x.device, dtype=torch.float32)
        / max(1, half - 1)
    )
    phase = float(step + 1) * frequencies
    signal = torch.cat((phase.sin(), phase.cos()))[: x.shape[-1]]
    return signal.to(dtype=x.dtype)[None, None, :]


def _masked_mean(value: Tensor, mask: Tensor) -> Tensor:
    weights = mask.to(dtype=value.dtype)
    return (value * weights).sum() / weights.sum().clamp_min(1)


class DirectModel(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.config = Config(spec.vocab_size, spec.max_seq_len)
        self.inference_recurrence = INFERENCE_RECURRENCE
        self.token_embedding = nn.Embedding(spec.vocab_size, D_MODEL)
        self.position_embedding = nn.Embedding(spec.max_seq_len, D_MODEL)
        self.final_norm = RMSNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, spec.vocab_size, bias=False)
        self.head.weight = self.token_embedding.weight
        self.last_backward_nfe = 0

    @property
    def num_loops(self) -> int:
        return int(self.inference_recurrence)

    def embed(self, input_ids: Tensor) -> Tensor:
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        return self.token_embedding(input_ids) + self.position_embedding(positions)

    def project(self, state: Tensor) -> Tensor:
        return self.head(self.final_norm(state))


class FeedForwardModel(DirectModel):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        self.core = BlockGroup(PHYSICAL_BLOCKS)

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None):
        state = self.core(self.embed(input_ids), attention_mask)
        auxiliary = {
            "family": "feedforward",
            "dense_block_evaluations": PHYSICAL_BLOCKS,
            "logical_block_evaluations": float(PHYSICAL_BLOCKS),
        }
        return self.project(state), auxiliary


class FixedLoopModel(DirectModel):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        self.core = BlockGroup(PHYSICAL_BLOCKS)

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None):
        state = self.embed(input_ids)
        steps = TRAIN_RECURRENCE if self.training else self.inference_recurrence
        for step in range(int(steps)):
            state = self.core(state + loop_signal(step, state), attention_mask)
        block_evals = int(steps) * PHYSICAL_BLOCKS
        return self.project(state), {
            "family": "fixed_loop",
            "recurrence_steps": int(steps),
            "dense_block_evaluations": block_evals,
            "logical_block_evaluations": float(block_evals),
        }


class ACTModel(DirectModel):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        self.core = BlockGroup(PHYSICAL_BLOCKS)
        self.halt_norm = RMSNorm(D_MODEL)
        self.halt = nn.Linear(D_MODEL, 1)
        nn.init.constant_(self.halt.bias, -1.0)

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None):
        state = self.embed(input_ids)
        valid = (
            attention_mask.bool()
            if attention_mask is not None and attention_mask.ndim == 2
            else torch.ones(state.shape[:2], dtype=torch.bool, device=state.device)
        )
        cap = TRAIN_RECURRENCE if self.training else self.inference_recurrence
        cap = min(int(cap), MAX_RECURRENCE)
        halting = torch.zeros(state.shape[:2], device=state.device, dtype=state.dtype)
        updates = torch.zeros_like(halting)
        weighted_state = torch.zeros_like(state)
        dense_steps = 0
        for step in range(cap):
            running = valid & (halting < ACT_THRESHOLD)
            if not bool(running.any()):
                break
            transformed = self.core(state + loop_signal(step, state), attention_mask)
            probability = torch.sigmoid(self.halt(self.halt_norm(transformed))).squeeze(-1)
            newly_halted = running & ((halting + probability) >= ACT_THRESHOLD)
            continuing = running & ~newly_halted
            update_weight = torch.where(
                newly_halted,
                1.0 - halting,
                torch.where(continuing, probability, torch.zeros_like(probability)),
            )
            halting = halting + update_weight
            updates = updates + running.to(updates.dtype)
            weighted_state = weighted_state + update_weight[..., None] * transformed
            state = torch.where(running[..., None], transformed, state)
            dense_steps += 1
        remainder = torch.where(valid, 1.0 - halting, torch.zeros_like(halting))
        weighted_state = weighted_state + remainder[..., None] * state
        ponder = _masked_mean(updates + remainder, valid)
        mean_updates = _masked_mean(updates, valid)
        return self.project(weighted_state), {
            "family": "ut_act",
            "ponder_cost": ponder,
            "mean_token_updates": mean_updates.detach(),
            "dense_recurrence_steps": dense_steps,
            "dense_block_evaluations": dense_steps * PHYSICAL_BLOCKS,
            "logical_block_evaluations": float(mean_updates.detach()) * PHYSICAL_BLOCKS,
            "halted_fraction": float((halting[valid] >= ACT_THRESHOLD).float().mean()),
        }


class DeepThinkingModel(DirectModel):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        self.recall = RecallAdapter()
        self.core = BlockGroup(PHYSICAL_BLOCKS)

    def iterate(
        self,
        state: Tensor,
        embedded_input: Tensor,
        attention_mask: Tensor | None,
        count: int,
    ) -> Tensor:
        for _ in range(count):
            state = self.core(self.recall(state, embedded_input), attention_mask)
        return state

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None):
        embedded = self.embed(input_ids)
        if not self.training:
            steps = min(int(self.inference_recurrence), MAX_RECURRENCE)
            state = self.iterate(embedded, embedded, attention_mask, steps)
            return self.project(state), {
                "family": "deep_thinking_recall",
                "recurrence_steps": steps,
                "dense_block_evaluations": steps * PHYSICAL_BLOCKS,
                "logical_block_evaluations": float(steps * PHYSICAL_BLOCKS),
            }

        maximum = max(1, int(TRAIN_RECURRENCE))
        n = random.randrange(maximum)
        k = random.randint(1, maximum - n)
        with torch.no_grad():
            progressive_state = self.iterate(embedded, embedded, attention_mask, n)
        progressive_state = self.iterate(
            progressive_state.detach(), embedded, attention_mask, k
        )
        full_state = self.iterate(embedded, embedded, attention_mask, maximum)
        return self.project(full_state), {
            "family": "deep_thinking_recall",
            "progressive_logits": self.project(progressive_state),
            "ipt_n": n,
            "ipt_k": k,
            "recurrence_steps": maximum,
            "dense_block_evaluations": (maximum + n + k) * PHYSICAL_BLOCKS,
            "logical_block_evaluations": float((maximum + n + k) * PHYSICAL_BLOCKS),
        }


class HuginnModel(DirectModel):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        self.prelude = Block(D_MODEL, NUM_HEADS)
        self.recall = RecallAdapter()
        self.core = BlockGroup(PHYSICAL_BLOCKS)
        self.coda = Block(D_MODEL, NUM_HEADS)

    def sampled_depth(self) -> int:
        center = math.log(max(1.0, float(TRAIN_RECURRENCE)))
        rate = math.exp(random.gauss(center, HUGINN_DEPTH_SIGMA))
        return max(1, min(MAX_RECURRENCE, int(torch.poisson(torch.tensor(rate)).item())))

    def core_step(
        self, state: Tensor, embedded: Tensor, attention_mask: Tensor | None
    ) -> Tensor:
        return self.core(self.recall(state, embedded), attention_mask)

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None):
        embedded = self.prelude(self.embed(input_ids), attention_mask)
        state = embedded + HUGINN_LATENT_STD * torch.randn_like(embedded)
        steps = self.sampled_depth() if self.training else int(self.inference_recurrence)
        steps = min(steps, MAX_RECURRENCE)
        no_grad_steps = max(0, steps - HUGINN_BACKPROP_STEPS) if self.training else 0
        if no_grad_steps:
            with torch.no_grad():
                for _ in range(no_grad_steps):
                    state = self.core_step(state, embedded, attention_mask)
            state = state.detach()
        for _ in range(steps - no_grad_steps):
            state = self.core_step(state, embedded, attention_mask)
        state = self.coda(state, attention_mask)
        dense = 2 + steps * PHYSICAL_BLOCKS
        return self.project(state), {
            "family": "huginn",
            "recurrence_steps": steps,
            "no_grad_recurrence_steps": no_grad_steps,
            "dense_block_evaluations": dense,
            "logical_block_evaluations": float(dense),
        }


class DEQModel(DirectModel):
    """Fixed-point Transformer with an implicit-gradient backward solve."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        self.recall = RecallAdapter()
        self.core = BlockGroup(PHYSICAL_BLOCKS)

    def transform(
        self, state: Tensor, embedded: Tensor, attention_mask: Tensor | None
    ) -> Tensor:
        mixed = self.recall(state, embedded)
        refined = self.core(mixed, attention_mask)
        return embedded + DEQ_RESIDUAL_SCALE * (refined - mixed)

    @torch.no_grad()
    def solve(
        self,
        state: Tensor,
        embedded: Tensor,
        attention_mask: Tensor | None,
        cap: int,
    ) -> tuple[Tensor, int, float]:
        residual = float("inf")
        nfe = 0
        for nfe in range(1, cap + 1):
            candidate = self.transform(state, embedded, attention_mask)
            candidate = (1.0 - DEQ_DAMPING) * state + DEQ_DAMPING * candidate
            denominator = candidate.float().norm().clamp_min(1e-6)
            residual = float((candidate - state).float().norm() / denominator)
            state = candidate
            if residual <= DEQ_TOLERANCE:
                break
        return state, nfe, residual

    def forward(self, input_ids: Tensor, attention_mask: Tensor | None = None):
        embedded = self.embed(input_ids)
        cap = TRAIN_RECURRENCE if self.training else self.inference_recurrence
        cap = min(int(cap), MAX_RECURRENCE)
        equilibrium, forward_nfe, residual = self.solve(
            embedded, embedded, attention_mask, cap
        )
        if self.training and torch.is_grad_enabled():
            equilibrium = equilibrium.detach().requires_grad_()
            state = self.transform(equilibrium, embedded, attention_mask)

            hook_handle = None

            def implicit_hook(upstream: Tensor) -> Tensor:
                # The inner vector-Jacobian products must not recursively invoke
                # this hook on their own output tensor.
                assert hook_handle is not None
                hook_handle.remove()
                estimate = upstream
                self.last_backward_nfe = 0
                with torch.enable_grad():
                    for iteration in range(DEQ_BACKWARD_STEPS):
                        jacobian_t = torch.autograd.grad(
                            state,
                            equilibrium,
                            estimate,
                            retain_graph=True,
                            allow_unused=False,
                        )[0]
                        candidate = upstream + jacobian_t
                        relative = (candidate - estimate).float().norm() / candidate.float().norm().clamp_min(1e-6)
                        estimate = candidate
                        self.last_backward_nfe = iteration + 1
                        if float(relative) <= DEQ_TOLERANCE:
                            break
                return estimate

            hook_handle = state.register_hook(implicit_hook)
        else:
            state = equilibrium
        dense = forward_nfe * PHYSICAL_BLOCKS
        return self.project(state), {
            "family": "deq",
            "forward_nfe": forward_nfe,
            "forward_residual": residual,
            "converged": residual <= DEQ_TOLERANCE,
            "dense_block_evaluations": dense,
            "logical_block_evaluations": float(dense),
        }


FAMILIES = {
    "feedforward": FeedForwardModel,
    "fixed_loop": FixedLoopModel,
    "ut_act": ACTModel,
    "deq": DEQModel,
    "deep_thinking_recall": DeepThinkingModel,
    "huginn": HuginnModel,
}


def build_model(spec: ModelSpec) -> DirectModel:
    try:
        model_type = FAMILIES[MODEL_FAMILY]
    except KeyError as error:
        raise ValueError(f"unknown MODEL_FAMILY={MODEL_FAMILY!r}") from error
    model = model_type(spec)
    assert_model_state(model, spec)
    return model


def learning_rate_multiplier(step: int) -> float:
    if WARMUP_STEPS > 0 and step < WARMUP_STEPS:
        return max(1, step) / WARMUP_STEPS
    if MAX_STEPS <= WARMUP_STEPS:
        return 1.0
    progress = min(1.0, (step - WARMUP_STEPS) / (MAX_STEPS - WARMUP_STEPS))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return LR_MIN_FACTOR + (1.0 - LR_MIN_FACTOR) * cosine


def build_optimizer(model: nn.Module, spec: OptimizerSpec) -> OptimizerBundle:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=BETAS,
        eps=ADAM_EPS,
        weight_decay=WEIGHT_DECAY,
        capturable=spec.device_type == "cuda",
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=learning_rate_multiplier
    )
    return OptimizerBundle(optimizer=optimizer, scheduler=scheduler)


def token_training_loss(batch: TokenLossBatch) -> Tensor:
    base_loss = F.cross_entropy(
        batch.logits[batch.valid_mask], batch.labels[batch.valid_mask]
    )
    auxiliary = batch.auxiliary if isinstance(batch.auxiliary, dict) else {}
    if MODEL_FAMILY == "ut_act":
        return base_loss + ACT_PONDER_WEIGHT * auxiliary["ponder_cost"]
    if MODEL_FAMILY == "deep_thinking_recall":
        if batch.target_positions is None:
            raise ValueError("Deep Thinking IPT requires evaluator target_positions")
        progressive = auxiliary["progressive_logits"]
        rows = torch.arange(progressive.shape[0], device=progressive.device)[:, None]
        gathered = progressive[rows, batch.target_positions.clamp_min(0)].float()
        progressive_loss = F.cross_entropy(
            gathered[batch.valid_mask], batch.labels[batch.valid_mask]
        )
        return (
            (1.0 - DT_PROGRESSIVE_WEIGHT) * base_loss
            + DT_PROGRESSIVE_WEIGHT * progressive_loss
        )
    return base_loss


SUBMISSION = Submission(
    build_model=build_model,
    build_optimizer=build_optimizer,
    token_training_loss=token_training_loss,
    batch_size=TRAIN_BATCH_SIZE,
    eval_batch_size=EVAL_BATCH_SIZE,
    max_steps=MAX_STEPS,
)
