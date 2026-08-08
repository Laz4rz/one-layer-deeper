"""Standalone diffusion-NextLat DLMS submission entrypoint.

The primary sampler is exactly plain uniform-p1 DLMS. During training, an
adjacent target state supplies detached latent and decoder-distribution targets
to a small pointwise residual dynamics head.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ENDPOINT = "p1"

from benchmark import (
    ModelSpec,
    OptimizerBundle,
    OptimizerSpec,
    Submission,
    TokenLossBatch,
    assert_model_state,
)

D_MODEL = 512
COND_DIM = 128
NUM_BLOCKS = 4
NUM_HEADS = 8
MLP_RATIO = 4
T_EPS = 1e-4
MIN_LOSS_WEIGHT = 0.1
MAX_LOSS_WEIGHT = 1.0
PAD_LOSS_WEIGHT = 1.0
PAD_CORRUPTION_RATE = 0.5
LEARNING_RATE = 0.0006
WEIGHT_DECAY = 0.03
BETAS = (0.9, 0.98)
ADAM_EPS = 1e-6
WARMUP_STEPS = 30
MAX_STEPS = 100_000
LR_MIN_FACTOR = 0.1
TRAIN_BATCH_SIZE = 256
EVAL_BATCH_SIZE = 256
CANVAS_LENGTH = 5
SAMPLING_STEPS = None
INFERENCE_SAMPLER = "ancestral"
TIME_CONDITIONING = ENDPOINT == "p1"
IMPLEMENTATION = "nextlat_dlms"
LATENT_LOSS_WEIGHT = 0.1
DECODER_KL_WEIGHT = 0.03
TRANSITION_PROJ_FACTOR = 0.5
AUXILIARY_REMEDY = "R2"
AUXILIARY_SCHEDULE = "linear_1_250"
AUXILIARY_GRADIENT_SCALE = 1.0
OPTIMIZER_VARIANT = "A1_fused_adamw"
OBJECTIVE_ROUTING_METHOD = "M0"
TARGET_ACTION_GRADIENT_SCALE = 1.0
FORMULATION_ID = "F24"
TRANSITION_HEAD = "H2"
LATENT_TARGET_LOSS = "L0"
AUXILIARY_MASK = "M0"
TIME_PAIRING = "P2"
DISTILLATION_TEMPERATURE = 1.0
OBJECTIVE_CALLS = 0
LR_SCHEDULE = "constant"
SCHEDULER_TOTAL_STEPS = 1000000
WSD_DECAY_FRACTION = 0.2
ANS_TOKEN_ID = 5
ANSWER_TOKEN_START = 7


class Config:
    def __init__(self, vocab_size: int, max_seq_len: int):
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len


class LayerNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.width = width

    def forward(self, x: Tensor) -> Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            normalized = F.layer_norm(x.float(), (self.width,))
        return normalized * self.weight


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


def rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class Rotary(nn.Module):
    def __init__(self, width: int, base: int = 10_000):
        super().__init__()
        self.register_buffer(
            "inv_freq",
            1.0 / (base ** (torch.arange(0, width, 2, dtype=torch.float32) / width)),
        )

    def forward(self, length: int, device: torch.device):
        positions = torch.arange(length, device=device, dtype=torch.float32)
        angles = torch.cat((torch.outer(positions, self.inv_freq.float()),) * 2, dim=-1)
        return angles.cos()[None, None], angles.sin()[None, None]


class TimestepEmbedder(nn.Module):
    def __init__(self, width: int, frequency_width: int = 256):
        super().__init__()
        self.frequency_width = frequency_width
        self.mlp = nn.Sequential(
            nn.Linear(frequency_width, width), nn.SiLU(), nn.Linear(width, width)
        )

    def forward(self, time: Tensor):
        half = self.frequency_width // 2
        frequencies = torch.exp(
            -math.log(10_000)
            * torch.arange(half, device=time.device, dtype=torch.float32)
            / half
        )
        angles = time.float()[:, None] * frequencies[None]
        return self.mlp(torch.cat((angles.cos(), angles.sin()), dim=-1))


class EmbeddingLayer(nn.Module):
    def __init__(self, width: int, vocab_size: int):
        super().__init__()
        self.embedding = nn.Parameter(torch.empty(vocab_size, width))
        nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

    def forward(self, tokens):
        return self.embedding[tokens]


class DiTBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = LayerNorm(D_MODEL)
        self.attn_qkv = nn.Linear(D_MODEL, 3 * D_MODEL, bias=False)
        self.attn_out = nn.Linear(D_MODEL, D_MODEL, bias=False)
        self.norm2 = LayerNorm(D_MODEL)
        self.mlp = nn.Sequential(
            nn.Linear(D_MODEL, MLP_RATIO * D_MODEL),
            nn.GELU(approximate="tanh"),
            nn.Linear(MLP_RATIO * D_MODEL, D_MODEL),
        )
        self.adaLN_modulation = nn.Linear(COND_DIM, 6 * D_MODEL)
        nn.init.zeros_(self.adaLN_modulation.weight)
        nn.init.zeros_(self.adaLN_modulation.bias)

    def forward(self, x, condition, rotary, key_mask):
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.adaLN_modulation(
            condition
        )[:, None].chunk(6, dim=-1)
        residual = x
        hidden = modulate(self.norm1(x), shift_a, scale_a)
        batch, length, _ = hidden.shape
        qkv = self.attn_qkv(hidden).view(
            batch, length, 3, NUM_HEADS, D_MODEL // NUM_HEADS
        )
        query, key, value = qkv.unbind(dim=2)
        query, key, value = (
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
        )
        cosine, sine = rotary
        cosine, sine = cosine.to(query.dtype), sine.to(query.dtype)
        query = query * cosine + rotate_half(query) * sine
        key = key * cosine + rotate_half(key) * sine
        attention = F.scaled_dot_product_attention(
            query, key, value, attn_mask=key_mask[:, None, None], dropout_p=0.0
        )
        x = residual + gate_a * self.attn_out(
            attention.transpose(1, 2).reshape(batch, length, D_MODEL)
        )
        return x + gate_m * self.mlp(modulate(self.norm2(x), shift_m, scale_m))


class DiTFinalLayer(nn.Module):
    def __init__(self, output_size: int):
        super().__init__()
        self.norm = LayerNorm(D_MODEL)
        self.adaLN_modulation = nn.Linear(COND_DIM, 2 * D_MODEL)
        self.linear = nn.Linear(D_MODEL, output_size)
        nn.init.zeros_(self.adaLN_modulation.weight)
        nn.init.zeros_(self.adaLN_modulation.bias)

    def decode_latent(self, latent, condition, detach_parameters=False):
        if detach_parameters:
            modulation = F.linear(
                condition,
                self.adaLN_modulation.weight.detach(),
                self.adaLN_modulation.bias.detach(),
            )
            shift, scale = modulation[:, None].chunk(2, dim=-1)
            return F.linear(
                modulate(latent, shift, scale),
                self.linear.weight.detach(),
                self.linear.bias.detach(),
            )
        shift, scale = self.adaLN_modulation(condition)[:, None].chunk(2, dim=-1)
        return self.linear(modulate(latent, shift, scale))

    def forward(self, x, condition, return_latent=False):
        latent = self.norm(x)
        logits = self.decode_latent(latent, condition)
        return (logits, latent) if return_latent else logits


class NextLatTransition(nn.Module):
    """Prespecified residual transition receiving action and both detached times."""

    def __init__(self):
        super().__init__()
        input_dim = 2 * D_MODEL
        self.time_projection = nn.Linear(2 * COND_DIM, D_MODEL, bias=False)
        self.input_norm = LayerNorm(input_dim)
        bottleneck = 256
        self.input_projection = nn.Linear(input_dim, bottleneck, bias=False)
        self.attention_norm = LayerNorm(bottleneck)
        self.attention_qkv = nn.Linear(bottleneck, 3 * bottleneck, bias=False)
        self.attention_out = nn.Linear(bottleneck, bottleneck, bias=False)
        self.ffn_norm = LayerNorm(bottleneck)
        self.ffn = nn.Sequential(
            nn.Linear(bottleneck, 2 * bottleneck, bias=False),
            nn.GELU(),
            nn.Linear(2 * bottleneck, bottleneck, bias=False),
        )
        self.output_projection = nn.Linear(bottleneck, D_MODEL, bias=False)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def transition_input(self, source_latent, target_token_embeddings, source_condition, target_condition):
        time_action = self.time_projection(
            torch.cat((source_condition.detach(), target_condition.detach()), dim=-1)
        )[:, None]
        action = target_token_embeddings + time_action
        return self.input_norm(torch.cat((source_latent, action), dim=-1))

    def forward(self, source_latent, target_token_embeddings, source_condition, target_condition, key_mask):
        hidden = self.input_projection(self.transition_input(
            source_latent, target_token_embeddings, source_condition, target_condition
        ))
        residual = hidden
        normalized = self.attention_norm(hidden)
        batch, length, width = normalized.shape
        query, key, value = self.attention_qkv(normalized).view(
            batch, length, 3, 4, width // 4
        ).unbind(dim=2)
        query, key, value = (
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        )
        attended = F.scaled_dot_product_attention(
            query, key, value,
            attn_mask=key_mask.to(dtype=torch.bool)[:, None, None],
            dropout_p=0.0,
            is_causal=False,
        )
        hidden = residual + self.attention_out(
            attended.transpose(1, 2).reshape(batch, length, width)
        )
        hidden = hidden + self.ffn(self.ffn_norm(hidden))
        return source_latent + self.output_projection(hidden)


class DiT(nn.Module):
    """Plain diffusion Transformer exposing its normalized pre-logit state."""

    def __init__(self, vocab_size: int, time_conditioned: bool):
        super().__init__()
        self.time_conditioned = time_conditioned
        self.vocab_embed = EmbeddingLayer(D_MODEL, vocab_size)
        self.sigma_map = TimestepEmbedder(COND_DIM)
        self.rotary = Rotary(D_MODEL // NUM_HEADS)
        self.blocks = nn.ModuleList(DiTBlock() for _ in range(NUM_BLOCKS))
        self.output_layer = DiTFinalLayer(vocab_size)

    def forward(self, tokens, sigma, attention_mask, return_latent=False):
        hidden = self.vocab_embed(tokens)
        conditioning_sigma = sigma if self.time_conditioned else torch.zeros_like(sigma)
        condition = F.silu(self.sigma_map(conditioning_sigma))
        rotary = self.rotary(hidden.shape[1], hidden.device)
        key_mask = attention_mask.to(device=hidden.device, dtype=torch.bool)
        for block in self.blocks:
            hidden = block(hidden, condition, rotary, key_mask)
        if return_latent:
            logits, latent = self.output_layer(hidden, condition, return_latent=True)
            return logits, latent, condition
        return self.output_layer(hidden, condition)


class GIDDModel(nn.Module):
    def __init__(self, spec: ModelSpec, endpoint: str):
        super().__init__()
        self.endpoint = endpoint
        self.config = Config(spec.vocab_size, spec.max_seq_len)
        self.external_vocab_size = spec.vocab_size
        self.ans_id = ANS_TOKEN_ID
        self.canvas_length = CANVAS_LENGTH
        self.model_length = spec.max_seq_len + 1 + self.canvas_length
        self.sampling_steps = (
            self.model_length - 1 if SAMPLING_STEPS is None else int(SAMPLING_STEPS)
        )
        self.eos_id = spec.vocab_size
        self.pad_id = spec.vocab_size + 1
        self.mask_id = spec.vocab_size + 2
        self.internal_vocab_size = spec.vocab_size + 3
        self.inference_sampler = INFERENCE_SAMPLER
        self.backbone = DiT(
            self.internal_vocab_size, time_conditioned=TIME_CONDITIONING
        )
        self.transition = NextLatTransition()
        if endpoint == "p0":
            pi = torch.zeros(self.internal_vocab_size)
            pi[self.mask_id] = 1.0
        else:
            pi = torch.zeros(self.internal_vocab_size)
            pi[ANSWER_TOKEN_START : self.mask_id] = 1.0
            pi /= pi.sum()
        self.register_buffer("pi", pi, persistent=False)

    def _sample_prior(self, shape, device):
        if self.endpoint == "p0":
            return torch.full(shape, self.mask_id, device=device, dtype=torch.long)
        return torch.randint(
            ANSWER_TOKEN_START, self.mask_id, shape, device=device, dtype=torch.long
        )

    def _pack_prompt(self, prompt, prompt_mask):
        prompt_mask = prompt_mask.to(device=prompt.device, dtype=torch.bool)
        batch = prompt.shape[0]
        positions = torch.arange(self.model_length, device=prompt.device)[None]
        prompt_lengths = prompt_mask.sum(dim=1)
        prompt_positions = torch.arange(prompt.shape[1], device=prompt.device)[None]
        if not torch.equal(prompt_mask, prompt_positions < prompt_lengths[:, None]):
            raise ValueError("conditioning attention mask must be left aligned")
        if bool(prompt_lengths.gt(self.config.max_seq_len).any().item()):
            raise ValueError("conditioning input exceeds configured model length")
        tokens = torch.full(
            (batch, self.model_length),
            self.pad_id,
            device=prompt.device,
            dtype=torch.long,
        )
        tokens[:, : prompt.shape[1]] = torch.where(
            prompt_mask, prompt, torch.full_like(prompt, self.pad_id)
        )
        rows = torch.arange(batch, device=prompt.device)
        tokens[rows, prompt_lengths] = self.ans_id
        answer_starts = prompt_lengths + 1
        generation_mask = positions >= answer_starts[:, None]
        packed_attention = (positions < answer_starts[:, None]) | generation_mask
        return tokens, packed_attention, generation_mask

    def _clean_sequence(self, prompt, prompt_mask, labels, valid_mask):
        tokens, packed_attention, generation_mask = self._pack_prompt(
            prompt, prompt_mask
        )
        valid_mask = valid_mask.to(device=labels.device, dtype=torch.bool)
        target_lengths = valid_mask.sum(dim=1)
        label_positions = torch.arange(labels.shape[1], device=labels.device)[None]
        if not torch.equal(valid_mask, label_positions < target_lengths[:, None]):
            raise ValueError("answer labels must be left aligned")
        prompt_lengths = prompt_mask.long().sum(dim=1)
        if bool(
            (prompt_lengths + 1 + target_lengths + 1 > self.model_length).any().item()
        ):
            raise ValueError(
                f"answer plus EOS exceeds configured model length for: {prompt}, shape: {prompt.shape}, with prompt length: {prompt_lengths}, and target lenghts: {target_lengths}"
            )
        # The current submissions supervise answer, EOS, and every trailing internal PAD.
        loss_mask = generation_mask.clone()
        row, source = valid_mask.nonzero(as_tuple=True)
        if row.numel():
            destination = prompt_lengths[row] + 1 + source
            tokens[row, destination] = labels[row, source]
            loss_mask[row, destination] = True
        rows = torch.arange(tokens.shape[0], device=tokens.device)
        eos_positions = prompt_lengths + 1 + target_lengths
        tokens[rows, eos_positions] = self.eos_id
        loss_mask[rows, eos_positions] = True
        return tokens, packed_attention, generation_mask, loss_mask

    def _denoise_sequence(self, tokens, attention_mask, time, return_latent=False):
        sigma = -torch.log1p(-time.clamp(max=1 - T_EPS))
        return self.backbone(tokens, sigma, attention_mask, return_latent=return_latent)

    def _forbid_mask(self, logits):
        logits = logits.clone()
        logits[..., :ANSWER_TOKEN_START] = -torch.inf
        logits[..., self.mask_id] = -torch.inf
        return logits

    def _adaptive_update(self, sequence, generation_mask, logits):
        if self.endpoint == "p0":
            probabilities = self._forbid_mask(logits).float().softmax(dim=-1)
            current = probabilities.gather(-1, sequence.unsqueeze(-1)).squeeze(-1)
            best, predicted = probabilities.max(dim=-1)
            eligible = generation_mask & sequence.eq(self.mask_id)
            has_eligible = eligible.any(dim=1)
            if not bool(has_eligible.any().item()):
                return sequence, False
            confidence = (best - current).masked_fill(~eligible, -torch.inf)
            selected = confidence.argmax(dim=-1)
            rows = has_eligible.nonzero(as_tuple=True)[0]
            sequence[rows, selected[rows]] = predicted[rows, selected[rows]]
        else:
            probabilities = (
                self._forbid_mask(logits)[..., : self.mask_id].float().softmax(dim=-1)
            )
            current = probabilities.gather(-1, sequence.unsqueeze(-1)).squeeze(-1)
            best, predicted = probabilities.max(dim=-1)
            confidence = self.pi[sequence].to(probabilities.dtype) * (best - current)
            confidence.masked_fill_(~generation_mask, -torch.inf)
            selected = confidence.argmax(dim=-1, keepdim=True)
            sequence.scatter_(1, selected, predicted.gather(1, selected))
        return sequence, True

    def _ancestral_update(self, sequence, generation_mask, logits, time, next_time):
        # Standard constant-pi reverse posterior on the answer support. p0 uses
        # an absorbing MASK state; p1 is uniform over digits/EOS/PAD. A custom
        # PAD_CORRUPTION_RATE remains allowed as a training-side hybrid extension.
        support_size = self.mask_id - ANSWER_TOKEN_START
        clean_probabilities = (
            self._forbid_mask(logits)[..., ANSWER_TOKEN_START : self.mask_id]
            .float()
            .softmax(dim=-1)
        )
        generated_rows = generation_mask.nonzero(as_tuple=True)[0]
        clean_probabilities = clean_probabilities[generation_mask]
        current = sequence[generation_mask]
        t = time.float()[generated_rows, None]
        s = next_time.float()[generated_rows, None]
        if self.endpoint == "p0":
            clean_mass = ((t - s) / t).clamp(0, 1)
            mask_mass = (s / t).clamp(0, 1)
            posterior = torch.cat((clean_mass * clean_probabilities, mask_mass), dim=-1)
            sampled = torch.multinomial(posterior, 1).squeeze(-1)
            proposal = torch.where(
                sampled.eq(support_size), self.mask_id, sampled + ANSWER_TOKEN_START
            )
            updated = torch.where(current.eq(self.mask_id), proposal, current)
        else:
            alpha_t = 1 - t
            alpha_s = 1 - s
            alpha_ts = alpha_t / alpha_s.clamp_min(T_EPS)
            current_support = current - ANSWER_TOKEN_START
            current_one_hot = F.one_hot(current_support, support_size).to(
                clean_probabilities.dtype
            )
            denominator = alpha_t * support_size * clean_probabilities.gather(
                -1, current_support.unsqueeze(-1)
            ) + (1 - alpha_t)
            posterior = (
                alpha_t * support_size * clean_probabilities * current_one_hot
                + (alpha_ts - alpha_t) * current_one_hot
                + (alpha_s - alpha_t) * clean_probabilities
                + (1 - alpha_ts) * (1 - alpha_s) / support_size
            ) / denominator
            posterior = posterior.clamp_min(0)
            posterior = posterior / posterior.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            updated = torch.multinomial(posterior, 1).squeeze(-1) + ANSWER_TOKEN_START
        result = sequence.clone()
        result[generation_mask] = updated
        return result

    @torch.no_grad()
    def _adaptive_sample(self, prompt, prompt_mask):
        sequence, packed_attention, generation_mask = self._pack_prompt(
            prompt, prompt_mask
        )
        prior = self._sample_prior(sequence.shape, sequence.device)
        sequence = torch.where(generation_mask, prior, sequence)
        batch = prompt.shape[0]
        timesteps = torch.linspace(
            1 - T_EPS, T_EPS, self.sampling_steps + 1, device=prompt.device
        )
        for step in range(self.sampling_steps):
            time_value = timesteps[step].expand(batch)
            logits = self._denoise_sequence(sequence, packed_attention, time_value)
            sequence, keep_going = self._adaptive_update(
                sequence, generation_mask, logits
            )
            if not keep_going:
                break
        return sequence, generation_mask

    @torch.no_grad()
    def _ancestral_sample(self, prompt, prompt_mask):
        sequence, packed_attention, generation_mask = self._pack_prompt(
            prompt, prompt_mask
        )
        sequence = torch.where(
            generation_mask,
            self._sample_prior(sequence.shape, sequence.device),
            sequence,
        )
        batch = prompt.shape[0]
        timesteps = torch.linspace(
            1 - T_EPS, 0.0, self.sampling_steps + 1, device=prompt.device
        )
        for step in range(self.sampling_steps):
            time_value = timesteps[step].expand(batch)
            next_time = timesteps[step + 1].expand(batch)
            logits = self._denoise_sequence(sequence, packed_attention, time_value)
            sequence = self._ancestral_update(
                sequence, generation_mask, logits, time_value, next_time
            )
        return sequence, generation_mask

    def _sample(self, prompt, prompt_mask):
        if self.inference_sampler == "adaptive":
            return self._adaptive_sample(prompt, prompt_mask)
        if self.inference_sampler == "ancestral":
            return self._ancestral_sample(prompt, prompt_mask)
        raise ValueError(f"unknown INFERENCE_SAMPLER={self.inference_sampler!r}")

    def extract_answer_tokens(self, sampled_sequence, generation_mask):
        answers = []
        for sequence_row, generation_row in zip(
            sampled_sequence.detach().cpu(), generation_mask.detach().cpu(), strict=True
        ):
            answer = []
            for token in sequence_row[generation_row].tolist():
                token = int(token)
                if token == self.eos_id:
                    break
                if token != self.pad_id:
                    answer.append(token)
            answers.append(answer)
        return answers

    def _sampled_tokens_to_logits(
        self, sampled_sequence, generation_mask, input_ids, attention_mask
    ):
        batch, input_width = input_ids.shape
        extracted = self.extract_answer_tokens(sampled_sequence, generation_mask)
        input_lengths = attention_mask.long().sum(dim=1)
        logits = torch.zeros(
            batch, input_width, self.external_vocab_size, device=input_ids.device
        )
        for row, answer in enumerate(extracted):
            start = int(input_lengths[row].item()) - len(answer)
            for offset, token in enumerate(answer):
                destination = start + offset
                if 0 <= destination < input_width and token < self.external_vocab_size:
                    logits[row, destination, token] = 1.0
        return logits

    def forward(self, input_ids, attention_mask=None):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        if self.training:
            public_logits = torch.zeros(
                input_ids.shape[0],
                input_ids.shape[1],
                self.external_vocab_size,
                device=input_ids.device,
            )
            return public_logits, DeferredTrainingObjective(
                self, input_ids, attention_mask
            )
        sampled, generation_mask = self._sample(input_ids, attention_mask)
        return self._sampled_tokens_to_logits(
            sampled, generation_mask, input_ids, attention_mask
        ), (sampled, generation_mask)


class DeferredTrainingObjective(NamedTuple):
    """Immutable label-aware objective captured by the participant model forward."""

    model: GIDDModel
    prompt: Tensor
    prompt_mask: Tensor

    def compute(self, labels: Tensor, valid_mask: Tensor):
        return _compute_training_objective(self, labels, valid_mask)


def sample_low_discrepancy_time(batch: int, device: torch.device):
    time_values = torch.arange(batch, device=device, dtype=torch.float32) / max(
        batch, 1
    )
    time_values = (time_values + torch.rand(1, device=device)).fmod(1.0)
    return (1 - 2 * T_EPS) * time_values + T_EPS


def token_corruption_probability(model, clean, time_values):
    # Slower clean-PAD hazard while preserving complete corruption as t approaches 1.
    base_time = time_values[:, None].expand_as(clean)
    pad_time = -torch.expm1(PAD_CORRUPTION_RATE * torch.log1p(-base_time))
    return torch.where(clean.eq(model.pad_id), pad_time, base_time)


class CoupledNoisyStates(NamedTuple):
    target: Tensor
    source: Tensor
    target_reset: Tensor
    source_reset: Tensor
    target_alpha: Tensor
    source_alpha: Tensor


def formulation_time_pair(model, batch: int, device: torch.device):
    stride = (1 - T_EPS) / model.sampling_steps
    if TIME_PAIRING == "P0":
        source_time = sample_low_discrepancy_time(batch, device)
        horizon = torch.ones(batch, device=device, dtype=torch.long)
        target_time = (source_time - stride).clamp_min(0.0)
        grid_index = torch.full_like(horizon, -1)
    elif TIME_PAIRING == "P1":
        source_time = sample_low_discrepancy_time(batch, device)
        random_offset = torch.randint(0, 4, (), device=device)
        horizon = (torch.arange(batch, device=device, dtype=torch.long) + random_offset).remainder(4) + 1
        target_time = (source_time - horizon.to(source_time.dtype) * stride).clamp_min(0.0)
        grid_index = torch.full_like(horizon, -1)
    elif TIME_PAIRING == "P2":
        grid = torch.linspace(1 - T_EPS, 0.0, model.sampling_steps + 1, device=device)
        grid_index = torch.randint(0, model.sampling_steps, (batch,), device=device)
        source_time = grid[grid_index]
        target_time = grid[grid_index + 1]
        horizon = torch.ones_like(grid_index)
    else:
        raise ValueError(f"unknown TIME_PAIRING={TIME_PAIRING!r}")
    return source_time, target_time, horizon, grid_index


def sample_coupled_noisy_states(
    model, clean, generation_mask, target_time, source_time
):
    """Sample x^s then x^t from the exact constant-pi forward Markov pair."""
    target_alpha = 1 - token_corruption_probability(model, clean, target_time)
    source_alpha = 1 - token_corruption_probability(model, clean, source_time)
    target_reset = generation_mask & (
        torch.rand(clean.shape, device=clean.device, dtype=torch.float32)
        >= target_alpha
    )
    target_prior = model._sample_prior(clean.shape, clean.device)
    target = torch.where(target_reset, target_prior, clean)
    keep_probability = (source_alpha / target_alpha).clamp(0, 1)
    source_reset = generation_mask & (
        torch.rand(clean.shape, device=clean.device, dtype=torch.float32)
        >= keep_probability
    )
    source_prior = model._sample_prior(clean.shape, clean.device)
    source = torch.where(source_reset, source_prior, target)
    return CoupledNoisyStates(
        target, source, target_reset, source_reset, target_alpha, source_alpha
    )


def masked_smooth_l1(prediction, target, mask):
    pointwise = F.smooth_l1_loss(
        prediction.float(), target.detach().float(), reduction="none"
    )
    weights = mask.unsqueeze(-1).to(pointwise.dtype)
    denominator = weights.expand_as(pointwise).sum().clamp_min(1.0)
    return (pointwise * weights).sum() / denominator


def formulation_latent_loss(prediction, target, source, mask):
    target_value = target.detach().float()
    prediction_value = prediction.float()
    if LATENT_TARGET_LOSS == "L0":
        return masked_smooth_l1(prediction_value, target_value, mask)
    target_delta = (target_value - source.detach().float()).detach()
    predicted_delta = prediction_value - source.float()
    target_energy = target_delta.square().mean(dim=-1).detach()
    if LATENT_TARGET_LOSS == "L1":
        pointwise = (predicted_delta - target_delta).square().mean(dim=-1)
        pointwise = pointwise / target_energy.clamp_min(1e-8)
        active = mask
    elif LATENT_TARGET_LOSS == "L2":
        pointwise = 1 - F.cosine_similarity(predicted_delta, target_delta, dim=-1, eps=1e-8)
        active = mask & target_energy.gt(1e-12)
    else:
        raise ValueError(f"unknown LATENT_TARGET_LOSS={LATENT_TARGET_LOSS!r}")
    weights = active.to(pointwise.dtype)
    return (pointwise * weights).sum() / weights.sum().clamp_min(1.0)


def categorical_kl_on_support(
    teacher_logits, student_logits, mask, support_start, support_stop, temperature
):
    teacher = teacher_logits.float()[..., support_start:support_stop] / temperature
    student = student_logits.float()[..., support_start:support_stop] / temperature
    teacher_log_probability = F.log_softmax(teacher.detach(), dim=-1)
    student_log_probability = F.log_softmax(student, dim=-1)
    pointwise = F.kl_div(
        student_log_probability,
        teacher_log_probability,
        reduction="none",
        log_target=True,
    ).sum(dim=-1) * (temperature * temperature)
    weights = mask.to(pointwise.dtype)
    return (pointwise * weights).sum() / weights.sum().clamp_min(1.0)


def stable_constant_pi_loss(
    model, logits, clean, noisy, time_values, loss_mask, return_terms=False
):
    # Exact current submission objective, with full-shape debug tensors added for inspection.
    if not bool(loss_mask.any().item()):
        raise ValueError("constant-pi loss requires supervised suffix tokens")
    clean_tokens, noisy_tokens = clean[loss_mask], noisy[loss_mask]
    if model.endpoint == "p0":
        clean_supported = clean_tokens.ge(ANSWER_TOKEN_START) & clean_tokens.lt(
            model.mask_id
        )
        noisy_supported = noisy_tokens.ge(ANSWER_TOKEN_START) & noisy_tokens.le(
            model.mask_id
        )
        if not bool((clean_supported & noisy_supported).all().item()):
            raise ValueError("masked-p0 loss received a token outside suffix support")
        support_stop = model.mask_id + 1
        calculation_logits = logits.float()[loss_mask][
            ..., ANSWER_TOKEN_START:support_stop
        ].clone()
        calculation_logits[..., -1] = -torch.inf
    else:
        supported = (
            clean_tokens.ge(ANSWER_TOKEN_START)
            & clean_tokens.lt(model.mask_id)
            & noisy_tokens.ge(ANSWER_TOKEN_START)
            & noisy_tokens.lt(model.mask_id)
        )
        if not bool(supported.all().item()):
            raise ValueError("constant-pi loss received a token outside pi support")
        support_stop = model.mask_id
        calculation_logits = logits.float()[loss_mask][
            ..., ANSWER_TOKEN_START:support_stop
        ]
    clean_on_support = clean_tokens - ANSWER_TOKEN_START
    noisy_on_support = noisy_tokens - ANSWER_TOKEN_START
    base_time = time_values[:, None].expand_as(clean)[loss_mask]
    token_time = token_corruption_probability(model, clean, time_values)[loss_mask]
    time64 = token_time.double()
    pad_rate = torch.where(
        clean_tokens.eq(model.pad_id), PAD_CORRUPTION_RATE, 1.0
    ).double()
    alpha_ratio = pad_rate / (1 - base_time.double())
    is_clean = noisy_tokens.eq(clean_tokens).double()
    pi_values = model.pi[clean_tokens].double()
    changed_weight = 1 / time64
    clean_weight = pi_values / (1 - time64 + time64 * pi_values)
    elbo_weights = (
        is_clean * clean_weight + (1 - is_clean) * changed_weight
    ) * alpha_ratio
    loss_weights = elbo_weights.clamp(MIN_LOSS_WEIGHT, MAX_LOSS_WEIGHT)
    loss_weights.masked_fill_(elbo_weights == 0, 0)
    loss_weights = loss_weights.float()
    log_prediction = F.log_softmax(calculation_logits, dim=-1)
    log_clean = torch.full_like(log_prediction, -torch.inf)
    log_clean.scatter_(-1, clean_on_support.unsqueeze(-1), 0.0)
    log_one_minus_time = torch.log1p(-token_time.float())[:, None]
    log_time = token_time.float().log()[:, None]
    log_pi = model.pi[ANSWER_TOKEN_START:support_stop].float().log()[None]
    log_q = torch.logaddexp(log_clean + log_one_minus_time, log_time + log_pi)
    log_p = torch.logaddexp(log_prediction + log_one_minus_time, log_time + log_pi)
    log_q, log_p = log_q.clamp_min(-1e6), log_p.clamp_min(-1e6)
    kl = F.kl_div(log_p, log_q, reduction="none", log_target=True).sum(dim=-1)
    log_q_noisy = log_q.gather(-1, noisy_on_support.unsqueeze(-1)).squeeze(-1)
    log_p_noisy = log_p.gather(-1, noisy_on_support.unsqueeze(-1)).squeeze(-1)
    log_ratio = log_q_noisy - log_p_noisy
    active = loss_weights.ne(0) | elbo_weights.ne(0)
    active_log_ratio = torch.where(active, log_ratio, torch.zeros_like(log_ratio))
    importance = torch.expm1(active_log_ratio) - active_log_ratio
    pad_multiplier = torch.where(clean_tokens.eq(model.pad_id), PAD_LOSS_WEIGHT, 1.0)
    effective_loss_weights = loss_weights * pad_multiplier
    per_token = effective_loss_weights * (kl + importance)
    loss = per_token.mean()

    def full(values):
        result = torch.zeros(clean.shape, device=values.device, dtype=values.dtype)
        result[loss_mask] = values
        return result

    terms = {
        "elbo_weights": full(elbo_weights),
        "loss_weights": full(loss_weights),
        "effective_loss_weights": full(effective_loss_weights),
        "kl": full(kl),
        "importance": full(importance),
        "per_token": full(per_token),
    }
    return (loss, terms) if return_terms else loss


def auxiliary_multiplier(call: int):
    if AUXILIARY_SCHEDULE == "immediate":
        return 1.0
    if AUXILIARY_SCHEDULE == "delayed_100_250":
        return min(max((call - 100) / 150, 0.0), 1.0)
    if AUXILIARY_SCHEDULE == "linear_1_250":
        return min(max(call / 250, 0.0), 1.0)
    raise ValueError(f"unknown AUXILIARY_SCHEDULE={AUXILIARY_SCHEDULE!r}")


def _compute_training_objective(
    deferred: DeferredTrainingObjective, labels: Tensor, valid_mask: Tensor
):
    global OBJECTIVE_CALLS
    OBJECTIVE_CALLS += 1
    effective_auxiliary_multiplier = auxiliary_multiplier(OBJECTIVE_CALLS)
    model, prompt, prompt_mask = deferred.model, deferred.prompt, deferred.prompt_mask
    clean, packed_attention, generation_mask, loss_mask = model._clean_sequence(
        prompt, prompt_mask, labels, valid_mask
    )
    source_time, target_time, time_horizon, inference_grid_index = formulation_time_pair(
        model, clean.shape[0], clean.device
    )
    coupled = sample_coupled_noisy_states(
        model, clean, generation_mask, target_time, source_time
    )

    # The adjacent target is a stop-gradient teacher. Running it first avoids
    # retaining a second backbone activation graph.
    with torch.no_grad():
        teacher_logits, target_latent, target_condition = model._denoise_sequence(
            coupled.target, packed_attention, target_time, return_latent=True
        )
    source_logits, source_latent, source_condition = model._denoise_sequence(
        coupled.source, packed_attention, source_time, return_latent=True
    )
    target_token_embeddings = model.backbone.vocab_embed(coupled.target)
    source_latent_aux = source_latent
    target_token_embeddings_aux = target_token_embeddings
    predicted_target_latent = model.transition(
        source_latent_aux, target_token_embeddings_aux, source_condition,
        target_condition, packed_attention
    )
    predicted_target_logits = model.backbone.output_layer.decode_latent(
        predicted_target_latent, target_condition, detach_parameters=True
    )

    diffusion_loss, terms = stable_constant_pi_loss(
        model,
        source_logits,
        clean,
        coupled.source,
        source_time,
        loss_mask,
        return_terms=True,
    )
    auxiliary_mask = generation_mask if AUXILIARY_MASK == "M0" else packed_attention
    latent_loss = formulation_latent_loss(
        predicted_target_latent, target_latent, source_latent_aux, auxiliary_mask
    )
    decoder_kl_loss = categorical_kl_on_support(
        teacher_logits,
        predicted_target_logits,
        auxiliary_mask,
        ANSWER_TOKEN_START,
        model.mask_id,
        DISTILLATION_TEMPERATURE,
    )
    effective_latent_weight = (
        effective_auxiliary_multiplier * LATENT_LOSS_WEIGHT
    )
    effective_kl_weight = effective_auxiliary_multiplier * DECODER_KL_WEIGHT
    weighted_auxiliary_loss = (
        effective_latent_weight * latent_loss
        + effective_kl_weight * decoder_kl_loss
    )
    loss = diffusion_loss + weighted_auxiliary_loss

    support = slice(ANSWER_TOKEN_START, model.mask_id)
    with torch.no_grad():
        teacher_probability = F.softmax(teacher_logits.float()[..., support], dim=-1)
        student_probability = F.softmax(
            predicted_target_logits.float()[..., support], dim=-1
        )
        target_scale = (
            target_latent.float().square().mean(dim=-1).sqrt().clamp_min(1e-8)
        )
        latent_error = (
            (predicted_target_latent.float() - target_latent.float())
            .square()
            .mean(dim=-1)
            .sqrt()
        )
        target_delta = target_latent.float() - source_latent.detach().float()
        predicted_delta = (
            predicted_target_latent.detach().float() - source_latent.detach().float()
        )
        teacher_entropy = -(
            teacher_probability * teacher_probability.clamp_min(1e-20).log()
        ).sum(dim=-1)
        student_entropy = -(
            student_probability * student_probability.clamp_min(1e-20).log()
        ).sum(dim=-1)
        total_variation = 0.5 * (teacher_probability - student_probability).abs().sum(
            dim=-1
        )
        top1_agreement = teacher_probability.argmax(dim=-1).eq(
            student_probability.argmax(dim=-1)
        )
    debug = {
        "clean": clean,
        "noisy": coupled.source,
        "target_noisy": coupled.target,
        "packed_attention": packed_attention,
        "generation_mask": generation_mask,
        "loss_mask": loss_mask,
        "auxiliary_mask": auxiliary_mask,
        "replace_mask": coupled.target_reset | coupled.source_reset,
        "target_reset_mask": coupled.target_reset,
        "source_reset_mask": coupled.source_reset,
        "corruption_probability": 1 - coupled.source_alpha,
        "target_corruption_probability": 1 - coupled.target_alpha,
        "time": source_time,
        "target_time": target_time,
        "time_horizon": time_horizon,
        "inference_grid_index": inference_grid_index,
        "denoise_logits": source_logits,
        "teacher_logits": teacher_logits,
        "source_latent": source_latent,
        "source_latent_aux": source_latent_aux,
        "source_condition": source_condition,
        "target_condition": target_condition,
        "target_token_embeddings": target_token_embeddings,
        "target_token_embeddings_aux": target_token_embeddings_aux,
        "target_latent": target_latent,
        "predicted_target_latent": predicted_target_latent,
        "predicted_target_logits": predicted_target_logits,
        "diffusion_loss": diffusion_loss,
        "latent_loss": latent_loss,
        "decoder_kl_loss": decoder_kl_loss,
        "total_loss": loss,
        "objective_call": OBJECTIVE_CALLS,
        "effective_auxiliary_multiplier": effective_auxiliary_multiplier,
        "effective_latent_weight": effective_latent_weight,
        "effective_kl_weight": effective_kl_weight,
        "weighted_auxiliary_loss": weighted_auxiliary_loss,
        "objective_routing_method": OBJECTIVE_ROUTING_METHOD,
        "target_action_gradient_scale": TARGET_ACTION_GRADIENT_SCALE,
        "formulation_id": FORMULATION_ID,
        "transition_head": TRANSITION_HEAD,
        "latent_target_loss": LATENT_TARGET_LOSS,
        "auxiliary_mask_id": AUXILIARY_MASK,
        "time_pairing": TIME_PAIRING,
        "distillation_temperature": DISTILLATION_TEMPERATURE,
        "auxiliary_gradient_scale": AUXILIARY_GRADIENT_SCALE,
        **terms,
        "target_reset_count": coupled.target_reset.sum().detach(),
        "source_reset_count": coupled.source_reset.sum().detach(),
        "target_latent_rms": target_latent.float()
        .square()
        .mean(dim=-1)
        .sqrt()
        .detach(),
        "predicted_latent_rms": predicted_target_latent.float()
        .square()
        .mean(dim=-1)
        .sqrt()
        .detach(),
        "target_delta_rms": target_delta.square().mean(dim=-1).sqrt(),
        "predicted_delta_rms": predicted_delta.square().mean(dim=-1).sqrt(),
        "normalized_latent_error": (latent_error / target_scale).detach(),
        "latent_cosine": F.cosine_similarity(
            predicted_target_latent.float(), target_latent.float(), dim=-1
        ).detach(),
        "teacher_entropy": teacher_entropy,
        "student_entropy": student_entropy,
        "top1_agreement": top1_agreement,
        "decoder_total_variation": total_variation,
    }
    return loss, debug


def training_objective(batch: TokenLossBatch):
    return batch.auxiliary.compute(batch.labels, batch.valid_mask)


def token_training_loss(batch: TokenLossBatch):
    return training_objective(batch)[0]


def build_model(spec: ModelSpec):
    built = GIDDModel(spec, ENDPOINT)
    assert_model_state(built, spec)
    return built


def lr_factor(step: int):
    if WARMUP_STEPS > 0 and step < WARMUP_STEPS:
        start = 1e-6 / LEARNING_RATE
        return start + (1 - start) * (step / WARMUP_STEPS)
    if LR_SCHEDULE == "constant":
        return 1.0
    horizon = max(SCHEDULER_TOTAL_STEPS - WARMUP_STEPS, 1)
    progress = min(max((step - WARMUP_STEPS) / horizon, 0.0), 1.0)
    if LR_SCHEDULE == "cosine":
        decay_progress = progress
    elif LR_SCHEDULE == "wsd":
        decay_start = 1.0 - WSD_DECAY_FRACTION
        if progress < decay_start:
            return 1.0
        decay_progress = (progress - decay_start) / max(WSD_DECAY_FRACTION, 1e-12)
    else:
        raise ValueError(f"unknown LR_SCHEDULE={LR_SCHEDULE!r}")
    return LR_MIN_FACTOR + (1 - LR_MIN_FACTOR) * 0.5 * (
        1 + math.cos(math.pi * decay_progress)
    )


def build_optimizer(model, spec: OptimizerSpec):
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=LEARNING_RATE,
        betas=BETAS,
        eps=ADAM_EPS,
        weight_decay=WEIGHT_DECAY,
        capturable=spec.device_type == "cuda",
        fused=spec.device_type == "cuda",
    )
    return OptimizerBundle(
        optimizer=optimizer,
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor),
    )

SUBMISSION = Submission(
    build_model=build_model,
    build_optimizer=build_optimizer,
    token_training_loss=token_training_loss,
    batch_size=TRAIN_BATCH_SIZE,
    eval_batch_size=EVAL_BATCH_SIZE,
    max_steps=MAX_STEPS,
)
