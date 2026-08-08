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
WEIGHT_DECAY = 0.015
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
LATENT_LOSS_WEIGHT = 0.0
DECODER_KL_WEIGHT = 0.1
TRANSITION_PROJ_FACTOR = 0.5
AUXILIARY_REMEDY = "R2"
AUXILIARY_SCHEDULE = "linear_1_250"
AUXILIARY_GRADIENT_SCALE = 1.0
OPTIMIZER_VARIANT = "N1"
OPTIMIZER_KIND = "capturable_nadam"
OPTIMIZER_BETAS = (0.9, 0.98)
OPTIMIZER_BETA3 = 0.9999
OPTIMIZER_ALPHA = 0.0
OPTIMIZER_WARMUP = 0
MUON_NS_STEPS = 0
PRECONDITION_FREQUENCY = 0
MAX_PRECONDITIONER_DIM = 0
ADAFACTOR_BETA2_DECAY = -0.8
NADAM_MOMENTUM_DECAY = 0.004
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
    """Paper-minimal pointwise residual latent dynamics model."""

    def __init__(self):
        super().__init__()
        input_dim = 2 * D_MODEL
        hidden_dim = int(TRANSITION_PROJ_FACTOR * input_dim)
        self.time_projection = nn.Linear(COND_DIM, D_MODEL, bias=False)
        self.input_norm = LayerNorm(input_dim)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, bias=False),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.GELU(),
            nn.Linear(hidden_dim, D_MODEL, bias=False),
        )
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, source_latent, target_token_embeddings, target_condition):
        action = (
            target_token_embeddings
            + self.time_projection(target_condition.detach())[:, None]
        )
        transition_input = self.input_norm(torch.cat((source_latent, action), dim=-1))
        return source_latent + self.mlp(transition_input)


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


def adjacent_time_pair(model, batch: int, device: torch.device):
    source_time = sample_low_discrepancy_time(batch, device)
    stride = (1 - T_EPS) / model.sampling_steps
    target_time = (source_time - stride).clamp_min(0.0)
    return source_time, target_time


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


def categorical_kl_on_support(
    teacher_logits, student_logits, mask, support_start, support_stop
):
    teacher = teacher_logits.float()[..., support_start:support_stop]
    student = student_logits.float()[..., support_start:support_stop]
    teacher_log_probability = F.log_softmax(teacher.detach(), dim=-1)
    student_log_probability = F.log_softmax(student, dim=-1)
    pointwise = F.kl_div(
        student_log_probability,
        teacher_log_probability,
        reduction="none",
        log_target=True,
    ).sum(dim=-1)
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
    source_time, target_time = adjacent_time_pair(model, clean.shape[0], clean.device)
    coupled = sample_coupled_noisy_states(
        model, clean, generation_mask, target_time, source_time
    )

    # The adjacent target is a stop-gradient teacher. Running it first avoids
    # retaining a second backbone activation graph.
    with torch.no_grad():
        teacher_logits, target_latent, target_condition = model._denoise_sequence(
            coupled.target, packed_attention, target_time, return_latent=True
        )
    source_logits, source_latent, _ = model._denoise_sequence(
        coupled.source, packed_attention, source_time, return_latent=True
    )
    target_token_embeddings = model.backbone.vocab_embed(coupled.target)
    source_latent_aux = source_latent.detach() + AUXILIARY_GRADIENT_SCALE * (
        source_latent - source_latent.detach()
    )
    target_token_embeddings_aux = (
        target_token_embeddings.detach()
        + AUXILIARY_GRADIENT_SCALE
        * (target_token_embeddings - target_token_embeddings.detach())
    )
    predicted_target_latent = model.transition(
        source_latent_aux, target_token_embeddings_aux, target_condition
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
    latent_loss = masked_smooth_l1(
        predicted_target_latent, target_latent, packed_attention
    )
    decoder_kl_loss = categorical_kl_on_support(
        teacher_logits,
        predicted_target_logits,
        loss_mask,
        ANSWER_TOKEN_START,
        model.mask_id,
    )
    effective_latent_weight = (
        effective_auxiliary_multiplier * LATENT_LOSS_WEIGHT
    )
    effective_kl_weight = effective_auxiliary_multiplier * DECODER_KL_WEIGHT
    loss = (
        diffusion_loss
        + effective_latent_weight * latent_loss
        + effective_kl_weight * decoder_kl_loss
    )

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
        "replace_mask": coupled.target_reset | coupled.source_reset,
        "target_reset_mask": coupled.target_reset,
        "source_reset_mask": coupled.source_reset,
        "corruption_probability": 1 - coupled.source_alpha,
        "target_corruption_probability": 1 - coupled.target_alpha,
        "time": source_time,
        "target_time": target_time,
        "denoise_logits": source_logits,
        "teacher_logits": teacher_logits,
        "source_latent": source_latent,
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


# Standalone optimizer implementations for the bounded second-wave screen.
#
# AdEMAMix is adapted from Apple ml-ademamix at pinned commit
# c3d73c09f1287e5c33b95189bb0aa7de0a5a7667, pytorch/ademamix.py.
# Copyright (c) 2024 Apple Inc. MIT License: permission is hereby granted,
# free of charge, to any person obtaining a copy of this software and
# associated documentation files (the "Software"), to deal in the Software
# without restriction, including without limitation the rights to use, copy,
# modify, merge, publish, distribute, sublicense, and/or sell copies, subject
# to inclusion of this notice. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT
# WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.
#
# Schedule-Free AdamW is adapted from Meta schedule_free at pinned commit
# 70785b53e778d0e872c0bbb75ff4ee54ee10c291,
# schedulefree/adamw_schedulefree.py. Copyright (c) Meta Platforms, Inc. and
# affiliates. Licensed under Apache-2.0; http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND.
# This adaptation adds an evaluator-lifecycle model mode hook.
#
# BoundedSOAP is adapted from Nikhil Vyas SOAP at pinned commit
# a1e553530fde97d0e6b307d7c82ac6d38b072340, soap.py.
# Copyright (c) 2024 Nikhil Vyas. MIT License: permission is hereby granted,
# free of charge, to any person obtaining a copy of this software and
# associated documentation files (the "Software"), to deal in the Software
# without restriction, including without limitation the rights to use, copy,
# modify, merge, publish, distribute, sublicense, and/or sell copies, subject
# to inclusion of this notice. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT
# WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.
#
# DeviceSafeAdafactor is adapted from the native PyTorch 2.12.1+cu130 API at
# commit 7269437d655783a26cba32aa88195b741ff496aa. Copyright (c) PyTorch
# contributors. BSD-3-Clause licensed. Native AdamW, Muon, and NAdam use the
# same pinned build. No generated source requires a non-Torch dependency.

from torch.optim.optimizer import Optimizer as TorchOptimizer


class AdEMAMix(TorchOptimizer):
    """Apple AdEMAMix with fast/slow first moments and beta3/alpha warmup."""

    def __init__(
        self,
        params,
        lr,
        betas,
        alpha,
        beta3_warmup,
        alpha_warmup,
        eps,
        weight_decay,
    ):
        if lr < 0 or eps < 0 or alpha < 0 or weight_decay < 0:
            raise ValueError("invalid AdEMAMix scalar option")
        if len(betas) != 3 or any(not 0 <= beta < 1 for beta in betas):
            raise ValueError("invalid AdEMAMix betas")
        super().__init__(
            params,
            dict(
                lr=lr,
                betas=betas,
                alpha=alpha,
                beta3_warmup=beta3_warmup,
                alpha_warmup=alpha_warmup,
                eps=eps,
                weight_decay=weight_decay,
            ),
        )

    @staticmethod
    def _linear_warmup(step, end, warmup):
        return end if warmup is None or step >= warmup else end * step / warmup

    @staticmethod
    def _beta3_warmup(step, beta1, beta3, warmup):
        if warmup is None or step >= warmup:
            return beta3
        half_life_1 = math.log(0.5) / math.log(beta1 + 1e-8) - 1
        half_life_3 = math.log(0.5) / math.log(beta3 + 1e-8) - 1
        progress = step / warmup
        half_life = (1 - progress) * half_life_1 + progress * half_life_3
        return math.pow(0.5, 1 / (half_life + 1))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2, beta3_final = group["betas"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError("AdEMAMix does not support sparse gradients")
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg_fast"] = torch.zeros_like(
                        parameter, memory_format=torch.preserve_format
                    )
                    state["exp_avg_slow"] = torch.zeros_like(
                        parameter, memory_format=torch.preserve_format
                    )
                    state["exp_avg_sq"] = torch.zeros_like(
                        parameter, memory_format=torch.preserve_format
                    )
                state["step"] += 1
                step = state["step"]
                alpha = self._linear_warmup(
                    step, group["alpha"], group["alpha_warmup"]
                )
                beta3 = self._beta3_warmup(
                    step, beta1, beta3_final, group["beta3_warmup"]
                )
                fast = state["exp_avg_fast"]
                slow = state["exp_avg_slow"]
                square = state["exp_avg_sq"]
                fast.mul_(beta1).add_(gradient, alpha=1 - beta1)
                slow.mul_(beta3).add_(gradient, alpha=1 - beta3)
                square.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                denominator = square.sqrt().div_(math.sqrt(1 - beta2**step)).add_(
                    group["eps"]
                )
                update = fast.div(1 - beta1**step).add_(slow, alpha=alpha).div_(
                    denominator
                )
                parameter.mul_(1 - group["lr"] * group["weight_decay"])
                parameter.add_(update, alpha=-group["lr"])
        return loss


class AdamWScheduleFree(TorchOptimizer):
    """Meta Schedule-Free AdamW, foreach-backed, with no inner momentum."""

    def __init__(
        self,
        params,
        lr,
        betas,
        eps,
        weight_decay,
        warmup_steps,
        foreach,
    ):
        super().__init__(
            params,
            dict(
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                warmup_steps=warmup_steps,
                r=0.0,
                weight_lr_power=2.0,
                inner_momentum=0.0,
                foreach=foreach,
                k=0,
                train_mode=False,
                weight_sum=0.0,
                lr_max=-1.0,
                scheduled_lr=0.0,
            ),
        )

    @torch.no_grad()
    def eval(self):
        for group in self.param_groups:
            if group["train_mode"]:
                beta1, _ = group["betas"]
                for parameter in group["params"]:
                    state = self.state[parameter]
                    if "z" in state:
                        parameter.lerp_(state["z"], weight=1 - 1 / beta1)
                group["train_mode"] = False

    @torch.no_grad()
    def train(self):
        for group in self.param_groups:
            if not group["train_mode"]:
                beta1, _ = group["betas"]
                for parameter in group["params"]:
                    state = self.state[parameter]
                    if "z" in state:
                        parameter.lerp_(state["z"], weight=1 - beta1)
                group["train_mode"] = True

    @torch.no_grad()
    def step(self, closure=None):
        if not all(group["train_mode"] for group in self.param_groups):
            raise RuntimeError("Schedule-Free optimizer is not in train mode")
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            k = group["k"]
            schedule = (k + 1) / group["warmup_steps"] if k < group["warmup_steps"] else 1.0
            learning_rate = group["lr"] * schedule
            group["scheduled_lr"] = learning_rate
            group["lr_max"] = max(learning_rate, group["lr_max"])
            weight = ((k + 1) ** group["r"]) * (
                group["lr_max"] ** group["weight_lr_power"]
            )
            group["weight_sum"] += weight
            checkpoint_weight = weight / group["weight_sum"] if group["weight_sum"] else 0.0
            active = [p for p in group["params"] if p.grad is not None]
            for parameter in active:
                state = self.state[parameter]
                if "z" not in state:
                    state["z"] = parameter.detach().clone(
                        memory_format=torch.preserve_format
                    )
                    state["exp_avg_sq"] = torch.zeros_like(
                        parameter, memory_format=torch.preserve_format
                    )
            if group["foreach"] and active:
                parameters = tuple(active)
                gradients = tuple(p.grad for p in active)
                squares = tuple(self.state[p]["exp_avg_sq"] for p in active)
                z_values = tuple(self.state[p]["z"] for p in active)
                torch._foreach_mul_(squares, beta2)
                torch._foreach_addcmul_(squares, gradients, gradients, value=1 - beta2)
                denominators = torch._foreach_div(squares, 1 - beta2 ** (k + 1))
                torch._foreach_sqrt_(denominators)
                torch._foreach_add_(denominators, group["eps"])
                normalized = torch._foreach_div(gradients, denominators)
                if group["weight_decay"]:
                    torch._foreach_add_(
                        normalized, parameters, alpha=group["weight_decay"]
                    )
                torch._foreach_lerp_(parameters, z_values, weight=checkpoint_weight)
                torch._foreach_add_(
                    parameters,
                    normalized,
                    alpha=learning_rate * (beta1 * (1 - checkpoint_weight) - 1),
                )
                torch._foreach_sub_(z_values, normalized, alpha=learning_rate)
            else:
                for parameter in active:
                    gradient = parameter.grad
                    state = self.state[parameter]
                    square, z_value = state["exp_avg_sq"], state["z"]
                    square.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                    normalized = gradient.div(
                        square.div(1 - beta2 ** (k + 1)).sqrt().add_(group["eps"])
                    )
                    if group["weight_decay"]:
                        normalized.add_(parameter, alpha=group["weight_decay"])
                    parameter.lerp_(z_value, weight=checkpoint_weight)
                    parameter.add_(
                        normalized,
                        alpha=learning_rate
                        * (beta1 * (1 - checkpoint_weight) - 1),
                    )
                    z_value.sub_(normalized, alpha=learning_rate)
            group["k"] = k + 1
        return loss


def wire_schedule_free_modes(model, optimizer):
    """Synchronize official model.train()/eval() calls with Schedule-Free state."""
    original_train = model.train

    def synchronized_train(mode=True):
        result = original_train(mode)
        optimizer.train() if mode else optimizer.eval()
        return result

    model.train = synchronized_train
    optimizer.train()


class BoundedSOAP(TorchOptimizer):
    """SOAP with factor dimensions capped at 512 and explicit recursive state."""

    def __init__(
        self,
        params,
        lr,
        betas,
        eps,
        weight_decay,
        precondition_frequency,
        max_preconditioner_dim,
    ):
        if not 1 <= max_preconditioner_dim <= 512:
            raise ValueError("SOAP preconditioner cap must be in [1, 512]")
        if precondition_frequency < 1:
            raise ValueError("SOAP precondition frequency must be positive")
        super().__init__(
            params,
            dict(
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                precondition_frequency=precondition_frequency,
                max_preconditioner_dim=max_preconditioner_dim,
            ),
        )

    @staticmethod
    def _project(tensor, bases, back=False):
        projected = tensor
        for basis in bases:
            if basis is None:
                projected = projected.permute(
                    list(range(1, projected.ndim)) + [0]
                )
            else:
                projected = torch.tensordot(
                    projected, basis, dims=[[0], [1 if back else 0]]
                )
        return projected

    @staticmethod
    def _orthogonal_matrices(factors):
        bases = []
        for factor in factors:
            if factor is None:
                bases.append(None)
                continue
            _, basis = torch.linalg.eigh(
                factor.float()
                + 1e-30
                * torch.eye(factor.shape[0], device=factor.device, dtype=torch.float32)
            )
            bases.append(torch.flip(basis, [1]).to(factor.dtype))
        return bases

    def _initialize_preconditioner(self, gradient, state, group):
        cap = group["max_preconditioner_dim"]
        state["GG"] = [
            torch.zeros(size, size, device=gradient.device, dtype=torch.float32)
            if size <= cap
            else None
            for size in gradient.shape
        ]
        if gradient.ndim == 1:
            state["GG"] = [None]
        state["Q"] = None

    def _update_preconditioner(self, gradient, state, group):
        bases = state["Q"]
        if bases is not None:
            state["exp_avg"] = self._project(state["exp_avg"], bases, back=True)
        if gradient.ndim > 1:
            dimensions = list(range(gradient.ndim))
            for axis, factor in enumerate(state["GG"]):
                if factor is None:
                    continue
                contract = [index for index in dimensions if index != axis]
                outer = torch.tensordot(gradient, gradient, dims=[contract, contract])
                factor.lerp_(outer.float(), 1 - group["betas"][1])
        if bases is None:
            state["Q"] = self._orthogonal_matrices(state["GG"])
        elif state["step"] and state["step"] % group["precondition_frequency"] == 0:
            reordered_square = state["exp_avg_sq"]
            new_bases = []
            for axis, (factor, basis) in enumerate(zip(state["GG"], bases, strict=True)):
                if factor is None:
                    new_bases.append(None)
                    continue
                estimates = torch.diag(basis.float().T @ factor.float() @ basis.float())
                order = torch.argsort(estimates, descending=True)
                reordered_square = reordered_square.index_select(axis, order)
                power = factor.float() @ basis.float()[:, order]
                orthogonal, _ = torch.linalg.qr(power)
                new_bases.append(orthogonal.to(basis.dtype))
            state["exp_avg_sq"] = reordered_square
            state["Q"] = new_bases
        if state["step"]:
            state["exp_avg"] = self._project(state["exp_avg"], state["Q"])

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError("SOAP does not support sparse gradients")
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(parameter)
                    state["exp_avg_sq"] = torch.zeros_like(parameter)
                    self._initialize_preconditioner(gradient, state, group)
                    self._update_preconditioner(gradient, state, group)
                    continue
                projected = self._project(gradient, state["Q"])
                state["step"] += 1
                state["exp_avg"].mul_(beta1).add_(projected, alpha=1 - beta1)
                state["exp_avg_sq"].mul_(beta2).addcmul_(
                    projected, projected, value=1 - beta2
                )
                step = state["step"]
                step_size = (
                    group["lr"]
                    * math.sqrt(1 - beta2**step)
                    / (1 - beta1**step)
                )
                normalized = self._project(
                    state["exp_avg"] / state["exp_avg_sq"].sqrt().add_(group["eps"]),
                    state["Q"],
                    back=True,
                )
                parameter.mul_(1 - group["lr"] * group["weight_decay"])
                parameter.add_(normalized, alpha=-step_size)
                self._update_preconditioner(gradient, state, group)
        return loss


class DeviceSafeAdafactor(TorchOptimizer):
    """PyTorch-style Adafactor with one Python group step and device tensor state."""

    def __init__(
        self,
        params,
        lr,
        beta2_decay,
        eps=(None, 1e-3),
        d=1.0,
        weight_decay=0.0,
    ):
        super().__init__(
            params,
            dict(
                lr=lr,
                beta2_decay=beta2_decay,
                eps=eps,
                d=d,
                weight_decay=weight_decay,
                step=0,
                capturable=False,
                device_safe_group_step=True,
            ),
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            group["step"] += 1
            step = group["step"]
            beta2_weight = step ** group["beta2_decay"]
            rho = min(group["lr"], 1 / math.sqrt(step))
            eps1, eps2 = group["eps"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse or torch.is_complex(parameter):
                    raise RuntimeError("Adafactor requires dense real gradients")
                state = self.state[parameter]
                if not state:
                    if gradient.ndim > 1:
                        row_shape = list(gradient.shape)
                        row_shape[-1] = 1
                        column_shape = list(gradient.shape)
                        column_shape[-2] = 1
                        state["row_var"] = gradient.new_zeros(row_shape)
                        state["col_var"] = gradient.new_zeros(column_shape)
                    else:
                        state["variance"] = torch.zeros_like(gradient)
                epsilon = torch.finfo(parameter.dtype).eps if eps1 is None else eps1
                alpha = max(
                    eps2, float(parameter.norm().item()) / math.sqrt(parameter.numel())
                ) * rho
                parameter.mul_(1 - group["lr"] * group["weight_decay"])
                if gradient.ndim > 1:
                    row = state["row_var"]
                    column = state["col_var"]
                    row_mean = gradient.norm(dim=-1, keepdim=True).square_().div_(
                        gradient.size(-1)
                    )
                    column_mean = gradient.norm(dim=-2, keepdim=True).square_().div_(
                        gradient.size(-2)
                    )
                    row.lerp_(row_mean, beta2_weight)
                    column.lerp_(column_mean, beta2_weight)
                    variance = row @ column
                    variance.div_(row.mean(dim=-2, keepdim=True).clamp_(min=epsilon))
                else:
                    state["variance"].lerp_(gradient.square(), beta2_weight)
                    variance = state["variance"].clone()
                update = variance.clamp_(min=epsilon * epsilon).rsqrt_().mul_(gradient)
                clipping = max(
                    1.0,
                    float(update.norm().item())
                    / (math.sqrt(update.numel()) * group["d"]),
                )
                parameter.add_(update, alpha=-alpha / clipping)
        return loss


class HybridOptimizer(TorchOptimizer):
    """Scheduler-visible facade over disjoint native Muon and AdamW children."""

    def __init__(self, optimizers):
        self.optimizers = list(optimizers)
        self.param_groups = [
            group for optimizer in self.optimizers for group in optimizer.param_groups
        ]
        self.state = {}
        self.defaults = {}
        self._step_count = 0

    def zero_grad(self, set_to_none=True):
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("hybrid optimizer does not support closures")
        for optimizer in self.optimizers:
            optimizer.step()
        self._step_count += 1

    def state_dict(self):
        return {
            "schema_version": 1,
            "children": [optimizer.state_dict() for optimizer in self.optimizers],
        }

    def load_state_dict(self, state_dict):
        if state_dict.get("schema_version") != 1:
            raise ValueError("hybrid optimizer state schema differs")
        children = state_dict.get("children")
        if not isinstance(children, list) or len(children) != len(self.optimizers):
            raise ValueError("hybrid child state coverage differs")
        for optimizer, state in zip(self.optimizers, children, strict=True):
            optimizer.load_state_dict(state)
        self.param_groups = [
            group for optimizer in self.optimizers for group in optimizer.param_groups
        ]


def _wave2_trainable_named_parameters(model):
    named = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if len(named) != 55 or sum(parameter.numel() for _, parameter in named) != 15_500_052:
        raise ValueError("fixed p1 trainable-parameter contract changed")
    return named


def build_advanced_optimizer(model, spec):
    named = _wave2_trainable_named_parameters(model)
    parameters = [parameter for _, parameter in named]
    cuda = spec.device_type == "cuda"
    common = {"lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY}
    scheduler = None
    if OPTIMIZER_KIND == "fused_adamw":
        optimizer = torch.optim.AdamW(
            parameters,
            betas=OPTIMIZER_BETAS,
            eps=ADAM_EPS,
            capturable=cuda,
            fused=cuda,
            **common,
        )
    elif OPTIMIZER_KIND == "ademamix":
        optimizer = AdEMAMix(
            parameters,
            betas=(*OPTIMIZER_BETAS, OPTIMIZER_BETA3),
            alpha=OPTIMIZER_ALPHA,
            beta3_warmup=OPTIMIZER_WARMUP,
            alpha_warmup=OPTIMIZER_WARMUP,
            eps=ADAM_EPS,
            **common,
        )
    elif OPTIMIZER_KIND == "schedule_free_adamw":
        optimizer = AdamWScheduleFree(
            parameters,
            betas=OPTIMIZER_BETAS,
            eps=ADAM_EPS,
            warmup_steps=OPTIMIZER_WARMUP,
            foreach=cuda,
            **common,
        )
        wire_schedule_free_modes(model, optimizer)
    elif OPTIMIZER_KIND == "bounded_soap":
        optimizer = BoundedSOAP(
            parameters,
            betas=OPTIMIZER_BETAS,
            eps=ADAM_EPS,
            precondition_frequency=PRECONDITION_FREQUENCY,
            max_preconditioner_dim=MAX_PRECONDITIONER_DIM,
            **common,
        )
    elif OPTIMIZER_KIND == "device_safe_adafactor":
        optimizer = DeviceSafeAdafactor(
            parameters,
            beta2_decay=ADAFACTOR_BETA2_DECAY,
            eps=(None, 1e-3),
            d=1.0,
            **common,
        )
    elif OPTIMIZER_KIND == "capturable_nadam":
        optimizer = torch.optim.NAdam(
            parameters,
            betas=OPTIMIZER_BETAS,
            eps=ADAM_EPS,
            momentum_decay=NADAM_MOMENTUM_DECAY,
            decoupled_weight_decay=True,
            capturable=cuda,
            foreach=cuda,
            **common,
        )
    elif OPTIMIZER_KIND == "native_muon":
        excluded = {
            "backbone.vocab_embed.embedding",
            "backbone.output_layer.linear.weight",
        }
        muon_named = [
            (name, parameter)
            for name, parameter in named
            if parameter.ndim == 2 and name not in excluded
        ]
        muon_ids = {id(parameter) for _, parameter in muon_named}
        fallback_named = [
            (name, parameter) for name, parameter in named if id(parameter) not in muon_ids
        ]
        if (
            len(muon_named),
            sum(parameter.numel() for _, parameter in muon_named),
            len(fallback_named),
            sum(parameter.numel() for _, parameter in fallback_named),
        ) != (27, 15_450_112, 28, 49_940):
            raise ValueError("exact Muon/fallback grouping changed")
        muon = torch.optim.Muon(
            [parameter for _, parameter in muon_named],
            momentum=0.95,
            nesterov=True,
            ns_steps=MUON_NS_STEPS,
            adjust_lr_fn="match_rms_adamw",
            **common,
        )
        fallback = torch.optim.AdamW(
            [parameter for _, parameter in fallback_named],
            betas=OPTIMIZER_BETAS,
            eps=ADAM_EPS,
            capturable=cuda,
            fused=cuda,
            **common,
        )
        optimizer = HybridOptimizer([muon, fallback])
    else:
        raise ValueError(f"unknown OPTIMIZER_KIND={OPTIMIZER_KIND!r}")
    if OPTIMIZER_KIND != "schedule_free_adamw":
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    return OptimizerBundle(optimizer=optimizer, scheduler=scheduler)


def build_optimizer(model, spec: OptimizerSpec):
    return build_advanced_optimizer(model, spec)

SUBMISSION = Submission(
    build_model=build_model,
    build_optimizer=build_optimizer,
    token_training_loss=token_training_loss,
    batch_size=TRAIN_BATCH_SIZE,
    eval_batch_size=EVAL_BATCH_SIZE,
    max_steps=MAX_STEPS,
)
