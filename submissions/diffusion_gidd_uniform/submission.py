"""PDiff DiT + uniform constant-pi GIDD, adapted to One Layer Deeper.

The model, constant-pi objective, and adaptive sampler follow the current
PDiff working tree's no-mask ``p_uniform=1`` path.  The benchmark adapter keeps
the prompt and completion canvas separate internally, then converts sampled
answer tokens to the evaluator's required one-hot logits.
"""

from __future__ import annotations

import math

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


# PDiff configs/model/dit_4l256d.yaml.
D_MODEL = 256
COND_DIM = 128
NUM_BLOCKS = 4
NUM_HEADS = 4
MLP_RATIO = 4

# PDiff configs/gidd_brevo1_paper_aligned_nplus2.yaml.
T_EPS = 1e-4
MIN_LOSS_WEIGHT = 0.1
MAX_LOSS_WEIGHT = 1.0
PAD_CORRUPTION_RATE = 0.5
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.03
BETAS = (0.9, 0.98)
ADAM_EPS = 1e-6
WARMUP_STEPS = 30
MAX_STEPS = 100_000
LR_MIN_FACTOR = 0.1
TRAIN_BATCH_SIZE = 256
EVAL_BATCH_SIZE = 256
GRADIENT_ACCUMULATION_STEPS = 1

# Squaring-mod benchmark answers use only decimal digit IDs 7--16. IDs 0--6
# are conditioning/control symbols and must not enter the completion process.
ANS_TOKEN_ID = 5
ANSWER_TOKEN_START = 7


class Config:
    def __init__(self, vocab_size: int, max_seq_len: int) -> None:
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len


class LayerNorm(nn.Module):
    """The float32 normalization used by PDiff's DiT."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.width = width

    def forward(self, x: Tensor) -> Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            normalized = F.layer_norm(x.float(), (self.width,))
        return normalized * self.weight


def _modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1 + scale) + shift


def _rotate_half(x: Tensor) -> Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class Rotary(nn.Module):
    def __init__(self, width: int, base: int = 10_000) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            base ** (torch.arange(0, width, 2, dtype=torch.float32) / width)
        )
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, length: int, device: torch.device) -> tuple[Tensor, Tensor]:
        positions = torch.arange(length, device=device, dtype=torch.float32)
        frequencies = torch.outer(positions, self.inv_freq.float())
        angles = torch.cat((frequencies, frequencies), dim=-1)
        return (
            angles.cos()[None, None, :, :],
            angles.sin()[None, None, :, :],
        )


class TimestepEmbedder(nn.Module):
    def __init__(self, width: int, frequency_width: int = 256) -> None:
        super().__init__()
        self.frequency_width = frequency_width
        self.mlp = nn.Sequential(
            nn.Linear(frequency_width, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )

    def forward(self, time: Tensor) -> Tensor:
        half = self.frequency_width // 2
        frequencies = torch.exp(
            -math.log(10_000)
            * torch.arange(half, device=time.device, dtype=torch.float32)
            / half
        )
        angles = time.float()[:, None] * frequencies[None]
        embedding = torch.cat((angles.cos(), angles.sin()), dim=-1)
        return self.mlp(embedding)


class EmbeddingLayer(nn.Module):
    def __init__(self, width: int, vocab_size: int) -> None:
        super().__init__()
        self.embedding = nn.Parameter(torch.empty(vocab_size, width))
        nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

    def forward(self, tokens: Tensor) -> Tensor:
        return self.embedding[tokens]


class DiTBlock(nn.Module):
    """PDiff's bidirectional AdaLN DiT block using torch SDPA."""

    def __init__(self) -> None:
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

    def forward(
        self,
        x: Tensor,
        condition: Tensor,
        rotary: tuple[Tensor, Tensor],
        key_mask: Tensor,
    ) -> Tensor:
        modulation = self.adaLN_modulation(condition)[:, None, :]
        (
            shift_attn,
            scale_attn,
            gate_attn,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = modulation.chunk(6, dim=-1)

        residual = x
        hidden = _modulate(self.norm1(x), shift_attn, scale_attn)
        batch, length, _ = hidden.shape
        qkv = self.attn_qkv(hidden).view(
            batch, length, 3, NUM_HEADS, D_MODEL // NUM_HEADS
        )
        query, key, value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        cosine, sine = rotary
        cosine = cosine.to(dtype=query.dtype)
        sine = sine.to(dtype=query.dtype)
        query = query * cosine + _rotate_half(query) * sine
        key = key * cosine + _rotate_half(key) * sine
        attention = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=key_mask[:, None, None, :],
            dropout_p=0.0,
        )
        attention = attention.transpose(1, 2).reshape(batch, length, D_MODEL)
        x = residual + gate_attn * self.attn_out(attention)

        hidden = _modulate(self.norm2(x), shift_mlp, scale_mlp)
        return x + gate_mlp * self.mlp(hidden)


class DiTFinalLayer(nn.Module):
    def __init__(self, output_size: int) -> None:
        super().__init__()
        self.norm = LayerNorm(D_MODEL)
        self.adaLN_modulation = nn.Linear(COND_DIM, 2 * D_MODEL)
        self.linear = nn.Linear(D_MODEL, output_size)
        nn.init.zeros_(self.adaLN_modulation.weight)
        nn.init.zeros_(self.adaLN_modulation.bias)

    def forward(self, x: Tensor, condition: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(condition)[:, None, :].chunk(2, dim=-1)
        return self.linear(_modulate(self.norm(x), shift, scale))


class DiT(nn.Module):
    """The PDiff 4L/256d full-attention DiT backbone."""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.vocab_embed = EmbeddingLayer(D_MODEL, vocab_size)
        self.sigma_map = TimestepEmbedder(COND_DIM)
        self.rotary = Rotary(D_MODEL // NUM_HEADS)
        self.blocks = nn.ModuleList(DiTBlock() for _ in range(NUM_BLOCKS))
        self.output_layer = DiTFinalLayer(vocab_size)

    def forward(
        self,
        tokens: Tensor,
        sigma: Tensor,
        attention_mask: Tensor,
    ) -> Tensor:
        hidden = self.vocab_embed(tokens)
        # Time-conditioned p1 routes the diffusion noise level through AdaLN.
        condition = F.silu(self.sigma_map(sigma))
        rotary = self.rotary(hidden.shape[1], hidden.device)
        key_mask = attention_mask.to(device=hidden.device, dtype=torch.bool)
        for block in self.blocks:
            hidden = block(hidden, condition, rotary, key_mask)
        return self.output_layer(hidden, condition)


class GIDDModel(nn.Module):
    """Conditional completion wrapper for the uniform GIDD endpoint."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.config = Config(spec.vocab_size, spec.max_seq_len)
        self.time_conditioning = True
        self.external_vocab_size = spec.vocab_size
        self.ans_id = ANS_TOKEN_ID
        # E1 outputs are at most three decimal digits, followed by internal EOS.
        self.canvas_length = 4
        # The evaluator's max_seq_len describes the conditioning input only.
        # Internally restore the public ANS boundary omitted by the evaluator's
        # separate-input/output representation. It is fixed and uncorrupted.
        self.model_length = spec.max_seq_len + 1 + self.canvas_length
        self.sampling_steps = self.model_length - 1

        # These are internal completion symbols. They never cross the public
        # vocabulary boundary; the final adapter exposes only benchmark tokens.
        self.eos_id = spec.vocab_size
        self.pad_id = spec.vocab_size + 1
        self.mask_id = spec.vocab_size + 2
        self.internal_vocab_size = spec.vocab_size + 3
        self.backbone = DiT(self.internal_vocab_size)

        # Uniform p1 support is the answer alphabet plus internal EOS/PAD.
        # Conditioning/control IDs 0--6 and MASK have exact structural zero.
        pi = torch.zeros(self.internal_vocab_size, dtype=torch.float32)
        pi[ANSWER_TOKEN_START : self.mask_id] = 1.0
        pi /= pi.sum()
        self.register_buffer("pi", pi, persistent=False)

    def _sample_prior(self, shape: tuple[int, ...], device: torch.device) -> Tensor:
        # [ANSWER_TOKEN_START, mask_id) is digits plus internal EOS/PAD.
        return torch.randint(
            low=ANSWER_TOKEN_START,
            high=self.mask_id,
            size=shape,
            device=device,
            dtype=torch.long,
        )

    def _pack_prompt(
        self,
        prompt: Tensor,
        prompt_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Pack ``condition, ANS, answer region`` into one fixed sequence."""

        prompt_mask = prompt_mask.to(device=prompt.device, dtype=torch.bool)
        batch = prompt.shape[0]
        positions = torch.arange(self.model_length, device=prompt.device)[None]
        prompt_lengths = prompt_mask.sum(dim=1)
        prompt_positions = torch.arange(prompt.shape[1], device=prompt.device)[None]
        expected_prompt_mask = prompt_positions < prompt_lengths[:, None]
        if not torch.equal(prompt_mask, expected_prompt_mask):
            raise ValueError("conditioning attention mask must be left aligned")
        if bool(prompt_lengths.gt(self.config.max_seq_len).any().item()):
            raise ValueError("conditioning input exceeds the configured model length")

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
        attention_mask = (positions < answer_starts[:, None]) | generation_mask
        return tokens, attention_mask, generation_mask

    def _clean_sequence(
        self,
        prompt: Tensor,
        prompt_mask: Tensor,
        labels: Tensor,
        valid_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        tokens, attention_mask, generation_mask = self._pack_prompt(
            prompt, prompt_mask
        )
        valid_mask = valid_mask.to(device=labels.device, dtype=torch.bool)
        target_lengths = valid_mask.sum(dim=1)
        target_positions = torch.arange(labels.shape[1], device=labels.device)[None]
        if not torch.equal(valid_mask, target_positions < target_lengths[:, None]):
            raise ValueError("answer labels must be left aligned")

        prompt_lengths = prompt_mask.to(torch.long).sum(dim=1)
        if bool(
            (prompt_lengths + 1 + target_lengths + 1 > self.model_length).any().item()
        ):
            raise ValueError("answer plus EOS exceeds the configured model length")

        # Supervise the full generated canvas: answer, EOS, and every trailing
        # PAD position. This matches the clean fixed-length suffix that is
        # corrupted during p1 training.
        loss_mask = generation_mask.clone()
        row, source = valid_mask.nonzero(as_tuple=True)
        if row.numel() > 0:
            destination = prompt_lengths[row] + 1 + source
            tokens[row, destination] = labels[row, source]
            loss_mask[row, destination] = True
        eos_positions = prompt_lengths + 1 + target_lengths
        rows = torch.arange(tokens.shape[0], device=tokens.device)
        tokens[rows, eos_positions] = self.eos_id
        loss_mask[rows, eos_positions] = True
        return tokens, attention_mask, generation_mask, loss_mask

    def _denoise_sequence(
        self,
        tokens: Tensor,
        attention_mask: Tensor,
        time: Tensor,
    ) -> Tensor:
        sigma = -torch.log1p(-time.clamp(max=1 - T_EPS))
        return self.backbone(tokens, sigma, attention_mask)

    def _forbid_mask(self, logits: Tensor) -> Tensor:
        logits = logits.clone()
        logits[..., :ANSWER_TOKEN_START] = -torch.inf
        logits[..., self.mask_id] = -torch.inf
        return logits

    @torch.no_grad()
    def _adaptive_sample(
        self, prompt: Tensor, prompt_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        """PDiff's no-mask p1 adaptive greedy top-1 sampler."""

        sequence, attention_mask, generation_mask = self._pack_prompt(
            prompt, prompt_mask
        )
        prior = self._sample_prior(sequence.shape, device=sequence.device)
        sequence = torch.where(generation_mask, prior, sequence)
        batch = prompt.shape[0]
        timesteps = torch.linspace(
            1 - T_EPS,
            T_EPS,
            self.sampling_steps + 1,
            device=prompt.device,
        )
        for step in range(self.sampling_steps):
            time = timesteps[step].expand(batch)
            # Normalize only over pi's supported answer/EOS/PAD symbols.
            clean_logits = self._forbid_mask(
                self._denoise_sequence(sequence, attention_mask, time)
            )[..., : self.mask_id]
            clean_probabilities = clean_logits.float().softmax(dim=-1)
            current_probabilities = clean_probabilities.gather(
                -1, sequence.unsqueeze(-1)
            ).squeeze(-1)
            best_probabilities, predicted = clean_probabilities.max(dim=-1)
            # Generalized GIDD confidence: pi(z_t) *
            # (max_x p_theta(x|z_t) - p_theta(z_t|z_t)). Unlike the masked
            # endpoint, every position remains revisable on every iteration.
            confidence = self.pi[sequence].to(clean_probabilities.dtype) * (
                best_probabilities - current_probabilities
            )
            confidence.masked_fill_(~generation_mask, -torch.inf)
            selected_position = confidence.argmax(dim=-1, keepdim=True)
            selected_token = predicted.gather(1, selected_position)
            sequence.scatter_(1, selected_position, selected_token)
        return sequence, generation_mask

    def extract_answer_tokens(
        self,
        sampled_sequence: Tensor,
        generation_mask: Tensor,
    ) -> list[list[int]]:
        """Return the generated suffix before EOS with PAD removed."""

        answers: list[list[int]] = []
        for sequence_row, generation_row in zip(
            sampled_sequence.detach().cpu(),
            generation_mask.detach().cpu(),
            strict=True,
        ):
            answer: list[int] = []
            for token in sequence_row[generation_row].tolist():
                token = int(token)
                if token == self.eos_id:
                    break
                if token != self.pad_id:
                    answer.append(token)
            answers.append(answer)
        return answers

    def _sampled_tokens_to_logits(
        self,
        sampled_sequence: Tensor,
        generation_mask: Tensor,
        input_ids: Tensor,
        attention_mask: Tensor,
    ) -> Tensor:
        """Compatibility projection; strict evaluation uses extracted answers."""

        batch, input_width = input_ids.shape
        extracted = self.extract_answer_tokens(sampled_sequence, generation_mask)
        input_lengths = attention_mask.to(torch.long).sum(dim=1)
        logits = torch.zeros(
            batch,
            input_width,
            self.external_vocab_size,
            device=input_ids.device,
            dtype=torch.float32,
        )
        for row, answer in enumerate(extracted):
            start = int(input_lengths[row].item()) - len(answer)
            for offset, token in enumerate(answer):
                destination = start + offset
                if 0 <= destination < input_width and token < self.external_vocab_size:
                    logits[row, destination, token] = 1.0
        return logits

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, object]:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)

        if self.training:
            # The evaluator requires logits before it supplies labels to the
            # token loss. Avoid a throwaway denoising pass here; the custom loss
            # below performs the single, actual corrupted-answer forward.
            logits = torch.zeros(
                input_ids.shape[0],
                input_ids.shape[1],
                self.external_vocab_size,
                device=input_ids.device,
                dtype=torch.float32,
            )
            auxiliary = (self, input_ids, attention_mask)
            return logits, auxiliary

        sampled, generation_mask = self._adaptive_sample(input_ids, attention_mask)
        return (
            self._sampled_tokens_to_logits(
                sampled, generation_mask, input_ids, attention_mask
            ),
            (sampled, generation_mask),
        )


def _sample_low_discrepancy_time(batch: int, device: torch.device) -> Tensor:
    time = torch.arange(batch, device=device, dtype=torch.float32) / max(batch, 1)
    time = (time + torch.rand(1, device=device, dtype=torch.float32)).fmod(1.0)
    return (1 - 2 * T_EPS) * time + T_EPS


def _token_corruption_probability(
    model: GIDDModel,
    clean: Tensor,
    time: Tensor,
) -> Tensor:
    """Use a slower endpoint-preserving corruption path for clean PAD tokens."""

    base_time = time[:, None].expand_as(clean)
    pad_time = -torch.expm1(PAD_CORRUPTION_RATE * torch.log1p(-base_time))
    return torch.where(clean.eq(model.pad_id), pad_time, base_time)


def _stable_constant_pi_loss(
    model: GIDDModel,
    logits: Tensor,
    clean: Tensor,
    noisy: Tensor,
    time: Tensor,
    loss_mask: Tensor,
) -> Tensor:
    """Current PDiff no-mask p1 GiddLossConstantPi."""

    if not bool(loss_mask.any().item()):
        raise ValueError("constant-pi loss requires supervised suffix tokens")
    clean_tokens = clean[loss_mask]
    noisy_tokens = noisy[loss_mask]
    supported = (
        clean_tokens.ge(ANSWER_TOKEN_START)
        & clean_tokens.lt(model.mask_id)
        & noisy_tokens.ge(ANSWER_TOKEN_START)
        & noisy_tokens.lt(model.mask_id)
    )
    if not bool(supported.all().item()):
        raise ValueError("constant-pi loss received a token outside pi support")

    # Slice away structural-zero output dimensions before log-softmax. Keeping
    # them as -inf produces finite values but NaN gradients through log-softmax.
    calculation_logits = logits.float()[loss_mask][
        ..., ANSWER_TOKEN_START : model.mask_id
    ]
    clean_on_support = clean_tokens - ANSWER_TOKEN_START
    noisy_on_support = noisy_tokens - ANSWER_TOKEN_START
    base_time = time[:, None].expand_as(clean)[loss_mask]
    token_time = _token_corruption_probability(model, clean, time)[loss_mask]

    time64 = token_time.to(torch.float64)
    pad_rate = torch.where(
        clean_tokens.eq(model.pad_id), PAD_CORRUPTION_RATE, 1.0
    ).to(torch.float64)
    alpha_ratio = pad_rate / (1 - base_time.to(torch.float64))
    is_clean = noisy_tokens.eq(clean_tokens).to(torch.float64)
    pi_values = model.pi[clean_tokens].to(torch.float64)
    weight_changed = 1 / time64
    weight_clean = pi_values / (1 - time64 + time64 * pi_values)
    elbo_weights = (
        is_clean * weight_clean + (1 - is_clean) * weight_changed
    ) * alpha_ratio
    loss_weights = elbo_weights.clamp(MIN_LOSS_WEIGHT, MAX_LOSS_WEIGHT)
    # Retain exact structural zeros outside the answer/EOS/PAD support.
    loss_weights.masked_fill_(elbo_weights == 0, 0)
    loss_weights = loss_weights.to(torch.float32)

    log_prediction = F.log_softmax(calculation_logits, dim=-1)
    log_clean = torch.full_like(log_prediction, -torch.inf)
    log_clean.scatter_(-1, clean_on_support.unsqueeze(-1), 0.0)

    log_one_minus_time = torch.log1p(-token_time.float())[:, None]
    log_time = token_time.float().log()[:, None]
    log_pi = model.pi[ANSWER_TOKEN_START : model.mask_id].float().log()[None, :]
    log_q = torch.logaddexp(log_clean + log_one_minus_time, log_time + log_pi)
    log_p = torch.logaddexp(
        log_prediction + log_one_minus_time, log_time + log_pi
    )
    log_q = log_q.clamp_min(-1e6)
    log_p = log_p.clamp_min(-1e6)

    kl = F.kl_div(log_p, log_q, reduction="none", log_target=True).sum(dim=-1)
    log_q_noisy = log_q.gather(-1, noisy_on_support.unsqueeze(-1)).squeeze(-1)
    log_p_noisy = log_p.gather(-1, noisy_on_support.unsqueeze(-1)).squeeze(-1)
    log_ratio = log_q_noisy - log_p_noisy
    active = loss_weights.ne(0) | elbo_weights.ne(0)
    active_log_ratio = torch.where(active, log_ratio, torch.zeros_like(log_ratio))
    importance = torch.expm1(active_log_ratio) - active_log_ratio
    per_token = loss_weights * (kl + importance)
    return per_token.mean()


def token_training_loss(batch: TokenLossBatch) -> Tensor:
    model, prompt, prompt_mask = batch.auxiliary
    clean, attention_mask, generation_mask, loss_mask = model._clean_sequence(
        prompt,
        prompt_mask,
        batch.labels,
        batch.valid_mask,
    )
    time = _sample_low_discrepancy_time(clean.shape[0], clean.device)
    corruption_probability = _token_corruption_probability(model, clean, time)
    replace_with_uniform = generation_mask & (
        torch.rand(clean.shape, device=clean.device, dtype=torch.float32)
        < corruption_probability
    )
    uniform_draw = model._sample_prior(clean.shape, device=clean.device)
    noisy = torch.where(replace_with_uniform, uniform_draw, clean)
    logits = model._denoise_sequence(noisy, attention_mask, time)
    return _stable_constant_pi_loss(
        model, logits, clean, noisy, time, loss_mask
    )


def build_model(spec: ModelSpec) -> GIDDModel:
    model = GIDDModel(spec)
    assert_model_state(model, spec)
    return model


def _lr_factor(step: int) -> float:
    if step < WARMUP_STEPS:
        start = 1e-6 / LEARNING_RATE
        return start + (1 - start) * (step / WARMUP_STEPS)
    progress = min(
        max((step - WARMUP_STEPS) / (MAX_STEPS - WARMUP_STEPS), 0.0), 1.0
    )
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return LR_MIN_FACTOR + (1 - LR_MIN_FACTOR) * cosine


def build_optimizer(model: nn.Module, spec: OptimizerSpec) -> OptimizerBundle:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=BETAS,
        eps=ADAM_EPS,
        weight_decay=WEIGHT_DECAY,
        capturable=spec.device_type == "cuda",
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_factor)
    return OptimizerBundle(optimizer=optimizer, scheduler=scheduler)


SUBMISSION = Submission(
    build_model=build_model,
    build_optimizer=build_optimizer,
    token_training_loss=token_training_loss,
    batch_size=TRAIN_BATCH_SIZE,
    eval_batch_size=EVAL_BATCH_SIZE,
    max_steps=MAX_STEPS,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
)
