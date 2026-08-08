from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import torch

from benchmark import ModelSpec, OptimizerSpec, count_model_state_elements
from benchmark.runner import _load_submission_file
from benchmark.validation import validate_optimizer, validate_submission
from submission_validation import validate_submission_source

ROOT = Path(__file__).resolve().parents[1]
NEXTLAT_P0_PATH = ROOT / "submissions/nextlat_dlms_p0/submission.py"
PLAIN_PATH = ROOT / "submissions/dlms/submission.py"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class NextLatDLMSP0Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)
        cls.nextlat = load_module(NEXTLAT_P0_PATH, "test_nextlat_p0_submission")
        cls.plain = load_module(PLAIN_PATH, "test_plain_p0_reference")

    @staticmethod
    def spec(max_seq_len: int = 4, ceiling: int = 500_000_000) -> ModelSpec:
        return ModelSpec(17, max_seq_len, ceiling)

    def plain_p0_model(self, max_seq_len: int = 4):
        model = self.plain.GIDDModel(self.spec(max_seq_len=max_seq_len), "p0")
        # The standalone p1 plain file selects this false setting through its
        # endpoint constant when materialized as the p0 variant.
        model.backbone.time_conditioned = False
        return model

    def test_endpoint_and_exact_absorbing_coupled_marginals(self) -> None:
        module = self.nextlat
        self.assertEqual(module.ENDPOINT, "p0")
        self.assertFalse(module.TIME_CONDITIONING)
        torch.manual_seed(731)
        model = module.build_model(self.spec())
        self.assertEqual(model.endpoint, "p0")
        self.assertEqual(model.pi[model.mask_id].item(), 1.0)
        self.assertEqual(torch.count_nonzero(model.pi).item(), 1)

        samples = 120_000
        clean = torch.empty(samples, 3, dtype=torch.long)
        clean[:, 0] = module.ANSWER_TOKEN_START
        clean[:, 1] = model.pad_id
        clean[:, 2] = 3
        generation_mask = torch.tensor([True, True, False]).expand_as(clean)
        target_time = torch.full((samples,), 0.20)
        source_time = torch.full((samples,), 0.65)
        pair = module.sample_coupled_noisy_states(
            model, clean, generation_mask, target_time, source_time
        )

        expected_target_alpha = torch.tensor([0.80, 0.80**module.PAD_CORRUPTION_RATE])
        expected_source_alpha = torch.tensor([0.35, 0.35**module.PAD_CORRUPTION_RATE])
        self.assertTrue(
            torch.allclose(pair.target_alpha[0, :2], expected_target_alpha, atol=1e-7)
        )
        self.assertTrue(
            torch.allclose(pair.source_alpha[0, :2], expected_source_alpha, atol=1e-7)
        )
        self.assertTrue(torch.equal(pair.target[:, 2], clean[:, 2]))
        self.assertTrue(torch.equal(pair.source[:, 2], clean[:, 2]))
        self.assertFalse(bool(pair.target_reset[:, 2].any()))
        self.assertFalse(bool(pair.source_reset[:, 2].any()))

        for column in range(2):
            target_clean = pair.target[:, column].eq(clean[0, column])
            source_clean = pair.source[:, column].eq(clean[0, column])
            self.assertTrue(
                pair.target[:, column]
                .masked_select(~target_clean)
                .eq(model.mask_id)
                .all()
            )
            self.assertTrue(
                pair.source[:, column]
                .masked_select(~source_clean)
                .eq(model.mask_id)
                .all()
            )
            # Absorption makes a target MASK impossible to unmask at the later time.
            self.assertFalse(bool((~target_clean & source_clean).any()))
            self.assertAlmostEqual(
                target_clean.float().mean().item(),
                expected_target_alpha[column].item(),
                delta=0.0045,
            )
            self.assertAlmostEqual(
                source_clean.float().mean().item(),
                expected_source_alpha[column].item(),
                delta=0.0045,
            )
            self.assertAlmostEqual(
                (target_clean & ~source_clean).float().mean().item(),
                (expected_target_alpha[column] - expected_source_alpha[column]).item(),
                delta=0.0045,
            )

        zero_target = module.sample_coupled_noisy_states(
            model,
            clean[:64],
            generation_mask[:64],
            torch.zeros(64),
            torch.full((64,), 0.2),
        )
        self.assertTrue(torch.equal(zero_target.target, clean[:64]))
        self.assertFalse(bool(zero_target.target_reset.any()))

    def test_adjacent_pair_is_one_reverse_sampling_stride(self) -> None:
        module = self.nextlat
        model = module.build_model(self.spec(max_seq_len=12))
        torch.manual_seed(99)
        source, target = module.adjacent_time_pair(model, 2048, torch.device("cpu"))
        stride = (1 - module.T_EPS) / model.sampling_steps
        self.assertTrue((source > target).all())
        self.assertTrue((target >= 0).all())
        unclamped = target > 0
        self.assertTrue(
            torch.allclose(
                source[unclamped] - target[unclamped],
                torch.full_like(source[unclamped], stride),
            )
        )
        self.assertTrue(torch.all(source[~unclamped] <= stride))

    def test_p0_corruption_and_diffusion_loss_match_plain_dlms(self) -> None:
        module = self.nextlat
        nextlat_model = module.build_model(self.spec())
        plain_model = self.plain_p0_model()
        clean = torch.tensor(
            [
                [module.ANSWER_TOKEN_START, nextlat_model.eos_id, nextlat_model.pad_id],
                [
                    module.ANSWER_TOKEN_START + 2,
                    nextlat_model.pad_id,
                    nextlat_model.eos_id,
                ],
            ]
        )
        noisy = clean.clone()
        noisy[0, 0] = nextlat_model.mask_id
        noisy[0, 2] = nextlat_model.mask_id
        noisy[1, 1] = nextlat_model.mask_id
        times = torch.tensor([0.25, 0.70])
        loss_mask = torch.ones_like(clean, dtype=torch.bool)
        torch.manual_seed(313)
        logits = torch.randn(2, 3, nextlat_model.internal_vocab_size)

        self.assertTrue(
            torch.equal(
                module.token_corruption_probability(nextlat_model, clean, times),
                self.plain.token_corruption_probability(plain_model, clean, times),
            )
        )
        actual, actual_terms = module.stable_constant_pi_loss(
            nextlat_model,
            logits,
            clean,
            noisy,
            times,
            loss_mask,
            return_terms=True,
        )
        expected, expected_terms = self.plain.stable_constant_pi_loss(
            plain_model,
            logits,
            clean,
            noisy,
            times,
            loss_mask,
            return_terms=True,
        )
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(actual_terms.keys(), expected_terms.keys())
        for name in actual_terms:
            self.assertTrue(torch.equal(actual_terms[name], expected_terms[name]), name)

        # p0 predicts clean suffix tokens: prefix and absorbing-MASK logits are excluded.
        altered = logits.clone()
        altered[..., : module.ANSWER_TOKEN_START] += 10_000
        altered[..., nextlat_model.mask_id] -= 10_000
        unchanged = module.stable_constant_pi_loss(
            nextlat_model, altered, clean, noisy, times, loss_mask
        )
        self.assertTrue(torch.equal(actual, unchanged))
        invalid_clean = clean.clone()
        invalid_clean[0, 0] = nextlat_model.mask_id
        with self.assertRaisesRegex(ValueError, "outside suffix support"):
            module.stable_constant_pi_loss(
                nextlat_model, logits, invalid_clean, noisy, times, loss_mask
            )

    def test_decoder_kl_is_detached_and_restricted_to_clean_p0_support(self) -> None:
        module = self.nextlat
        model = module.build_model(self.spec())
        teacher = torch.randn(2, 4, model.internal_vocab_size, requires_grad=True)
        student = torch.randn(2, 4, model.internal_vocab_size, requires_grad=True)
        mask = torch.tensor([[True, True, False, True], [True, False, True, True]])
        start, stop = module.ANSWER_TOKEN_START, model.mask_id
        original = module.categorical_kl_on_support(teacher, student, mask, start, stop)
        altered_teacher = teacher.detach().clone()
        altered_student = student.detach().clone()
        altered_teacher[..., :start] += 10_000
        altered_teacher[..., stop:] -= 10_000
        altered_student[..., :start] -= 10_000
        altered_student[..., stop:] += 10_000
        altered_student.requires_grad_()
        altered = module.categorical_kl_on_support(
            altered_teacher, altered_student, mask, start, stop
        )
        self.assertTrue(torch.equal(original.detach(), altered.detach()))

        original.backward()
        self.assertIsNone(teacher.grad)
        self.assertEqual(student.grad[..., :start].abs().sum().item(), 0)
        self.assertEqual(student.grad[..., stop:].abs().sum().item(), 0)
        self.assertGreater(student.grad[..., start:stop].abs().sum().item(), 0)

    def test_auxiliary_gradients_stop_at_teacher_and_decoder_parameters(self) -> None:
        module = self.nextlat
        torch.manual_seed(292)
        model = module.build_model(self.spec())
        model.train()
        prompt = torch.tensor([[2, 7, 8], [2, 8, 9]])
        labels = torch.tensor([[7, 8], [9, 10]])
        _, deferred = model(
            prompt, attention_mask=torch.ones_like(prompt, dtype=torch.bool)
        )
        total, debug = deferred.compute(
            labels, torch.ones_like(labels, dtype=torch.bool)
        )
        self.assertTrue(torch.isfinite(total))
        self.assertFalse(debug["target_latent"].requires_grad)
        self.assertFalse(debug["teacher_logits"].requires_grad)
        self.assertTrue(debug["source_latent"].requires_grad)
        self.assertTrue(debug["predicted_target_latent"].requires_grad)
        (debug["latent_loss"] + debug["decoder_kl_loss"]).backward()

        self.assertGreater(
            model.backbone.vocab_embed.embedding.grad.abs().sum().item(), 0
        )
        self.assertGreater(
            model.backbone.output_layer.norm.weight.grad.abs().sum().item(), 0
        )
        transition_grad = 0.0
        for parameter in model.transition.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            transition_grad += parameter.grad.abs().sum().item()
        self.assertGreater(transition_grad, 0)
        self.assertIsNone(model.backbone.output_layer.linear.weight.grad)
        self.assertIsNone(model.backbone.output_layer.linear.bias.grad)
        self.assertIsNone(model.backbone.output_layer.adaLN_modulation.weight.grad)
        self.assertIsNone(model.backbone.output_layer.adaLN_modulation.bias.grad)

    def test_standard_inference_is_plain_p0_and_never_uses_transition(self) -> None:
        module = self.nextlat
        torch.manual_seed(454)
        nextlat_model = module.build_model(self.spec())
        plain_model = self.plain_p0_model()
        plain_model.backbone.load_state_dict(
            nextlat_model.backbone.state_dict(), strict=True
        )
        nextlat_model.sampling_steps = plain_model.sampling_steps = 3
        nextlat_model.eval()
        plain_model.eval()
        prompt = torch.tensor([[2, 7, 8], [2, 8, 9]])
        prompt_mask = torch.ones_like(prompt, dtype=torch.bool)

        denoiser_calls = 0
        transition_calls = 0
        original_denoiser = nextlat_model._denoise_sequence
        original_transition = nextlat_model.transition.forward

        def counted_denoiser(*args, **kwargs):
            nonlocal denoiser_calls
            denoiser_calls += 1
            return original_denoiser(*args, **kwargs)

        def counted_transition(*args, **kwargs):
            nonlocal transition_calls
            transition_calls += 1
            return original_transition(*args, **kwargs)

        nextlat_model._denoise_sequence = counted_denoiser
        nextlat_model.transition.forward = counted_transition
        torch.manual_seed(555)
        nextlat_logits, nextlat_aux = nextlat_model(prompt, attention_mask=prompt_mask)
        torch.manual_seed(555)
        plain_logits, plain_aux = plain_model(prompt, attention_mask=prompt_mask)
        self.assertEqual(denoiser_calls, nextlat_model.sampling_steps)
        self.assertEqual(transition_calls, 0)
        self.assertTrue(torch.equal(nextlat_logits, plain_logits))
        self.assertTrue(torch.equal(nextlat_aux[0], plain_aux[0]))
        self.assertTrue(torch.equal(nextlat_aux[1], plain_aux[1]))
        generated = nextlat_aux[0][nextlat_aux[1]]
        self.assertTrue(generated.ge(module.ANSWER_TOKEN_START).all())
        self.assertTrue(generated.lt(nextlat_model.mask_id).all())

    def test_state_optimizer_gradient_coverage_and_official_import(self) -> None:
        module = self.nextlat
        spec = self.spec(max_seq_len=12)
        model = module.build_model(spec)
        self.assertEqual(sum(p.numel() for p in model.transition.parameters()), 295_424)
        self.assertEqual(count_model_state_elements(model), 4_366_900)
        self.assertEqual(
            count_model_state_elements(model)
            - count_model_state_elements(self.plain_p0_model(max_seq_len=12)),
            295_424,
        )
        with self.assertRaisesRegex(AssertionError, "exceeds maximum"):
            module.build_model(self.spec(max_seq_len=12, ceiling=4_366_899))

        bundle = module.build_optimizer(
            model, OptimizerSpec(training_time_seconds=1.0, device_type="cpu")
        )
        self.assertEqual(validate_optimizer(bundle, model, torch.device("cpu")), 0)
        prompt = torch.tensor([[2, 7, 8], [2, 8, 9]])
        labels = torch.tensor([[7, 8], [9, 10]])
        _, deferred = model(
            prompt, attention_mask=torch.ones_like(prompt, dtype=torch.bool)
        )
        loss, _ = deferred.compute(labels, torch.ones_like(labels, dtype=torch.bool))
        loss.backward()
        trainable = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        self.assertTrue(all(parameter.grad is not None for parameter in trainable))
        self.assertTrue(
            all(torch.isfinite(parameter.grad).all() for parameter in trainable)
        )
        bundle.optimizer.step()
        self.assertGreater(validate_optimizer(bundle, model, torch.device("cpu")), 0)

        source = NEXTLAT_P0_PATH.read_text(encoding="utf-8")
        self.assertLess(len(source.encode("utf-8")), 256 * 1024)
        self.assertEqual(
            validate_submission_source("submission.py", source, 256 * 1024),
            "submission.py",
        )
        validate_submission(_load_submission_file(NEXTLAT_P0_PATH))


if __name__ == "__main__":
    unittest.main()
