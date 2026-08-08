from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import torch

from benchmark import ModelSpec, count_model_state_elements
from benchmark.runner import _load_submission_file
from benchmark.validation import validate_submission
from submission_validation import validate_submission_source

ROOT = Path(__file__).resolve().parents[1]
NEXTLAT_PATH = ROOT / "submissions/nextlat_dlms/submission.py"
PLAIN_PATH = ROOT / "submissions/dlms/submission.py"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class NextLatDLMSTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)
        cls.nextlat = load_module(NEXTLAT_PATH, "test_nextlat_submission")
        cls.plain = load_module(PLAIN_PATH, "test_plain_submission_for_nextlat")

    @staticmethod
    def spec(max_seq_len: int = 4, ceiling: int = 500_000_000) -> ModelSpec:
        return ModelSpec(17, max_seq_len, ceiling)

    def test_coupled_sampler_has_exact_marginals_and_leaves_prompt_fixed(self) -> None:
        module = self.nextlat
        torch.manual_seed(731)
        model = module.GIDDModel(self.spec(), "p1")
        samples = 120_000
        clean = torch.empty(samples, 3, dtype=torch.long)
        clean[:, 0] = module.ANSWER_TOKEN_START
        clean[:, 1] = model.pad_id
        clean[:, 2] = 3
        generation_mask = torch.tensor([True, True, False]).expand_as(clean)
        target_time = torch.full((samples,), 0.25)
        source_time = torch.full((samples,), 0.60)

        pair = module.sample_coupled_noisy_states(
            model, clean, generation_mask, target_time, source_time
        )
        expected_target_alpha = torch.tensor([0.75, 0.75**module.PAD_CORRUPTION_RATE])
        expected_source_alpha = torch.tensor([0.40, 0.40**module.PAD_CORRUPTION_RATE])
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

        support_size = model.mask_id - module.ANSWER_TOKEN_START
        for column in range(2):
            for state, alpha in (
                (pair.target, expected_target_alpha[column]),
                (pair.source, expected_source_alpha[column]),
            ):
                frequencies = (
                    torch.bincount(
                        state[:, column] - module.ANSWER_TOKEN_START,
                        minlength=support_size,
                    ).float()
                    / samples
                )
                expected = torch.full((support_size,), (1 - alpha) / support_size)
                clean_index = int(clean[0, column] - module.ANSWER_TOKEN_START)
                expected[clean_index] += alpha
                self.assertTrue(torch.allclose(frequencies, expected, atol=0.0045))
            self.assertAlmostEqual(
                pair.target_reset[:, column].float().mean().item(),
                (1 - expected_target_alpha[column]).item(),
                delta=0.0045,
            )
            self.assertAlmostEqual(
                pair.source_reset[:, column].float().mean().item(),
                (
                    1 - expected_source_alpha[column] / expected_target_alpha[column]
                ).item(),
                delta=0.0045,
            )

        zero_pair = module.sample_coupled_noisy_states(
            model,
            clean[:32],
            generation_mask[:32],
            torch.zeros(32),
            torch.full((32,), 0.2),
        )
        self.assertTrue(torch.equal(zero_pair.target, clean[:32]))
        self.assertFalse(bool(zero_pair.target_reset.any()))

        p0_model = module.GIDDModel(self.spec(), "p0")
        p0_pair = module.sample_coupled_noisy_states(
            p0_model,
            clean[:256],
            generation_mask[:256],
            torch.full((256,), 0.2),
            torch.full((256,), 0.5),
        )
        reset_values = p0_pair.source[p0_pair.source_reset]
        self.assertTrue(bool(reset_values.numel()))
        self.assertTrue(reset_values.eq(p0_model.mask_id).all())

    def test_adjacent_times_follow_one_inference_stride(self) -> None:
        module = self.nextlat
        model = module.GIDDModel(self.spec(max_seq_len=12), "p1")
        torch.manual_seed(99)
        source, target = module.adjacent_time_pair(model, 1024, torch.device("cpu"))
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

    def test_final_layer_exposes_latent_without_changing_logits(self) -> None:
        torch.manual_seed(181)
        plain = self.plain.DiTFinalLayer(20)
        revised = self.nextlat.DiTFinalLayer(20)
        revised.load_state_dict(plain.state_dict(), strict=True)
        hidden = torch.randn(3, 7, self.nextlat.D_MODEL)
        condition = torch.randn(3, self.nextlat.COND_DIM)
        expected = plain(hidden, condition)
        actual, latent = revised(hidden, condition, return_latent=True)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(latent, revised.norm(hidden)))

    def test_auxiliary_backward_routes_gradients_around_teacher_and_decoder(
        self,
    ) -> None:
        module = self.nextlat
        torch.manual_seed(292)
        model = module.build_model(self.spec())
        model.train()
        prompt = torch.tensor([[2, 7, 8], [2, 8, 9]])
        prompt_mask = torch.ones_like(prompt, dtype=torch.bool)
        labels = torch.tensor([[7, 8], [9, 10]])
        valid_mask = torch.ones_like(labels, dtype=torch.bool)
        _, deferred = model(prompt, attention_mask=prompt_mask)
        total, debug = deferred.compute(labels, valid_mask)

        self.assertTrue(torch.isfinite(total))
        self.assertFalse(debug["target_latent"].requires_grad)
        self.assertFalse(debug["teacher_logits"].requires_grad)
        self.assertTrue(debug["source_latent"].requires_grad)
        self.assertTrue(debug["predicted_target_latent"].requires_grad)
        auxiliary = debug["latent_loss"] + debug["decoder_kl_loss"]
        auxiliary.backward()

        self.assertGreater(
            model.backbone.vocab_embed.embedding.grad.abs().sum().item(), 0
        )
        self.assertGreater(
            model.backbone.output_layer.norm.weight.grad.abs().sum().item(), 0
        )
        for parameter in model.transition.parameters():
            self.assertIsNotNone(parameter.grad)
        self.assertGreater(
            sum(
                parameter.grad.abs().sum().item()
                for parameter in model.transition.parameters()
            ),
            0,
        )
        self.assertIsNone(model.backbone.output_layer.linear.weight.grad)
        self.assertIsNone(model.backbone.output_layer.linear.bias.grad)
        self.assertIsNone(model.backbone.output_layer.adaLN_modulation.weight.grad)
        self.assertIsNone(model.backbone.output_layer.adaLN_modulation.bias.grad)

    def test_decoder_kl_uses_only_answer_eos_pad_support(self) -> None:
        module = self.nextlat
        torch.manual_seed(383)
        teacher = torch.randn(2, 4, 20, requires_grad=True)
        student = torch.randn(2, 4, 20, requires_grad=True)
        mask = torch.tensor([[True, True, False, True], [True, False, True, True]])
        start, stop = module.ANSWER_TOKEN_START, 19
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
        identical = module.categorical_kl_on_support(
            teacher.detach(), teacher.detach().clone(), mask, start, stop
        )
        self.assertAlmostEqual(identical.item(), 0.0, delta=1e-6)

    def test_standard_sampler_call_count_and_plain_parity(self) -> None:
        module = self.nextlat
        torch.manual_seed(454)
        nextlat_model = module.build_model(self.spec())
        plain_model = self.plain.build_model(self.spec())
        nextlat_model.backbone.load_state_dict(
            plain_model.backbone.state_dict(), strict=True
        )
        nextlat_model.sampling_steps = plain_model.sampling_steps = 3
        nextlat_model.eval()
        plain_model.eval()
        prompt = torch.tensor([[2, 7, 8], [2, 8, 9]])
        prompt_mask = torch.ones_like(prompt, dtype=torch.bool)

        calls = 0
        original = nextlat_model._denoise_sequence

        def counted(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original(*args, **kwargs)

        nextlat_model._denoise_sequence = counted
        torch.manual_seed(555)
        nextlat_logits, nextlat_aux = nextlat_model(prompt, attention_mask=prompt_mask)
        self.assertEqual(calls, nextlat_model.sampling_steps)
        torch.manual_seed(555)
        plain_logits, plain_aux = plain_model(prompt, attention_mask=prompt_mask)
        self.assertTrue(torch.equal(nextlat_logits, plain_logits))
        self.assertTrue(torch.equal(nextlat_aux[0], plain_aux[0]))
        self.assertTrue(torch.equal(nextlat_aux[1], plain_aux[1]))

    def test_training_uses_exactly_two_denoiser_calls(self) -> None:
        module = self.nextlat
        model = module.build_model(self.spec())
        model.train()
        calls = 0
        original = model._denoise_sequence

        def counted(*args, **kwargs):
            nonlocal calls
            calls += 1
            return original(*args, **kwargs)

        model._denoise_sequence = counted
        prompt = torch.tensor([[2, 7, 8]])
        labels = torch.tensor([[7, 8]])
        _, deferred = model(
            prompt, attention_mask=torch.ones_like(prompt, dtype=torch.bool)
        )
        loss, _ = deferred.compute(labels, torch.ones_like(labels, dtype=torch.bool))
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(calls, 2)

    def test_state_ceiling_source_policy_and_official_style_import(self) -> None:
        module = self.nextlat
        spec = self.spec(max_seq_len=12)
        model = module.build_model(spec)
        self.assertEqual(sum(p.numel() for p in model.transition.parameters()), 295_424)
        self.assertEqual(count_model_state_elements(model), 4_366_900)
        self.assertEqual(
            count_model_state_elements(model)
            - count_model_state_elements(self.plain.build_model(spec)),
            295_424,
        )
        with self.assertRaisesRegex(AssertionError, "exceeds maximum"):
            module.build_model(self.spec(max_seq_len=12, ceiling=4_366_899))

        source = NEXTLAT_PATH.read_text(encoding="utf-8")
        self.assertLess(len(source.encode("utf-8")), 256 * 1024)
        self.assertEqual(
            validate_submission_source("submission.py", source, 256 * 1024),
            "submission.py",
        )
        validate_submission(_load_submission_file(NEXTLAT_PATH))


if __name__ == "__main__":
    unittest.main()
