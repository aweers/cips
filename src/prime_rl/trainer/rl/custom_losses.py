"""Clipped policy-gradient loss used by the CIPS training configs."""

import torch

from prime_rl.trainer.rl.loss import LossInputs, LossOutputs, _safe_mean, compute_importance_ratio_and_mismatch_kl


def grpo_clip_loss_fn(
    inputs: LossInputs,
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.2,
) -> LossOutputs:
    """PPO clipped surrogate without a reference KL term."""
    trainer_logprobs = inputs.trainer_logprobs
    inference_logprobs = inputs.inference_logprobs
    advantages = inputs.advantages
    loss_mask = inputs.loss_mask

    log_importance_ratio, importance_ratio, mismatch_kl = compute_importance_ratio_and_mismatch_kl(
        trainer_logprobs, inference_logprobs
    )

    unclipped = importance_ratio * advantages
    clipped = torch.clamp(importance_ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high) * advantages
    pg_loss = torch.minimum(unclipped, clipped)
    is_clipped = loss_mask & (clipped < unclipped)

    per_token_loss = -(loss_mask * pg_loss)
    if inputs.loss_weights is not None:
        per_token_loss = per_token_loss * inputs.loss_weights
    loss = per_token_loss.sum()

    metrics = {
        "clipped_frac": _safe_mean(is_clipped, loss_mask),
        "mismatch_kl": _safe_mean(mismatch_kl, loss_mask),
    }

    return LossOutputs(loss=loss, metrics=metrics)
