from __future__ import annotations

import torch

from mugenmorph.motion.models.joint_denoiser import JointPortraitDenoiser


def joint_flow_time_nodes(steps: int, time_grid: str = "uniform") -> tuple[float, ...]:
    """Return a descending time grid from 1 to 0.

    Quadratic spacing places more integration steps near the low-noise end.
    """
    if steps < 1:
        raise ValueError("flow sampling needs at least one Euler step")
    if time_grid not in {"uniform", "quadratic"}:
        raise ValueError("flow time_grid must be uniform or quadratic")
    step_size = 1.0 / steps
    nodes = tuple(1.0 - index * step_size for index in range(steps)) + (0.0,)
    return nodes if time_grid == "uniform" else tuple(value * value for value in nodes)


@torch.no_grad()
def joint_rectified_flow_sample(
    denoiser: JointPortraitDenoiser,
    *,
    body_shape: tuple[int, int, int],
    face_shape: tuple[int, int, int],
    body_history: torch.Tensor,
    face_history: torch.Tensor,
    audio: torch.Tensor,
    text: torch.Tensor,
    body_condition_allowed: torch.Tensor,
    face_condition_allowed: torch.Tensor,
    semantic_action: torch.Tensor | None = None,
    semantic_action_present: torch.Tensor | None = None,
    semantic_action_tokens: torch.Tensor | None = None,
    semantic_action_spans: torch.Tensor | None = None,
    emotion: str,
    face_style_embedding: torch.Tensor,
    text_present: torch.Tensor | None = None,
    steps: int = 10,
    future_frame_valid: torch.Tensor | None = None,
    face_history_valid: torch.Tensor | None = None,
    body_history_valid: torch.Tensor | None = None,
    conditioning_frame_valid: torch.Tensor | None = None,
    body_generator: torch.Generator | None = None,
    face_generator: torch.Generator | None = None,
    time_grid: str = "uniform",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample synchronized motion with separate speech and style guidance."""

    if steps < 1:
        raise ValueError("flow sampling needs at least one Euler step")
    time_nodes = joint_flow_time_nodes(steps, time_grid)
    if denoiser.training:
        raise ValueError("Motion sampling requires evaluation mode")
    speech_scale = 3.0 if emotion in ("happy", "angry") else 2.5
    style_scale = 2.5
    device = body_history.device
    if body_shape[0] != face_shape[0] or body_shape[0] != body_history.shape[0]:
        raise ValueError("body and face sampling batch sizes must match")
    body = torch.randn(body_shape, device=device, generator=body_generator)
    face = torch.randn(face_shape, device=device, generator=face_generator)
    batch = body_shape[0]
    conditional_drop = torch.zeros(batch, dtype=torch.bool, device=device)
    unconditional_drop = torch.ones(batch, dtype=torch.bool, device=device)
    branches = 3

    def repeat(value):
        return None if value is None else torch.cat([value] * branches, dim=0)

    fused_inputs = dict(
        body_history=repeat(body_history), face_history=repeat(face_history),
        audio=repeat(audio), text=repeat(text),
        body_condition_allowed=repeat(body_condition_allowed),
        face_condition_allowed=repeat(face_condition_allowed),
        face_style_embedding=repeat(face_style_embedding), text_present=repeat(text_present),
        semantic_action=repeat(semantic_action),
        semantic_action_present=repeat(semantic_action_present),
        semantic_action_tokens=repeat(semantic_action_tokens),
        semantic_action_spans=repeat(semantic_action_spans),
        drop_speech=torch.cat([conditional_drop] * (branches - 1) + [unconditional_drop]),
    )
    if future_frame_valid is not None:
        fused_inputs["future_frame_valid"] = repeat(future_frame_valid)
    if face_history_valid is not None:
        fused_inputs["face_history_valid"] = repeat(face_history_valid)
    if body_history_valid is not None:
        fused_inputs["body_history_valid"] = repeat(body_history_valid)
    if conditioning_frame_valid is not None:
        fused_inputs["conditioning_frame_valid"] = repeat(conditioning_frame_valid)
    fused_inputs["drop_face_style"] = torch.cat(
        [conditional_drop, unconditional_drop, unconditional_drop])

    def guided(output):
        # The three predictions share the same motion history and noise.
        conditional, speech, unconditional = output.chunk(branches, dim=0)
        return (unconditional + speech_scale * (speech - unconditional)
                + style_scale * (conditional - speech))

    step_size = 1.0 / steps
    for index in range(steps):
        time_value = time_nodes[index]
        # Use a constant step for uniform grids to avoid rounding drift.
        integration_step = (step_size if time_grid == "uniform" else
                            time_value - time_nodes[index + 1])
        times = torch.full((batch,), time_value, device=device)
        outputs = denoiser(repeat(body), repeat(face), repeat(times), **fused_inputs)
        clean_body, clean_face = guided(outputs[0]), guided(outputs[1])
        body = body - integration_step * (body - clean_body) / time_value
        face = face - integration_step * (face - clean_face) / time_value
    return body, face
