from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from .long_context import OrderedHistoryCompressor
from .history_validity import body_token_valid, validate_history_valid

from .denoiser import (
    DenoiserBlock,
    MaskedCrossAttention,
    sinusoidal_embedding,
)


@dataclass(frozen=True)
class JointDenoiserConfig:
    body_motion_dim: int = 492
    body_latent_dim: int = 256
    face_motion_dim: int = 40
    face_latent_dim: int = 40
    audio_dim: int = 1032
    text_dim: int = 512
    use_transcript: bool = False
    semantic_action_dim: int = 0
    use_desc_text: bool = False
    embedding_dim: int = 512
    local_layers: int = 2
    interaction_layers: int = 3
    refinement_layers: int = 2
    heads: int = 8
    feedforward_dim: int = 2048
    dropout: float = 0.1
    face_style_dim: int = 256
    primitive_frames: int = 48
    body_latent_tokens: int = 12
    face_latent_tokens: int = 48
    cross_modal_window_frames: int = 4
    history_primitives: int = 5
    history_compression_stride: int = 4

    @property
    def layers(self) -> int:
        return self.local_layers + self.interaction_layers + self.refinement_layers


def joint_denoiser_config_from_checkpoint(values: dict) -> JointDenoiserConfig:
    """Read the architecture stored with the released checkpoint."""
    return JointDenoiserConfig(**values)


def _future_frame_anchors(frames: int, tokens: int, device: torch.device) -> torch.Tensor:
    if frames % tokens:
        raise ValueError("primitive frames must be divisible by latent token count")
    stride = frames // tokens
    return torch.arange(stride - 1, frames, stride, device=device)


class FeatureWiseLinearModulation(nn.Module):
    """Apply a style-dependent scale and offset to the face tokens."""

    def __init__(self, condition_dim: int, feature_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(condition_dim, feature_dim * 2)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, value: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        if condition.shape != (value.shape[0], self.projection.in_features):
            raise ValueError("FiLM condition shape does not match token batch")
        scale, shift = self.projection(condition).chunk(2, dim=-1)
        return value * (1 + scale[:, None]) + shift[:, None]


class GatedBidirectionalFusion(nn.Module):
    """Exchange context between time-aligned body and face tokens through learned gates."""

    def __init__(self, dimension: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.body_norm = nn.LayerNorm(dimension)
        self.face_norm = nn.LayerNorm(dimension)
        self.body_from_face = MaskedCrossAttention(dimension, heads, dropout)
        self.face_from_body = MaskedCrossAttention(dimension, heads, dropout)
        self.body_gate = nn.Parameter(torch.zeros(()))
        self.face_gate = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        body: torch.Tensor,
        face: torch.Tensor,
        body_from_face_allowed: torch.Tensor,
        face_from_body_allowed: torch.Tensor,
        paired: torch.Tensor,
        *, body_valid: torch.Tensor | None = None, face_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if paired.shape != (body.shape[0],):
            raise ValueError("paired mask must have shape [batch]")
        old_body, old_face = body, face
        partial = body_valid is not None or face_valid is not None
        if partial:
            if body_valid is None or face_valid is None:
                raise ValueError("fusion needs both modality validity masks")
            body_from_face_allowed = body_from_face_allowed & body_valid[:, :, None] & face_valid[:, None, :]
            face_from_body_allowed = face_from_body_allowed & face_valid[:, :, None] & body_valid[:, None, :]
        body_update = self.body_from_face(
            self.body_norm(old_body), self.face_norm(old_face), body_from_face_allowed,
            **({"allow_empty": True} if partial else {}),
        )
        face_update = self.face_from_body(
            self.face_norm(old_face), self.body_norm(old_body), face_from_body_allowed,
            **({"allow_empty": True} if partial else {}),
        )
        enabled = paired.to(body.dtype)[:, None, None]
        body = old_body + enabled * torch.tanh(self.body_gate) * body_update
        face = old_face + enabled * torch.tanh(self.face_gate) * face_update
        return body, face


class GatedAlignedActionFiLM(nn.Module):
    """Inject exactly one time-aligned action vector into each motion token."""

    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.affine = nn.Linear(dimension, dimension * 2)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, value: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        if value.shape != condition.shape:
            raise ValueError("aligned action and future motion token shapes differ")
        scale, shift = self.affine(self.norm(condition)).chunk(2, dim=-1)
        gate = torch.tanh(self.gate)
        return value * (1 + gate * scale) + gate * shift


class GatedDescriptionCrossAttention(nn.Module):
    """Apply separate cross-attention to action descriptions."""

    def __init__(self, dimension: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.attention = MaskedCrossAttention(dimension, heads, dropout)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, tokens: torch.Tensor, description: torch.Tensor,
                allowed: torch.Tensor) -> torch.Tensor:
        return tokens + torch.tanh(self.gate) * self.attention(
            self.norm(tokens), description, allowed
        )


class JointPortraitDenoiser(nn.Module):
    """Predict clean motion with separate temporal streams and shared flow time.

    Face history uses raw motion coefficients. Body history uses the same
    latent space as the predicted body tokens. The streams exchange context
    through gated attention, with style modulation on the face stream.
    """

    def __init__(
        self,
        config: JointDenoiserConfig,
    ) -> None:
        super().__init__()
        self.config = config
        c = self.config
        if min(c.local_layers, c.interaction_layers, c.refinement_layers) < 0:
            raise ValueError("denoiser layer counts must be nonnegative")
        if c.layers < 1 or c.interaction_layers < 1:
            raise ValueError("joint denoiser needs at least one interaction layer")
        if c.cross_modal_window_frames < 0:
            raise ValueError("cross-modal time window must be nonnegative")
        _future_frame_anchors(
            c.primitive_frames, c.body_latent_tokens, torch.device("cpu")
        )
        _future_frame_anchors(
            c.primitive_frames, c.face_latent_tokens, torch.device("cpu")
        )

        self.body_latent_projection = nn.Linear(c.body_latent_dim, c.embedding_dim)
        self.face_history_projection = nn.Linear(c.face_motion_dim, c.embedding_dim)
        self.face_history_bos = nn.Parameter(torch.zeros(c.embedding_dim))
        self.body_history_bos = nn.Parameter(torch.zeros(c.embedding_dim))
        if c.history_primitives < 1 or c.history_compression_stride < 1:
            raise ValueError("history counts and compression stride must be positive")
        if c.history_primitives > 1:
            if c.primitive_frames != 48 or any(
                (c.history_primitives - 1) * tokens % c.history_compression_stride
                for tokens in (c.body_latent_tokens, c.primitive_frames)
            ):
                raise ValueError("long memory requires 48-frame primitives and divisible older token counts")
            self.body_history_memory = OrderedHistoryCompressor(
                c.embedding_dim, c.body_latent_tokens, c.history_compression_stride)
            self.face_history_memory = OrderedHistoryCompressor(
                c.embedding_dim, c.primitive_frames, c.history_compression_stride)
        self.face_latent_projection = nn.Linear(c.face_latent_dim, c.embedding_dim)
        self.body_audio_projection = nn.Linear(c.audio_dim, c.embedding_dim)
        self.body_text_projection = nn.Linear(c.text_dim, c.embedding_dim)
        self.face_audio_projection = nn.Linear(c.audio_dim, c.embedding_dim)
        self.face_text_projection = nn.Linear(c.text_dim, c.embedding_dim)
        if c.semantic_action_dim > 0:
            self.body_semantic_action_projection = nn.Linear(
                c.semantic_action_dim, c.embedding_dim
            )
            self.face_semantic_action_projection = nn.Linear(
                c.semantic_action_dim, c.embedding_dim
            )
        if c.use_desc_text:
            self.body_description_projection = nn.Linear(c.text_dim, c.embedding_dim)
            self.face_description_projection = nn.Linear(c.text_dim, c.embedding_dim)
            self.no_description_condition = nn.Parameter(torch.zeros(c.embedding_dim))
        self.time_mlp = nn.Sequential(
            nn.Linear(c.embedding_dim, c.embedding_dim * 4),
            nn.SiLU(),
            nn.Linear(c.embedding_dim * 4, c.embedding_dim),
        )
        self.body_time_bias = nn.Parameter(torch.zeros(c.embedding_dim))
        self.face_time_bias = nn.Parameter(torch.zeros(c.embedding_dim))
        self.face_null_style = nn.Parameter(torch.zeros(c.face_style_dim))
        # This token represents speech without a transcript.
        self.no_text_condition = nn.Parameter(torch.zeros(c.embedding_dim))
        if c.semantic_action_dim > 0:
            self.no_semantic_action_condition = nn.Parameter(
                torch.zeros(c.semantic_action_dim)
            )
        self.body_null_condition = nn.Parameter(torch.zeros(c.embedding_dim))
        self.face_null_condition = nn.Parameter(torch.zeros(c.embedding_dim))
        block_args = (c.embedding_dim, c.heads, c.feedforward_dim, c.dropout)
        self.body_blocks = nn.ModuleList([DenoiserBlock(*block_args) for _ in range(c.layers)])
        self.face_blocks = nn.ModuleList([DenoiserBlock(*block_args) for _ in range(c.layers)])
        self.body_semantic_action_blocks = nn.ModuleList(
            [
                GatedAlignedActionFiLM(c.embedding_dim)
                for _ in range(c.layers if c.semantic_action_dim > 0 else 0)
            ]
        )
        self.face_semantic_action_blocks = nn.ModuleList(
            [
                GatedAlignedActionFiLM(c.embedding_dim)
                for _ in range(c.layers if c.semantic_action_dim > 0 else 0)
            ]
        )
        self.body_description_blocks = nn.ModuleList([
            GatedDescriptionCrossAttention(c.embedding_dim, c.heads, c.dropout)
            for _ in range(c.layers if c.use_desc_text else 0)
        ])
        self.face_description_blocks = nn.ModuleList([
            GatedDescriptionCrossAttention(c.embedding_dim, c.heads, c.dropout)
            for _ in range(c.layers if c.use_desc_text else 0)
        ])
        self.face_style_modulations = nn.ModuleList(
            [
                FeatureWiseLinearModulation(c.face_style_dim, c.embedding_dim)
                for _ in range(c.layers)
            ]
        )
        self.fusions = nn.ModuleList(
            [
                GatedBidirectionalFusion(c.embedding_dim, c.heads, c.dropout)
                for _ in range(c.interaction_layers)
            ]
        )
        self.body_final_norm = nn.LayerNorm(c.embedding_dim)
        self.face_final_norm = nn.LayerNorm(c.embedding_dim)
        self.body_output = nn.Linear(c.embedding_dim, c.body_latent_dim)
        self.face_output = nn.Linear(c.embedding_dim, c.face_latent_dim)

    def _face_tokens_with_bos(self, history, noisy, time, valid):
        return self._tokens_with_bos(history, noisy, time, valid, self.face_history_projection,
            self.face_latent_projection, getattr(self, "face_history_memory", None), self.face_history_bos)

    def _tokens_with_bos(self, history, noisy, time, valid, history_projection, latent_projection, memory, bos_token):
        validate_history_valid(valid, history)
        # Mask invalid history before projection to keep NaNs out of attention.
        history = history.masked_fill(~valid[..., None], 0)
        projected = history_projection(history).masked_fill(~valid[..., None], 0)
        if memory is not None:
            projected, ages, available = memory(projected, valid)
        else:
            ages = torch.arange(-history.shape[1], 0, device=history.device)
            available = valid
        positions = torch.cat((ages, torch.arange(noisy.shape[1], device=noisy.device)))
        tokens = torch.cat((projected, latent_projection(noisy)), 1)
        tokens = tokens + sinusoidal_embedding(positions, self.config.embedding_dim)[None] + time[:, None]
        # The boundary token marks the start of valid history.
        bos = bos_token[None, None].expand(len(history), 1, -1) + time[:, None]
        tokens = torch.cat((bos, tokens), 1)
        missing = ~valid.all(1)
        return tokens, torch.cat((missing[:, None], available), 1)

    @staticmethod
    def _condition(
        audio: torch.Tensor,
        text: torch.Tensor,
        allowed: torch.Tensor,
        audio_projection: nn.Linear,
        text_projection: nn.Linear,
        no_text_condition: torch.Tensor,
        null_condition: torch.Tensor,
        text_present: torch.Tensor,
        drop_speech: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        projected_audio = audio_projection(audio)
        projected_text = text_projection(text)
        batch, latent_length = allowed.shape[:2]
        if text_present.shape != (batch,):
            raise ValueError("text_present must have shape [batch]")
        if projected_text.shape[1] < 1:
            raise ValueError("text input needs one padded slot for the no-text token")
        replacement = no_text_condition.view(1, 1, -1).expand(batch, 1, -1)
        first_text = torch.where(
            text_present[:, None, None], projected_text[:, :1], replacement
        )
        projected_text = torch.cat((first_text, projected_text[:, 1:]), dim=1)
        allowed = allowed.clone()
        first_text_index = projected_audio.shape[1]
        # When text is absent, only the no-text token is visible.
        allowed[:, :, first_text_index:] &= text_present[:, None, None]
        allowed[:, :, first_text_index] |= ~text_present[:, None]
        condition = torch.cat((projected_audio, projected_text), dim=1)
        if drop_speech is None:
            return condition, allowed
        if drop_speech.shape != (batch,):
            raise ValueError("drop_speech must have shape [batch]")
        null = null_condition.view(1, 1, -1).expand(batch, 1, -1)
        condition = torch.cat((condition, null), dim=1)
        null_allowed = drop_speech[:, None, None].expand(-1, latent_length, 1)
        allowed = torch.cat((allowed & ~drop_speech[:, None, None], null_allowed), dim=-1)
        return condition, allowed

    def _fusion_masks(
        self, batch: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.config
        body_frames = _future_frame_anchors(
            c.primitive_frames, c.body_latent_tokens, device
        )
        face_frames = _future_frame_anchors(
            c.primitive_frames, c.face_latent_tokens, device
        )
        body_from_face = (
            (body_frames[:, None] - face_frames[None, :]).abs()
            <= c.cross_modal_window_frames
        )
        face_from_body = body_from_face.transpose(0, 1)
        if (~body_from_face).all(dim=-1).any() or (~face_from_body).all(dim=-1).any():
            raise ValueError("cross-modal window leaves a latent query without context")
        return (
            body_from_face.unsqueeze(0).expand(batch, -1, -1),
            face_from_body.unsqueeze(0).expand(batch, -1, -1),
        )

    @staticmethod
    def _semantic_action_condition(
        semantic_action: torch.Tensor,
        present: torch.Tensor,
        no_action_condition: torch.Tensor,
        drop_speech: torch.Tensor | None,
    ) -> torch.Tensor:
        if semantic_action.ndim != 3 or semantic_action.shape[2] != len(no_action_condition):
            raise ValueError("semantic actions must be [batch,frames,semantic_action_dim]")
        if present.shape != semantic_action.shape[:2] or present.dtype != torch.bool:
            raise ValueError("semantic action presence must be bool [batch,frames]")
        if drop_speech is not None:
            if drop_speech.shape != (semantic_action.shape[0],):
                raise ValueError("speech dropout must be [batch]")
            present = present & ~drop_speech[:, None]
        # Use a shared fallback for missing actions.
        return torch.where(
            present[:, :, None],
            semantic_action,
            no_action_condition.view(1, 1, -1),
        )

    def forward(
        self,
        noisy_body_latent: torch.Tensor,
        noisy_face_latent: torch.Tensor,
        timesteps: torch.Tensor,
        body_history: torch.Tensor,
        face_history: torch.Tensor,
        audio: torch.Tensor,
        text: torch.Tensor,
        body_condition_allowed: torch.Tensor,
        face_condition_allowed: torch.Tensor,
        *,
        face_style_embedding: torch.Tensor | None = None,
        drop_face_style: torch.Tensor | None = None,
        drop_speech: torch.Tensor | None = None,
        text_present: torch.Tensor | None = None,
        body_present: torch.Tensor | None = None,
        face_present: torch.Tensor | None = None,
        interaction_present: torch.Tensor | None = None,
        semantic_action: torch.Tensor | None = None,
        semantic_action_present: torch.Tensor | None = None,
        semantic_action_tokens: torch.Tensor | None = None,
        semantic_action_spans: torch.Tensor | None = None,
        future_frame_valid: torch.Tensor | None = None,
        face_history_valid: torch.Tensor | None = None,
        body_history_valid: torch.Tensor | None = None,
        conditioning_frame_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = noisy_body_latent.shape[0]
        c = self.config
        body_valid = face_valid = None
        body_condition_required = face_condition_required = None
        if conditioning_frame_valid is not None:
            if conditioning_frame_valid.shape != (batch,c.primitive_frames) or conditioning_frame_valid.dtype != torch.bool:
                raise ValueError("conditioning validity must be bool [batch,primitive_frames]")
            if not conditioning_frame_valid[:,0].all() or ((~conditioning_frame_valid[:,:-1]) & conditioning_frame_valid[:,1:]).any():
                raise ValueError("conditioning validity must be a nonempty contiguous real prefix")
            for allowed in (body_condition_allowed,face_condition_allowed):
                if (allowed[...,:c.primitive_frames] & ~conditioning_frame_valid[:,None,:]).any():
                    raise ValueError("padded audio conditioning keys must be excluded")
            body_condition_required = conditioning_frame_valid.reshape(batch,c.body_latent_tokens,-1).any(-1)
            face_condition_required = conditioning_frame_valid.reshape(batch,c.face_latent_tokens,-1).any(-1)
        if future_frame_valid is not None:
            if future_frame_valid.shape != (batch, c.primitive_frames) or future_frame_valid.dtype != torch.bool:
                raise ValueError("future frame validity must be bool [batch,primitive_frames]")
            if not future_frame_valid[:, 0].all() or ((~future_frame_valid[:, :-1]) & future_frame_valid[:, 1:]).any():
                raise ValueError("future validity must be a nonempty contiguous real prefix")
            # Fully observed windows need no padding mask.
            if not future_frame_valid.all():
                # A partially filled final group still needs a motion token.
                body_starts = torch.arange(c.body_latent_tokens,device=audio.device)*(c.primitive_frames//c.body_latent_tokens)
                face_starts = torch.arange(c.face_latent_tokens,device=audio.device)*(c.primitive_frames//c.face_latent_tokens)
                body_valid = future_frame_valid[:, body_starts]
                face_valid = future_frame_valid[:, face_starts]
                noisy_body_latent = noisy_body_latent.masked_fill(~body_valid[..., None], 0)
                noisy_face_latent = noisy_face_latent.masked_fill(~face_valid[..., None], 0)
                if audio.shape[1] != c.primitive_frames:
                    raise ValueError("partial inference audio must be frame aligned")
                audio = audio.masked_fill(~future_frame_valid[..., None], 0)
                body_condition_allowed = body_condition_allowed.clone()
                face_condition_allowed = face_condition_allowed.clone()
                body_condition_allowed[..., :c.primitive_frames] &= future_frame_valid[:, None, :]
                face_condition_allowed[..., :c.primitive_frames] &= future_frame_valid[:, None, :]
        expected = {
            "body latent": (noisy_body_latent.shape[1], c.body_latent_tokens),
            "face latent": (noisy_face_latent.shape[1], c.face_latent_tokens),
        }
        bad = [name for name, (actual, required) in expected.items() if actual != required]
        if bad:
            raise ValueError("wrong token count for " + ", ".join(bad))
        if body_condition_allowed.shape[:2] != (batch, c.body_latent_tokens):
            raise ValueError("invalid body condition mask")
        if face_condition_allowed.shape[:2] != (batch, c.face_latent_tokens):
            raise ValueError("invalid face condition mask")
        if body_history.shape[1:] != (c.body_latent_tokens * c.history_primitives, c.body_latent_dim):
            raise ValueError(
                "Body history must match checkpoint history_primitives"
            )
        if c.history_primitives > 1 and face_history.shape[1] != c.primitive_frames * c.history_primitives:
            raise ValueError("face history length must match checkpoint history_primitives")
        if not c.use_transcript:
            # A single placeholder keeps attention independent of transcript length.
            text = audio.new_zeros(batch, 1, c.text_dim)
            audio_length = audio.shape[1]
            body_condition_allowed = torch.cat((
                body_condition_allowed[..., :audio_length],
                body_condition_allowed.new_zeros(batch, c.body_latent_tokens, 1),
            ), dim=-1)
            face_condition_allowed = torch.cat((
                face_condition_allowed[..., :audio_length],
                face_condition_allowed.new_zeros(batch, c.face_latent_tokens, 1),
            ), dim=-1)
            text_present = torch.zeros(batch, dtype=torch.bool, device=audio.device)
        elif text_present is None:
            text_present = torch.ones(batch, dtype=torch.bool, device=audio.device)
        if c.semantic_action_dim > 0:
            if semantic_action is None:
                semantic_action = audio.new_zeros(
                    batch, c.primitive_frames, c.semantic_action_dim
                )
            if semantic_action.shape != (batch, c.primitive_frames, c.semantic_action_dim):
                raise ValueError("semantic action input must have one vector per frame")
            if semantic_action_present is None:
                semantic_action_present = torch.zeros(
                    batch, c.primitive_frames, dtype=torch.bool, device=audio.device
                )
        if c.use_desc_text:
            if semantic_action_tokens is None or semantic_action_spans is None:
                semantic_action_tokens = audio.new_zeros(batch, 0, c.text_dim)
                semantic_action_spans = audio.new_zeros(batch, 0, 2)
            if semantic_action_tokens.ndim != 3 or semantic_action_tokens.shape[0] != batch or semantic_action_tokens.shape[2] != c.text_dim:
                raise ValueError("semantic action tokens must be [batch,tokens,text_dim]")
            if semantic_action_spans.shape != (*semantic_action_tokens.shape[:2], 2):
                raise ValueError("semantic action token spans have wrong shape")
        base_time = self.time_mlp(sinusoidal_embedding(timesteps, c.embedding_dim))
        body_time = base_time + self.body_time_bias
        face_time = base_time + self.face_time_bias
        if face_style_embedding is None or face_style_embedding.shape != (batch, c.face_style_dim):
            raise ValueError("face_style_embedding must be [batch,face_style_dim]")
        face_style = face_style_embedding
        if drop_face_style is not None:
            if drop_face_style.shape != (batch,):
                raise ValueError("drop_face_style must have shape [batch]")
            null_style = self.face_null_style[None].expand(batch, -1)
            face_style = torch.where(drop_face_style[:, None], null_style, face_style)

        body_tokens, body_history_available = self._tokens_with_bos(
            body_history, noisy_body_latent, body_time, body_token_valid(body_history_valid, body_history),
            self.body_latent_projection, self.body_latent_projection,
            getattr(self, "body_history_memory", None), self.body_history_bos)
        if face_history_valid is None:
            raise ValueError("Missing face history validity mask")
        face_tokens, face_history_available = self._face_tokens_with_bos(
            face_history, noisy_face_latent, face_time, face_history_valid)
        body_condition, body_allowed = self._condition(
            audio,
            text,
            body_condition_allowed,
            self.body_audio_projection,
            self.body_text_projection,
            self.no_text_condition,
            self.body_null_condition,
            text_present,
            drop_speech,
        )
        face_condition, face_allowed = self._condition(
            audio,
            text,
            face_condition_allowed,
            self.face_audio_projection,
            self.face_text_projection,
            self.no_text_condition,
            self.face_null_condition,
            text_present,
            drop_speech,
        )
        if c.semantic_action_dim > 0:
            assert semantic_action is not None
            assert semantic_action_present is not None
            aligned_action = self._semantic_action_condition(
                semantic_action,
                semantic_action_present,
                self.no_semantic_action_condition,
                drop_speech,
            )
            body_stride = c.primitive_frames // c.body_latent_tokens
            face_stride = c.primitive_frames // c.face_latent_tokens
            body_semantic_condition = self.body_semantic_action_projection(
                aligned_action.reshape(
                    batch, c.body_latent_tokens, body_stride, c.semantic_action_dim
                ).mean(dim=2)
            )
            face_semantic_condition = self.face_semantic_action_projection(
                aligned_action.reshape(
                    batch, c.face_latent_tokens, face_stride, c.semantic_action_dim
                ).mean(dim=2)
            )
        if c.use_desc_text:
            assert semantic_action_tokens is not None and semantic_action_spans is not None
            desc_valid = (semantic_action_spans[..., 0] >= 0) & (
                semantic_action_spans[..., 1] > semantic_action_spans[..., 0]
            )
            if drop_speech is not None:
                desc_valid = desc_valid & ~drop_speech[:, None]
            starts = semantic_action_spans[..., 0][:, None, :]
            ends = semantic_action_spans[..., 1][:, None, :]
            def description_mask(count: int) -> torch.Tensor:
                stride = c.primitive_frames // count
                query_start = (torch.arange(count, device=audio.device) * stride)[None, :, None]
                query_end = query_start + stride
                matches = desc_valid[:, None, :] & (starts < query_end) & (ends > query_start)
                # Use the fallback token when no description matches this time interval.
                return torch.cat((matches, ~matches.any(dim=-1, keepdim=True)), dim=-1)
            body_desc_allowed = description_mask(c.body_latent_tokens)
            face_desc_allowed = description_mask(c.face_latent_tokens)
            body_desc = torch.cat((
                self.body_description_projection(semantic_action_tokens),
                self.no_description_condition[None, None].expand(batch, 1, -1),
            ), dim=1)
            face_desc = torch.cat((
                self.face_description_projection(semantic_action_tokens),
                self.no_description_condition[None, None].expand(batch, 1, -1),
            ), dim=1)
        body_history_length = body_tokens.shape[1] - noisy_body_latent.shape[1]
        face_history_length = face_tokens.shape[1] - noisy_face_latent.shape[1]
        body_padding = face_padding = None
        if body_valid is not None:
            body_padding = torch.cat((torch.zeros(batch,body_history_length,dtype=torch.bool,device=audio.device),~body_valid),1)
            face_padding = torch.cat((torch.zeros(batch,face_history_length,dtype=torch.bool,device=audio.device),~face_valid),1)
        if face_history_available is not None:
            future_available = (torch.ones(batch, noisy_face_latent.shape[1], dtype=torch.bool, device=audio.device)
                                if face_valid is None else face_valid)
            face_padding = ~torch.cat((face_history_available, future_available), 1)
        if body_history_available is not None:
            future_available = (torch.ones(batch, noisy_body_latent.shape[1], dtype=torch.bool, device=audio.device)
                                if body_valid is None else body_valid)
            body_padding = ~torch.cat((body_history_available, future_available), 1)
        paired = torch.ones(batch, dtype=torch.bool, device=audio.device)
        if body_present is not None:
            paired &= body_present
        if face_present is not None:
            paired &= face_present
        if interaction_present is not None:
            if interaction_present.shape != (batch,):
                raise ValueError("interaction_present must have shape [batch]")
            paired &= interaction_present
        body_from_face, face_from_body = self._fusion_masks(batch, audio.device)
        fusion_index = 0
        interaction_start = c.local_layers
        interaction_end = interaction_start + c.interaction_layers
        for layer_index, (body_block, face_block) in enumerate(
            zip(self.body_blocks, self.face_blocks)
        ):
            face_tokens = self.face_style_modulations[layer_index](face_tokens, face_style)
            body_tokens = body_block(
                body_tokens, body_history_length, body_condition, body_allowed,
                **({"token_padding_mask": body_padding} if body_padding is not None else {}),
                **({"condition_required": body_condition_required} if body_condition_required is not None else {}),
            )
            face_tokens = face_block(
                face_tokens, face_history_length, face_condition, face_allowed,
                **({"token_padding_mask": face_padding} if face_padding is not None else {}),
                **({"condition_required": face_condition_required} if face_condition_required is not None else {}),
            )
            if c.semantic_action_dim > 0:
                body_future = self.body_semantic_action_blocks[layer_index](
                    body_tokens[:, body_history_length:],
                    body_semantic_condition,
                )
                face_future = self.face_semantic_action_blocks[layer_index](
                    face_tokens[:, face_history_length:],
                    face_semantic_condition,
                )
                body_tokens = torch.cat(
                    (body_tokens[:, :body_history_length], body_future), dim=1
                )
                face_tokens = torch.cat(
                    (face_tokens[:, :face_history_length], face_future), dim=1
                )
            if c.use_desc_text:
                body_future = self.body_description_blocks[layer_index](
                    body_tokens[:, body_history_length:], body_desc, body_desc_allowed
                )
                face_future = self.face_description_blocks[layer_index](
                    face_tokens[:, face_history_length:], face_desc, face_desc_allowed
                )
                body_tokens = torch.cat((body_tokens[:, :body_history_length], body_future), dim=1)
                face_tokens = torch.cat((face_tokens[:, :face_history_length], face_future), dim=1)
            if interaction_start <= layer_index < interaction_end:
                body_future, face_future = self.fusions[fusion_index](
                    body_tokens[:, body_history_length:],
                    face_tokens[:, face_history_length:],
                    body_from_face,
                    face_from_body,
                    paired,
                    **({"body_valid":body_valid,"face_valid":face_valid} if body_valid is not None else {}),
                )
                body_tokens = torch.cat(
                    (body_tokens[:, :body_history_length], body_future), dim=1
                )
                face_tokens = torch.cat(
                    (face_tokens[:, :face_history_length], face_future), dim=1
                )
                fusion_index += 1
        body = self.body_output(
            self.body_final_norm(body_tokens[:, body_history_length:])
        )
        face = self.face_output(
            self.face_final_norm(face_tokens[:, face_history_length:])
        )
        if body_valid is not None:
            body = body.masked_fill(~body_valid[..., None], 0)
            face = face.masked_fill(~face_valid[..., None], 0)
        return body, face
