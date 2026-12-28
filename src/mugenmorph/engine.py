"""Generate motion in 48-frame windows with up to 240 frames of context."""
from dataclasses import dataclass
import hashlib
from io import BytesIO
import threading

import numpy as np
import torch

from .hubert import load_hubert
from .presets import load_embeddings
from .motion.models.joint_denoiser import JointPortraitDenoiser, joint_denoiser_config_from_checkpoint
from .motion.models.history_validity import append_history_valid
from .motion.diffusion.joint_flow import joint_rectified_flow_sample
from .motion.conditioning.audio_features import extract_hubert_large_30fps
from .motion.conditioning.prosody import extract_prosody
from .motion.conditioning.silence import hybrid_silence_record, sample_hybrid_silence
from .motion.conditioning.temporal_mask import build_temporal_cross_attention_mask


# Match each checkpoint to its verified normalization statistics.
_FACE_STATS_DIGESTS = {
    "ef633b0c0c2f285ff9247ae4665593b58ed3e960c1406fcbdfce6ceeca807a89":
        "80785e35a827c89185ffb004b25a0ded2815c8132beb3779d5e8e645f0e4048a",
}


class ResourceError(RuntimeError):
    """An inference asset is missing or incompatible."""


def _load_face_stats(path, stats_id):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != _FACE_STATS_DIGESTS.get(stats_id):
        raise ResourceError("face_stats.npz does not match the checkpoint")
    with np.load(BytesIO(data), allow_pickle=False) as stats:
        mean, std = stats["mean"], stats["std"]
    if (mean.shape != (40,) or std.shape != (40,) or not np.isfinite(mean).all()
            or not np.isfinite(std).all() or np.any(std <= 0)):
        raise ResourceError("Expected 40 finite means and positive standard deviations")
    return mean, std


@dataclass
class MotionState:
    body: torch.Tensor
    face: torch.Tensor
    body_valid: torch.Tensor
    face_valid: torch.Tensor
    emotion: str
    body_rng: torch.Generator
    face_rng: torch.Generator


class Engine:
    def __init__(self, settings):
        self.settings = settings
        self.lock = threading.Lock()
        self.loaded = False

    def load(self):
        with self.lock:
            if self.loaded:
                return
            s = self.settings
            s.require_motion_assets()
            device = torch.device(s.device)
            try:
                checkpoint = torch.load(s.checkpoint, map_location="cpu", weights_only=True, mmap=True)
                config = joint_denoiser_config_from_checkpoint(checkpoint["model_config"])
                if (config.face_latent_dim != 40 or config.face_motion_dim != 40
                        or config.face_latent_tokens != 48 or config.primitive_frames != 48
                        or config.history_primitives != 5 or config.audio_dim != 1032
                        or config.use_desc_text or config.use_transcript):
                    raise ResourceError("unexpected motion checkpoint architecture")
                mean, std = _load_face_stats(s.face_stats, checkpoint["face_stats_sha256"])
                model = JointPortraitDenoiser(config).eval().requires_grad_(False)
                model.load_state_dict(checkpoint["denoiser"], strict=True)
                del checkpoint
                vectors = load_embeddings(s.root, config.face_style_dim)
                self.emotions = {name: torch.from_numpy(v)[None] for name, v in vectors.items()}
                hubert = load_hubert(s.hubert)
                self.device = device
                self.config = config
                self.mean = torch.from_numpy(mean)
                self.std = torch.from_numpy(std).clamp_min(1e-6)
                self.model = model.to(device)
                self.hubert = hubert.to(device)
                self.loaded = True
            except ResourceError:
                raise
            except Exception as exc:
                raise ResourceError(f"cannot load MugenMorph resources ({type(exc).__name__}): {exc}") from exc

    @torch.inference_mode()
    def new_state(self, seed: int, emotion: str) -> MotionState:
        self.load()
        c = self.config
        frames = c.history_primitives * c.primitive_frames
        if emotion not in self.emotions:
            raise ValueError("Unknown emotion preset")
        # History masks separate empty slots from motion generated in earlier windows.
        return MotionState(
            torch.zeros(1, c.body_latent_tokens * c.history_primitives, c.body_latent_dim),
            torch.zeros(1, frames, 40),
            torch.zeros(1, frames, dtype=torch.bool),
            torch.zeros(1, frames, dtype=torch.bool), emotion,
            torch.Generator(device=self.device).manual_seed(seed),
            torch.Generator(device=self.device).manual_seed(seed + 1),
        )

    @torch.inference_mode()
    def features(self, waveform, frames):
        with self.lock:
            hubert = extract_hubert_large_30fps(self.hubert, waveform, frames, self.device)
        times = np.arange(frames, dtype=np.float64) / self.settings.fps
        # The native pitch tracker needs a minimum observation window. This
        # extension affects pitch only, never HuBERT or real-audio validity.
        pitch_waveform = waveform
        if len(pitch_waveform) < 8000:
            pitch_waveform = np.pad(pitch_waveform, (0, 8000 - len(pitch_waveform)))
        prosody = extract_prosody(pitch_waveform, self.settings.sample_rate, times)
        states, _ = hybrid_silence_record(waveform, self.settings.sample_rate)
        silence = sample_hybrid_silence(states, times, len(waveform) / self.settings.sample_rate)
        return np.concatenate((hubert, prosody, silence[:, None]), axis=1).astype(np.float32)

    @torch.inference_mode()
    def step(self, state, features, valid_frames):
        c, s = self.config, self.settings
        if features.shape != (48, 1032) or not 1 <= valid_frames <= 48:
            raise ValueError("expected one padded 48-frame audio primitive")
        with self.lock:
            valid = torch.arange(48)[None] < valid_frames
            text = torch.zeros(1, 1, c.text_dim, device=self.device)
            spans = torch.full((1, 1, 2), -1.0)
            masks = []
            for tokens in (c.body_latent_tokens, c.face_latent_tokens):
                stride = 48 // tokens
                masks.append(build_temporal_cross_attention_mask(
                    latent_frame_indices=torch.arange(stride - 1, 48, stride),
                    audio_frame_indices=torch.arange(48), text_spans=spans,
                    audio_window_xi=s.audio_window_xi,
                    audio_padding_mask=~valid, text_padding_mask=spans[..., 0] < 0,
                ).to(self.device))
            body, face = joint_rectified_flow_sample(
                self.model,
                body_shape=(1, c.body_latent_tokens, c.body_latent_dim),
                face_shape=(1, c.face_latent_tokens, c.face_latent_dim),
                body_history=state.body.to(self.device), face_history=state.face.to(self.device),
                body_history_valid=state.body_valid.to(self.device),
                face_history_valid=state.face_valid.to(self.device),
                audio=torch.from_numpy(features)[None].to(self.device),
                text=text,
                body_condition_allowed=masks[0], face_condition_allowed=masks[1],
                text_present=torch.zeros(1, dtype=torch.bool, device=self.device),
                semantic_action=torch.zeros(1, 48, c.semantic_action_dim, device=self.device),
                semantic_action_present=torch.zeros(1, 48, dtype=torch.bool, device=self.device),
                emotion=state.emotion,
                face_style_embedding=self.emotions[state.emotion].to(self.device),
                steps=s.flow_steps,
                conditioning_frame_valid=valid.to(self.device) if valid_frames < 48 else None,
                body_generator=state.body_rng, face_generator=state.face_rng,
            )
            body, face = body.cpu(), face.cpu()
            if not torch.isfinite(body).all() or not torch.isfinite(face).all():
                raise RuntimeError("MugenMorph sampler returned non-finite motion")
            state.body = torch.cat((state.body, body), dim=1)[:, -state.body.shape[1]:]
            state.face = torch.cat((state.face, face), dim=1)[:, -state.face.shape[1]:]
            state.body_valid = append_history_valid(state.body_valid, 48)
            state.face_valid = append_history_valid(state.face_valid, 48)
            return (face[0, :valid_frames] * self.std + self.mean).numpy()
