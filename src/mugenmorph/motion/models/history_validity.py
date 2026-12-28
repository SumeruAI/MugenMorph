"""Track which body and face history slots contain generated motion."""
import torch


def body_token_valid(valid, tokens):
    if valid is None or valid.ndim != 2 or valid.shape[0] != len(tokens) or valid.shape[1] % tokens.shape[1]:
        raise ValueError("body_history_valid must describe complete codec groups")
    groups = valid.reshape(len(tokens), tokens.shape[1], -1)
    if (groups.any(-1) != groups.all(-1)).any():
        raise ValueError("body history validity cannot split a codec group")
    return validate_history_valid(groups.all(-1), tokens)


def validate_history_valid(valid, history):
    if valid.dtype != torch.bool or valid.shape != history.shape[:2] or valid.device != history.device:
        raise ValueError("face history validity must be device-aligned bool [batch,history_frames]")
    if ((valid[:, :-1]) & ~valid[:, 1:]).any():
        raise ValueError("face history must be a contiguous real suffix, not holes or a real prefix")
    return valid


def append_history_valid(valid, frames):
    """Mark appended frames as valid and keep any remaining left padding masked."""
    return torch.cat((valid, torch.ones((len(valid), frames), dtype=torch.bool, device=valid.device)), 1)[:, -valid.shape[1]:]
