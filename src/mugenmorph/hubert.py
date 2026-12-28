"""Load every pretrained HuBERT tensor across PyTorch weight-norm formats."""
from pathlib import Path
import torch

def load_hubert(root):
    from transformers import HubertConfig, HubertModel
    root=Path(root)
    snapshots=sorted(root.glob('snapshots/*'))
    if snapshots:
        root=snapshots[0]
    model=HubertModel(HubertConfig.from_pretrained(root,local_files_only=True))
    state=torch.load(root/'pytorch_model.bin',map_location='cpu',mmap=True,weights_only=True)
    target=model.state_dict()
    mapped={}
    for key,value in state.items():
        if key.startswith('lm_head.'):
            continue
        name=key.removeprefix('hubert.')
        if name not in target:
            name=name.replace('.weight_g','.parametrizations.weight.original0').replace(
                '.weight_v','.parametrizations.weight.original1')
        if name not in target or name in mapped or target[name].shape!=value.shape:
            raise ValueError('Unexpected pretrained HuBERT tensor: '+key)
        mapped[name]=value
    model.load_state_dict(mapped,strict=True)
    # Require all parameters, including the positional convolution.
    for key in target:
        if not torch.equal(model.state_dict()[key],mapped[key]):
            raise ValueError('HuBERT tensor changed during load: '+key)
    return model.eval().requires_grad_(False)
