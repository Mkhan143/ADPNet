import json
import random
from pathlib import Path
import numpy as np
import torch

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def device_for(name):
    if name=="auto": name="cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)

def load_checkpoint(model, path, device="cpu"):
    state=torch.load(path,map_location=device,weights_only=True)
    for key in ("state_dict","model_state_dict","model"):
        if isinstance(state,dict) and key in state:
            state=state[key]; break
    if not isinstance(state,dict): raise TypeError("Expected a state dictionary")
    if state and all(k.startswith("module.") for k in state): state={k[7:]:v for k,v in state.items()}
    model.load_state_dict(state,strict=True)
    return model

def write_json(path, data):
    Path(path).write_text(json.dumps(data,indent=2)+"\n")
