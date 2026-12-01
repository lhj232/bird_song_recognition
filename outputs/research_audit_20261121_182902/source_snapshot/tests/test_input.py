import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from mambabird.backbone.mamba.audio_mamba import AudioMamba

cfg = dict(d_model=128, n_layers=4, d_state=16, d_conv=4,
           expand_factor=2, in_channels=1, num_classes=182)
m = AudioMamba(cfg).cuda()
opt = torch.optim.AdamW(m.parameters())
opt_ids = {id(p) for p in opt.param_groups[0]["params"]}
_ = m(torch.randn(2, 1, 128, 501).cuda())
print("不在优化器中的参数个数:", len({id(p) for p in m.parameters()} - opt_ids))
print([k for k in m.state_dict() if "input_proj" in k])