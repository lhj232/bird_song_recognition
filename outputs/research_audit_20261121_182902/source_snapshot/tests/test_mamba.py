import torch
ckpt = torch.load(r"D:\Projects\MambaBird\experiments\v2_logmel_audiomamba_20260622_153310\checkpoints\best.pt", map_location="cpu")
sd = ckpt["model_state_dict"]
print("总数:", len(sd))
for k, v in sd.items():
    print(k, tuple(v.shape))