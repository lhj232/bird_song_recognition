import torch
from mambabird.backbone.mamba.audio_mamba import AudioMamba

# 创建模型
config = {
    'd_model': 256,
    'n_layers': 8,
    'd_state': 16,
    'd_conv': 4,
    'expand_factor': 2,
    'num_classes': 182,
    'in_channels': 1
}
model = AudioMamba(config).cuda()

# 创建随机输入
x = torch.randn(4, 1, 128, 313).cuda()

# 前向传播
y = model(x)
print('输出形状:', y.shape)
print('输出是否包含NaN:', torch.isnan(y).any().item())

# 反向传播
loss = y.sum()
loss.backward()

# 检查梯度
for name, param in model.named_parameters():
    if param.grad is not None:
        grad_norm = param.grad.norm().item()
        if grad_norm > 0:
            print(f'✅ {name}: 梯度范数 = {grad_norm:.6f}')
        else:
            print(f'❌ {name}: 梯度为0')
    else:
        print(f'⚠️ {name}: 没有梯度')