import os
import json
from pathlib import Path

# 配置
DATA_ROOT = "/mnt/e/bird/birdsdata/birdsdata/test2/dataset"
OUTPUT_DIR = "./data/datafiles"
LABEL_CSV = "./data/birdclef_labels.csv"

# 读取标签映射
label_map = {}
with open(LABEL_CSV, 'r') as f:
    lines = f.readlines()
    for line in lines[1:]:  # 跳过标题行
        parts = line.strip().split(',')
        label_map[parts[2]] = parts[1]  # display_name -> mid

# 生成 JSON
for split in ['train', 'val']:
    split_dir = os.path.join(DATA_ROOT, split)
    wav_list = []
    
    for class_name in os.listdir(split_dir):
        class_dir = os.path.join(split_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        
        # 获取标签
        if class_name not in label_map:
            print(f"警告: {class_name} 不在标签映射中")
            continue
        
        label = label_map[class_name]
        
        # 遍历音频文件
        for wav_file in os.listdir(class_dir):
            if wav_file.endswith('.wav'):
                wav_path = os.path.abspath(os.path.join(class_dir, wav_file))
                wav_list.append({
                    "wav": wav_path,
                    "labels": label
                })
    
    # 保存 JSON
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if split == 'train':
        output_file = os.path.join(OUTPUT_DIR, "birdclef_train_data.json")
    else:
        output_file = os.path.join(OUTPUT_DIR, "birdclef_valid_data.json")
    
    with open(output_file, 'w') as f:
        json.dump({"data": wav_list}, f, indent=1)
    
    print(f"{split}: {len(wav_list)} 个样本保存到 {output_file}")
