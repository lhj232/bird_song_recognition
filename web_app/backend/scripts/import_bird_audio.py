import asyncio
import csv
from pathlib import Path
import sys

# 把 web_app 加入 path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select
from backend.database import AsyncSessionLocal
from backend.models import BirdSpecies, BirdAudio

CSV_PATH = Path(r"D:\Projects\MambaBird\data_raw\birdclef2024\train_metadata.csv")
AUDIO_ROOT = Path(r"D:\Projects\MambaBird\data_raw\birdclef2024\train_audio")

async def main():
    print("开始导入数据集音频...")
    
    # 1. 收集每个 label 的第一条音频路径
    label_to_file = {}
    with open(CSV_PATH, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row["primary_label"]
            filename = row["filename"]
            if label not in label_to_file:
                full_path = AUDIO_ROOT / filename
                if full_path.is_file():
                    label_to_file[label] = full_path
                    
    print(f"CSV 中解析出 {len(label_to_file)} 个有本地音频的 label")

    async with AsyncSessionLocal() as session:
        # 2. 获取所有鸟类
        res = await session.execute(select(BirdSpecies))
        sp_map = {sp.primary_label: sp.id for sp in res.scalars().all()}

        inserted = 0
        for label, filepath in label_to_file.items():
            if label not in sp_map:
                continue
            sp_id = sp_map[label]
            
            # 检查是否已经有这个类的 dataset 音频，防止重复导入
            exist = await session.execute(
                select(BirdAudio.id).where(
                    BirdAudio.species_id == sp_id,
                    BirdAudio.source_type == "dataset"
                )
            )
            if exist.scalar_one_or_none():
                continue

            audio = BirdAudio(
                species_id=sp_id,
                source_type="dataset",
                file_path=str(filepath),
                original_filename=filepath.name,
                remark="来自训练数据集自动导入"
            )
            session.add(audio)
            inserted += 1

        await session.commit()
        print(f"成功插入了 {inserted} 条音频记录。")

if __name__ == "__main__":
    asyncio.run(main())