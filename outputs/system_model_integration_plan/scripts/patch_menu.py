# -*- coding: utf-8 -*-
"""在侧栏插入四个新菜单项（含图标导入）。"""
from pathlib import Path

p = Path(r"D:\Projects\MambaBird\web_app\frontend\src\layouts\MainLayout.vue")
t = p.read_text(encoding="utf-8")

anchor = """        <el-menu-item index="/species">
          <el-icon><Reading /></el-icon>
          <template #title>鸟类科普</template>
        </el-menu-item>"""
assert anchor in t, "menu anchor missing"

add = anchor + """
        <el-menu-item index="/compare">
          <el-icon><Histogram /></el-icon>
          <template #title>多模型比较</template>
        </el-menu-item>
        <el-menu-item index="/models">
          <el-icon><Cpu /></el-icon>
          <template #title>模型介绍</template>
        </el-menu-item>
        <el-menu-item index="/external-validation">
          <el-icon><DataLine /></el-icon>
          <template #title>外部验证</template>
        </el-menu-item>
        <el-menu-item index="/about">
          <el-icon><InfoFilled /></el-icon>
          <template #title>关于系统</template>
        </el-menu-item>"""
t = t.replace(anchor, add, 1)

# 图标导入：找到现有 @element-plus/icons-vue 导入并补充
import re
m = re.search(r"import \{([^}]*)\} from '@element-plus/icons-vue'", t)
assert m, "icons import missing"
names = [x.strip() for x in m.group(1).split(",") if x.strip()]
for extra in ("Histogram", "Cpu", "DataLine", "InfoFilled"):
    if extra not in names:
        names.append(extra)
new_import = "import { " + ", ".join(names) + " } from '@element-plus/icons-vue'"
t = t[:m.start()] + new_import + t[m.end():]

p.write_text(t, encoding="utf-8")
print("menu patched; icons:", names)
