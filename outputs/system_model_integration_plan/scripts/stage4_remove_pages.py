# -*- coding: utf-8 -*-
"""删除 /compare /models /external-validation 页面、路由、菜单，并清理失效引用。"""
import re
from pathlib import Path

R = Path(r"D:\Projects\MambaBird\web_app\frontend\src")

# 1) 删除页面组件
for name in ("CompareView.vue", "ModelIntro.vue", "ExternalValidation.vue", "components/RecognitionTimeline.vue"):
    p = R / name
    if p.is_file():
        p.unlink()
        print("  deleted", name)

# 2) 路由：移除三条
p = R / "routers/index.ts"
t = p.read_text(encoding="utf-8")
for key in ("compare", "models", "external-validation"):
    t = re.sub(
        r"\n        \{\n          path: '" + re.escape(key) + r"',\n"
        r"          name: '" + re.escape(key) + r"',\n"
        r"          component: \(\) => import\('@/views/[^']+'\),\n"
        r"          meta: \{ title: '[^']+' \},\n        \},",
        "",
        t,
    )
p.write_text(t, encoding="utf-8")
print("  routes remaining:", re.findall(r"path: '([a-z-]+)'", t))

# 3) 菜单：移除三项
p = R / "layouts/MainLayout.vue"
t = p.read_text(encoding="utf-8")
for key, title in (("/compare", "多模型比较"), ("/models", "模型介绍"), ("/external-validation", "外部验证")):
    t = re.sub(
        r"\n        <el-menu-item index=\"" + re.escape(key) + r"\">\n"
        r"          <el-icon><[^>]+></el-icon>\n"
        r"          <template #title>" + re.escape(title) + r"</template>\n"
        r"        </el-menu-item>",
        "",
        t,
    )
p.write_text(t, encoding="utf-8")
print("  menu items:", re.findall(r'index="(/[a-z-]+)"', t))
