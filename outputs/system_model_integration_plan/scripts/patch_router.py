# -*- coding: utf-8 -*-
"""注册新路由（按实际 8 空格缩进）。"""
from pathlib import Path

p = Path(r"D:\Projects\MambaBird\web_app\frontend\src\routers\index.ts")
t = p.read_text(encoding="utf-8")

anchor = """        {
          path: 'history',
          name: 'history',
          component: () => import('@/views/History.vue'),
          meta: { title: '识别记录' },
        },"""
assert anchor in t, "anchor still missing"

add = anchor + """
        {
          path: 'compare',
          name: 'compare',
          component: () => import('@/views/CompareView.vue'),
          meta: { title: '多模型比较' },
        },
        {
          path: 'models',
          name: 'models',
          component: () => import('@/views/ModelIntro.vue'),
          meta: { title: '模型介绍' },
        },
        {
          path: 'external-validation',
          name: 'external-validation',
          component: () => import('@/views/ExternalValidation.vue'),
          meta: { title: '外部验证' },
        },
        {
          path: 'about',
          name: 'about',
          component: () => import('@/views/About.vue'),
          meta: { title: '关于系统' },
        },"""
t = t.replace(anchor, add, 1)
p.write_text(t, encoding="utf-8")
print("router patched:", "'compare'" in t, "external-validation" in t)
