# -*- coding: utf-8 -*-
"""修正 pass 关键字冲突（列名 pass -> ok）。"""
from pathlib import Path

p = Path(r"D:\Projects\MambaBird\outputs\final_project_archive\scripts\03_archive.py")
t = p.read_text(encoding="utf-8")
t = t.replace('claims = pd.read_csv(OUT / "_claim_checks.csv")',
              'claims = pd.read_csv(OUT / "_claim_checks.csv").rename(columns={"pass": "ok"})')
t = t.replace('{int(claims["pass"].sum())}', '{int(claims["ok"].sum())}')
t = t.replace("{'✅' if r.pass else '❌'}", "{'✅' if r.ok else '❌'}")
t = t.replace("{'✅' if r.ok else '❌'}", "{'OK' if r.ok else 'FAIL'}")
p.write_text(t, encoding="utf-8")
print("patched:", "r.ok" in t, "claims[\"ok\"]" in t, "r.pass" not in t)
