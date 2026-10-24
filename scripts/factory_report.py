"""Сводка по журналам фабрик (outputs/factory/ledger*.csv) -> docs/FACTORY.md.

    python scripts/factory_report.py
"""
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pvh.autolab import findings  # noqa: E402
from pvh.config import load_config, resolve  # noqa: E402

cfg = load_config()
OUT = resolve(cfg["paths"]["outputs"]) / "factory"
L = pd.read_csv(OUT / "ledger.csv")
lines = [f"# Фабрика идей: сводка ({datetime.now():%Y-%m-%d %H:%M})\n",
         "Случайный перебор на быстром движке (`scripts/factory.py`): наборы групп признаков × потеря × усадка × вес свежих "
         "данных × винзоризация. Каждая четвёртая идея — плацебо (одна группа заменена шумом или сдвинута по времени). "
         "Отбор по 2017–23, подтверждение на 2024–26; кандидаты дополнительно проверяются на устойчивость к "
         "гиперпараметрам (`scripts/factory_verify.py`).\n",
         f"**Идей в журнале: {len(L)}**, из них плацебо {int(L['плацебо'].sum())}.\n",
         "| вариант | реальные: лучше сдачи на обоих | плацебо: лучше сдачи на обоих | кандидатов | ожидаемо случайных |",
         "|---|---|---|---|---|"]
for v, title in [("отдельно к сдаче: ", "отдельно"), ("вместо bg: ", "вместо big_gaps"), ("третьим: ", "третьим членом")]:
    ok = (L[v + "dev"] < 0) & (L[v + "conf"] < 0)
    f = findings(L, v)
    lines.append(f"| {title} | {100 * ok[~L['плацебо']].mean():.1f}% | {100 * ok[L['плацебо']].mean():.1f}% | {len(f)} | "
                 f"{f.attrs['ожидаемо случайных']:.1f} |")
ok_n = (L["к naive: dev"] < 0) & (L["к naive: conf"] < 0)
lines += ["", f"Лучше naive на обоих периодах: реальные {100 * ok_n[~L['плацебо']].mean():.1f}%, "
          f"плацебо {100 * ok_n[L['плацебо']].mean():.1f}% (у плацебо остаётся сильное ядро — big_gaps и т. п.).", ""]

# какие группы чаще среди лучших (реальные идеи, вариант «третьим»): доля в топ-10% по dev с conf < 0 против доли в журнале
real = L[~L["плацебо"]].copy()
real["groups"] = real["spec"].map(lambda s: json.loads(s)["groups"])
top = real[(real["третьим: dev"] <= real["третьим: dev"].quantile(0.1)) & (real["третьим: conf"] < 0)]
cnt_all = pd.Series([g for gs in real["groups"] for g in gs]).value_counts()
cnt_top = pd.Series([g for gs in top["groups"] for g in gs]).value_counts()
enr = (cnt_top / len(top)) / (cnt_all / len(real))
enr = enr[cnt_all.reindex(enr.index) >= 20].dropna().sort_values(ascending=False)
lines += ["## Какие группы чаще встречаются среди лучших (третьим членом: топ-10% по 2017–23 и лучше на 2024–26)", "",
          "| группа | во сколько раз чаще, чем в среднем | идей с группой |", "|---|---|---|"]
lines += [f"| `{g}` | {e:.2f} | {int(cnt_all[g])} |" for g, e in enr.head(12).items()]
lines += ["", "Это подсказка, где искать, а не находка: группы ядра (big_gaps и т. п.) попадают в топ вместе с любым шумом."]

vf = OUT / "verify.csv"
if vf.exists():
    V = pd.read_csv(vf)
    g = V.groupby(["вариант", "тип"])["устойчива"].agg(["sum", "count"])
    lines += ["", "## Проверка устойчивости (48 сочетаний гиперпараметров, порог 75%)", "",
              "| вариант | тип | устойчивых | проверено | средняя доля соседей |", "|---|---|---|---|---|"]
    share = V.groupby(["вариант", "тип"])["доля соседей лучше сдачи на обоих"].mean()
    lines += [f"| {a} | {b} | {int(r['sum'])} | {int(r['count'])} | {share[(a, b)]:.2f} |" for (a, b), r in g.iterrows()]

w1 = OUT / "ledger_w1.csv"
if w1.exists():
    W = pd.read_csv(w1)
    okw = (W["к S5: dev"] < 0) & (W["к S5: conf"] < 0)
    lines += ["", "## Фабрика 1-й недели (`scripts/factory_w1.py`)", "",
              f"Наборов: {len(W)} (плацебо {int(W['плацебо'].sum())}). Лучше week1_strong на обоих периодах: "
              f"реальные {100 * okw[~W['плацебо']].mean():.1f}%, плацебо {100 * okw[W['плацебо']].mean():.1f}%.", ""]
    cut = W["к S5: dev"].quantile(0.1)
    top = W[(W["к S5: dev"] <= cut) & (W["к S5: dev"] < 0)]
    pl = top[top["плацебо"]]
    thr = min(0.0, pl["к S5: conf"].min()) if len(pl) else 0.0
    cand = top[~top["плацебо"] & (top["к S5: conf"] < thr)]
    lines.append(f"Кандидатов (топ-10% по 2017–23, на 2024–26 лучше всех {len(pl)} плацебо из топа): {len(cand)}; "
                 f"ожидаемо случайных ≈ {(~top['плацебо']).sum() / (len(pl) + 1):.1f}.")
    if len(cand):
        lines += ["", "| набор | неделя 1 | к S5 2017–23 | к S5 2024–26 |", "|---|---|---|---|"]
        lines += [f"| {r['идея']} | {r['h1']:.3f} | {r['к S5: dev']:+.4f} | {r['к S5: conf']:+.4f} |"
                  for _, r in cand.sort_values("к S5: conf").head(10).iterrows()]
(ROOT / "docs" / "FACTORY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
