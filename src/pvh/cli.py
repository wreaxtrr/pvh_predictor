"""Командная строка: python run.py <команда> [--synthetic] [--target S019] [--origin 2025-07-28]."""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from .backtest import leaderboard, make_origins, per_origin_metrics, run_backtest
from .stacking import fit_weights, oos_select_records, oos_stack_records, select_best
from .config import load_config, resolve
from .data import actuals_after, build_catalog, history_until, snap_origin
from .intervals import residual_quantiles
from .leadlag import lead_lag_table
from .models import AVAILABLE
from .pipeline import data_file, load_data, make_forecast, output_dir, write_run_meta, write_submission

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def _models_arg(s: str | None, default: list[str]) -> list[str]:
    return [m.strip() for m in s.split(",")] if s else list(default)


def cmd_demo_data(cfg, args):
    from .synthetic import make_synthetic_long

    path = data_file(cfg, True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = make_synthetic_long()
    df.to_csv(path, index=False)
    print(f"Синтетика: {len(df)} строк, {df['series_id'].nunique()} рядов -> {path}")
    print("Дальше: python run.py backtest --synthetic")


def cmd_catalog(cfg, args):
    long, panel = load_data(cfg, args.synthetic)
    cat = build_catalog(long)
    out = output_dir(cfg, args.synthetic) / "catalog.csv"
    cat.to_csv(out, index=False)
    print(cat.to_string(index=False, max_rows=60))
    print(f"\n{len(cat)} рядов, недель в панели: {len(panel)} ({panel.index.min().date()} - {panel.index.max().date()})")
    print(f"-> {out}")


def cmd_backtest(cfg, args):
    long, panel = load_data(cfg, args.synthetic)
    bt = cfg["backtest"]
    H, target, origin = cfg["horizon"], cfg["target"], cfg["origin"]
    hist = history_until(panel, origin)  # даже в бэктесте ничего после боевой отсечки
    origins = make_origins(hist, target, H, args.first_origin or bt["first_origin"], args.step or bt["step_weeks"],
                           bt["min_history_weeks"])
    if not origins:
        sys.exit("Нет ни одной даты отсечки с полным горизонтом — проверьте first_origin / историю цели")
    models = _models_arg(args.models, bt["models"])
    stack_cfg = cfg.get("stack", {})
    want_stack, want_switch = "stack" in models, "switch" in models
    models = [m for m in models if m not in ("stack", "switch")]  # считаются после бэктеста из прогнозов членов
    if want_stack:
        models += [m for m in ["naive", *stack_cfg.get("members", [])] if m not in models]
    if want_switch:
        models += [m for m in ["naive", *cfg.get("switch", {}).get("candidates", [])] if m not in models]
    print(f"Бэктест {target}: {len(origins)} дат отсечки {origins[0].date()} - {origins[-1].date()}, "
          f"шаг {args.step or bt['step_weeks']} нед.\nМодели: {', '.join(models)}")

    rec = run_backtest(hist, target, models, cfg, origins, H)
    out = output_dir(cfg, args.synthetic)
    base_rec = rec
    if want_stack:
        rec = pd.concat([rec, _run_stack(base_rec, stack_cfg, H, out)], ignore_index=True)
    if want_switch:
        rec = pd.concat([rec, _run_switch(base_rec, cfg.get("switch", {}), H, out)], ignore_index=True)
    st = cfg["strategy"]
    po = per_origin_metrics(rec, st["deadband"], st["mode"])
    lb = leaderboard(po, horizon=H)

    rec.to_csv(out / "backtest_records.csv", index=False)
    po.to_csv(out / "backtest_per_origin.csv", index=False)
    lb.to_csv(out / "backtest_summary.csv")
    for m in rec["model"].unique():
        residual_quantiles(rec, m, cfg["forecast"]["interval_levels"]).to_csv(out / f"intervals_{m}.csv")
    print("\nЛидерборд (среднее по датам отсечки; sMAPE в %, P&L в % от последней цены):")
    print(lb.to_string())
    print(f"\n-> {out}")


def _run_stack(rec: pd.DataFrame, stack_cfg: dict, H: int, out) -> pd.DataFrame:
    """Стек: честная оценка на бэктесте (веса только из прошлого) + веса для боевого прогноза."""
    members = [m for m in stack_cfg.get("members", []) if m in set(rec["model"]) and m != "naive"]
    buckets = [tuple(b) for b in stack_cfg.get("buckets", [[1, 4], [5, H]])]
    stack_rec, w_hist = oos_stack_records(rec, members, buckets, H, stack_cfg.get("min_past_origins", 52))
    final = fit_weights(rec, members, buckets)
    final.to_csv(out / "stack_weights.csv", index=False)
    if not w_hist.empty:
        w_hist.to_csv(out / "stack_weights_history.csv", index=False)
    print(f"\nСтек из {', '.join(members)}; веса для боевого прогноза (0 = член не помогает):")
    print(final.round(3).to_string(index=False))
    return stack_rec


def _run_switch(rec: pd.DataFrame, sw_cfg: dict, H: int, out) -> pd.DataFrame:
    """Переключатель: на корзину горизонтов — лучшая модель; в бэктесте выбор только по прошлым отсечкам."""
    cands = [m for m in sw_cfg.get("candidates", []) if m in set(rec["model"])]
    cands = list(dict.fromkeys(["naive", *cands]))
    buckets = [tuple(b) for b in sw_cfg.get("buckets", [[1, 4], [5, 8], [9, H]])]
    sw_rec, hist = oos_select_records(rec, cands, buckets, H, sw_cfg.get("min_past_origins", 52))
    final = select_best(rec, cands, buckets)
    final.to_csv(out / "switch_choice.csv", index=False)
    if not hist.empty:
        hist.to_csv(out / "switch_history.csv", index=False)
    print("\nПереключатель по горизонтам — модели для боевого прогноза:")
    print(final.round(3).to_string(index=False))
    return sw_rec


def cmd_holdout(cfg, args):
    """Оценка на неделях после боевой отсечки — только если они есть в данных (демо/синтетика)."""
    long, panel = load_data(cfg, args.synthetic)
    H, target, origin = cfg["horizon"], cfg["target"], cfg["origin"]
    if np.isnan(actuals_after(panel, target, origin, H)).all():
        print(f"После {origin.date()} данных по {target} нет — это нормально для боевого режима.")
        return
    models = _models_arg(args.models, cfg["backtest"]["models"])
    rec = run_backtest(panel, target, models, cfg, [origin], H, verbose=False)
    st = cfg["strategy"]
    po = per_origin_metrics(rec, st["deadband"], st["mode"]).set_index("model").drop(columns="origin")
    print(f"Holdout {target} с отсечкой {origin.date()}:")
    print(po.sort_values("smape").round(3).to_string())


def cmd_forecast(cfg, args):
    long, panel = load_data(cfg, args.synthetic)
    model = args.model or cfg["forecast"]["model"]
    out = output_dir(cfg, args.synthetic)
    qpath = out / f"intervals_{model}.csv"
    qtable = pd.read_csv(qpath, index_col="h") if qpath.exists() else None
    df, last = make_forecast(panel, cfg, model, cfg["origin"], cfg["target"], qtable)
    df.to_csv(out / "forecast_detailed.csv", index=False)
    fc_path, st_path = write_submission(df, cfg, out)
    write_run_meta(cfg, out, args.synthetic, model=model, interval_source=str(qpath) if qtable is not None else "random_walk")

    print(f"{cfg['target']}, отсечка {cfg['origin'].date()}, модель {model}. Последняя цена: {last:.4f}")
    show = df[df["horizon"].isin([1, 4, 13, 26, 52])][[c for c in df.columns if not c.startswith("m_")]]
    show = show.assign(week_start=show["week_start"].dt.strftime("%Y-%m-%d"))
    print(show.round(4).to_string(index=False))
    pos = df["position"].value_counts().to_dict()
    print(f"Позиции: {pos}. Интервалы: {'по бэктесту' if qtable is not None else 'случайное блуждание (сначала запустите backtest)'}")
    if args.synthetic:
        print("ВНИМАНИЕ: это прогноз по синтетике, не сдавать.")
    print(f"-> {fc_path}\n-> {st_path}")


def cmd_leadlag(cfg, args):
    long, panel = load_data(cfg, args.synthetic)
    hist = history_until(panel, cfg["origin"])
    tbl = lead_lag_table(hist, cfg["target"], max_lag=args.max_lag)
    if tbl.empty:
        print("Недостаточно пересечений рядов с целью")
        return
    names = build_catalog(long).set_index("series_id")["name"]
    tbl.insert(1, "name", tbl["series_id"].map(names))
    out = output_dir(cfg, args.synthetic) / "leadlag.csv"
    tbl.to_csv(out, index=False)
    print(f"Кто опережает {cfg['target']} (корреляция недельных лог-доходностей, лаг в неделях):")
    print(tbl.head(25).round(3).to_string(index=False))
    print(f"-> {out}")


def cmd_fetch_futures(cfg, args):
    from .external.futures import fetch_pvc_curve_dce, fetch_pvc_futures_sina, fetch_pvc_main_sina

    if not args.skip_main:
        main_path = resolve(cfg["models"]["futures_main"])
        print("V0 (главный контракт): запрос к Sina...", flush=True)
        m = fetch_pvc_main_sina(main_path)
        print(f"V0 (главный контракт): {len(m)} дней, {m['date'].min().date()} - {m['date'].max().date()} -> {main_path}")
    if args.skip_curve:
        return
    path = resolve(cfg["models"]["futures_curve"])
    if args.source == "dce":
        print(f"Кривая с сайта DCE {args.first_year}–{args.last_year}, помесячно (можно прервать и перезапустить):")
        df = fetch_pvc_curve_dce(args.first_year, args.last_year, path)
    else:
        df = fetch_pvc_futures_sina(args.first_year, args.last_year, path)
    if len(df):
        print(f"Кривая: {len(df)} строк, контрактов: {df['contract'].nunique()}, "
              f"{df['date'].min().date()} - {df['date'].max().date()} -> {path}")
        print("Дальше — бэктест с наклоном кривой: SKIP_FETCH=1 bash scripts/futures_curve.sh")


def cmd_fetch_external(cfg, args):
    from .external.markets import GROUPS, SPECS, fetch_external

    groups = [g.strip() for g in args.only.split(",")] if args.only else None
    unknown = set(groups or []) - set(GROUPS)
    if unknown:
        sys.exit(f"Неизвестные группы: {', '.join(sorted(unknown))}. Есть: {', '.join(GROUPS)}")
    path = resolve(cfg["models"]["external"])
    n = sum(1 for s in SPECS if not groups or s.source in groups)
    print(f"Внешние ряды: {n} шт. ({', '.join(groups or GROUPS)}), с {args.start} -> {path}", flush=True)
    df = fetch_external(path, groups, args.start)
    print(f"Готово: {df['series'].nunique()} рядов в файле. В панели — колонки X_<имя>.")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # Git Bash / VS Code на Windows иначе получают cp1251
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="путь к config.yaml")
    common.add_argument("--synthetic", action="store_true", help="работать на синтетике (data/synthetic)")
    common.add_argument("--target", help="series_id цели (по умолчанию из конфига)")
    common.add_argument("--origin", help="дата отсечки YYYY-MM-DD (понедельник)")
    common.add_argument("--outputs", help="папка результатов вместо paths.outputs (для экспериментов)")

    p = argparse.ArgumentParser(prog="run.py", description="Прогноз цены ПВХ: бэктест, прогноз, файлы для сдачи")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo-data", parents=[common], help="сгенерировать синтетический датасет в формате оргов")
    sub.add_parser("catalog", parents=[common], help="каталог рядов: частота, период, число наблюдений")
    b = sub.add_parser("backtest", parents=[common], help="rolling-origin бэктест + лидерборд + интервалы")
    b.add_argument("--models", help=f"через запятую; доступны: {', '.join(AVAILABLE)}")
    b.add_argument("--step", type=int, help="шаг между датами отсечки, недель")
    b.add_argument("--first-origin", help="первая дата отсечки")
    h = sub.add_parser("holdout", parents=[common], help="оценка после боевой отсечки (если данные есть)")
    h.add_argument("--models")
    f = sub.add_parser("forecast", parents=[common], help="боевой прогноз + forecast.csv/strategy.csv")
    f.add_argument("--model", help="модель (по умолчанию forecast.model из конфига)")
    ll = sub.add_parser("leadlag", parents=[common], help="какие ряды опережают цель")
    ll.add_argument("--max-lag", type=int, default=12)
    ff = sub.add_parser("fetch-futures", parents=[common], help="скачать фьючерсы DCE на ПВХ (нужен akshare)")
    ff.add_argument("--source", choices=["sina", "dce"], default="sina",
                    help="sina — по контрактам, с V1903 (торги с 2018 года); dce — сайт биржи по дням, с 2009 года "
                         "(долго, сайт закрыт антибот-защитой)")
    ff.add_argument("--first-year", type=int, help="sina: год поставки первого контракта (с 2019); dce: первый год торгов")
    ff.add_argument("--last-year", type=int, default=2027)
    ff.add_argument("--skip-main", action="store_true", help="не перекачивать главный контракт V0")
    ff.add_argument("--skip-curve", action="store_true", help="только главный контракт V0")
    fe = sub.add_parser("fetch-external", parents=[common],
                        help="скачать валюты, энергию, фьючерсы Китая и макро (ЦБ РФ, akshare)")
    fe.add_argument("--only", help="группы источников через запятую: cbr,sina,sina_foreign,jin10,eastmoney,eastmoney_d,nbs,ppi")
    fe.add_argument("--start", default="2010-01-01", help="с какой даты хранить ряды")

    args = p.parse_args(argv)
    cfg = load_config(args.config)
    if args.target:
        cfg["target"] = args.target
    cfg["origin"] = snap_origin(args.origin or cfg["origin"])
    if args.outputs:
        cfg["paths"]["outputs"] = args.outputs
    if args.cmd == "fetch-futures" and args.first_year is None:
        args.first_year = 2019 if args.source == "sina" else 2015  # раньше V1903 Sina не отдаёт; цель — с 2015
    stack = cfg.setdefault("stack", {})  # веса стека лежат рядом с остальными результатами прогона
    stack.setdefault("weights_file", str(output_dir(cfg, args.synthetic) / "stack_weights.csv"))
    cfg.setdefault("switch", {}).setdefault("choice_file", str(output_dir(cfg, args.synthetic) / "switch_choice.csv"))

    handlers = {
        "demo-data": cmd_demo_data, "catalog": cmd_catalog, "backtest": cmd_backtest, "holdout": cmd_holdout,
        "forecast": cmd_forecast, "leadlag": cmd_leadlag, "fetch-futures": cmd_fetch_futures,
        "fetch-external": cmd_fetch_external,
    }
    try:
        handlers[args.cmd](cfg, args)
    except FileNotFoundError as e:
        sys.exit(f"Ошибка: {e}")
