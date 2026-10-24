"""Командная строка: python run.py <команда> [--synthetic] [--target S019] [--origin 2025-07-28]."""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from .backtest import leaderboard, make_origins, per_origin_metrics, run_backtest
from .config import load_config, resolve
from .data import actuals_after, build_catalog, history_until, snap_origin
from .intervals import residual_quantiles
from .leadlag import lead_lag_table
from .models import AVAILABLE
from .pipeline import add_stacks, data_cutoff, data_file, load_data, make_forecast, output_dir, write_run_meta, write_submission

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
    print(f"Бэктест {target}: {len(origins)} дат отсечки {origins[0].date()} - {origins[-1].date()}, "
          f"шаг {args.step or bt['step_weeks']} нед.\nМодели: {', '.join(models)}")

    rec = add_stacks(run_backtest(hist, target, models, cfg, origins, H), cfg, hist)
    st = cfg["strategy"]
    po = per_origin_metrics(rec, st["deadband"], st["mode"])
    lb = leaderboard(po)

    out = output_dir(cfg, args.synthetic)
    rec.to_csv(out / "backtest_records.csv", index=False)
    po.to_csv(out / "backtest_per_origin.csv", index=False)
    lb.to_csv(out / "backtest_summary.csv")
    for m in rec["model"].unique():
        residual_quantiles(rec, m, cfg["forecast"]["interval_levels"]).to_csv(out / f"intervals_{m}.csv")
    print("\nЛидерборд (среднее по датам отсечки; sMAPE в %, P&L в % от последней цены):")
    print(lb.to_string())
    print(f"\n-> {out}")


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
    rpath = out / "backtest_records.csv"
    records = pd.read_csv(rpath, parse_dates=["origin", "week_start"]) if rpath.exists() else None
    df, last = make_forecast(panel, cfg, model, cfg["origin"], cfg["target"], qtable, records)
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


def cmd_run_all(cfg, args):
    """Полный цикл с нуля: бэктест всех моделей → ансамбли → боевой прогноз → файлы для сдачи."""
    cmd_backtest(cfg, args)
    cmd_forecast(cfg, args)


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
    from .external.futures import fetch_pvc_futures_sina

    long, panel = load_data(cfg, args.synthetic)
    path = resolve(cfg["models"]["futures_curve"])
    df = fetch_pvc_futures_sina(args.first_year, args.last_year, path, cutoff=data_cutoff(cfg))
    print(f"{len(df)} строк, контрактов: {df['contract'].nunique()}, {df['date'].min().date()} - {df['date'].max().date()}")
    print(f"-> {path}")


def cmd_fetch_external(cfg, args):
    """Скачать внешние ряды строго до даты отсечки, которую задают данные оргов."""
    from .external import sources as src

    long, panel = load_data(cfg, args.synthetic)
    cutoff = data_cutoff(cfg)
    d = resolve(cfg["external"]["dir"])
    print(f"Отсечка внешних данных: {cutoff.date()} (по данным оргов) -> {d}")
    steps = {
        "futures": lambda: src.fetch_futures_main(cutoff, d / "futures_main.csv"),
        "macro": lambda: src.fetch_macro(cutoff, d / "macro.csv"),
        "spot": lambda: src.fetch_spot_100ppi(cutoff, d / "spot_100ppi.csv"),
        "positions": lambda: src.fetch_positions_sina(cutoff, d / "positions_V.csv", d / "dominant_contracts.csv"),
        "news": lambda: src.fetch_news_gdelt(cutoff, d / "news_gdelt.csv"),
        "extra": lambda: src.fetch_extra(cutoff, d / "extra.csv"),
        "freight": lambda: src.fetch_freight(cutoff, d / "freight.csv"),
        "steo": lambda: src.fetch_steo(cutoff, d / "steo.csv"),
        "weather": lambda: src.fetch_weather(cutoff, d / "weather.csv"),
        "world": lambda: src.fetch_world(cutoff, d / "world.csv"),
    }
    for name in (args.only.split(",") if args.only else steps):
        t0 = time.time()
        df = steps[name]()
        print(f"  {name}: {len(df)} строк, {df['series'].nunique()} рядов, до {df['date'].max().date()} "
              f"({time.time() - t0:.0f} c)", flush=True)


def cmd_alerts(cfg, args):
    """Сигналы для закупщика: что происходит сейчас и как такие сигналы срабатывали раньше."""
    from .alerts import calendar_note, compute_signals, current_alerts, evaluate

    long, panel = load_data(cfg, args.synthetic)
    hist = history_until(panel, cfg["origin"])
    T = cfg["target"]
    sig = compute_signals(hist, T, cfg["group_ids"])
    out = output_dir(cfg, args.synthetic)
    ev = evaluate(hist, T, sig)
    ev.to_csv(out / "alerts_history.csv", index=False)
    now = current_alerts(sig, hist[T].last_valid_index())
    (out / "submission").mkdir(exist_ok=True)
    now.to_csv(out / "submission" / "alerts_now.csv", index=False)
    pd.set_option("display.width", 200)
    cols = ["сигнал", "период", "эпизодов"] + [c for c in ev.columns if c.startswith("угадал за") and any(f" {k} " in c for k in (1, 4, 13))]
    print("Как сигналы срабатывали раньше (доля эпизодов, где цена пошла в сторону сигнала):")
    print(ev[cols].round(1).to_string(index=False))
    print("\nСигналы на дату отсечки:")
    print(now.round(2).to_string(index=False))
    cal = calendar_note(hist, T, pd.Timestamp(cfg["origin"]) + pd.Timedelta(weeks=1))
    print(f"\nКалендарь: неделя {cal['неделя']} — {cal['неделя месяца']}-я неделя месяца; в такие недели цена росла в "
          f"{cal['рост в такие недели, %']:.0f}% случаев и снижалась в {cal['снижение в такие недели, %']:.0f}% "
          f"(в среднем {cal['рост в среднем, %']:.0f}% и {cal['снижение в среднем, %']:.0f}%).")
    print(f"-> {out / 'alerts_history.csv'}\n-> {out / 'submission' / 'alerts_now.csv'}")


def cmd_scenario(cfg, args):
    """Сценарии «что если»: Китай, нефть, сырьё на неделе отсечки → прогноз модели сдачи."""
    from .scenario import default_scenarios, scenario_table

    long, panel = load_data(cfg, args.synthetic)
    model = cfg["forecast"]["model"]
    out = output_dir(cfg, args.synthetic)
    qpath = out / f"intervals_{model}.csv"
    qtable = pd.read_csv(qpath, index_col="h") if qpath.exists() else None
    rpath = out / "backtest_records.csv"
    records = pd.read_csv(rpath, parse_dates=["origin", "week_start"]) if rpath.exists() else None
    if args.china is not None or args.oil is not None or args.costs is not None:
        shocks = {k: v for k, v in (("china", args.china), ("oil", args.oil), ("costs", args.costs)) if v is not None}
        tab = scenario_table(panel, cfg, model, {"базовый": {}, "сценарий": shocks}, qtable, records).round(2).set_index("сценарий")
    else:
        tab = default_scenarios(panel, cfg, model, qtable, records)
        (out / "submission").mkdir(exist_ok=True)
        tab.to_csv(out / "submission" / "scenarios.csv")
    pd.set_option("display.width", 200)
    print(f"Модель {model}, отсечка {cfg['origin'].date()}: прогноз в % к последней цене")
    print(tab.to_string())


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # Git Bash / VS Code на Windows иначе получают cp1251
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="путь к config.yaml")
    common.add_argument("--synthetic", action="store_true", help="работать на синтетике (data/synthetic)")
    common.add_argument("--target", help="series_id цели (по умолчанию из конфига)")
    common.add_argument("--origin", help="дата отсечки YYYY-MM-DD (понедельник)")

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
    ff.add_argument("--first-year", type=int, default=2019)
    ff.add_argument("--last-year", type=int, default=2027)
    ra = sub.add_parser("run-all", parents=[common], help="всё с нуля: бэктест → ансамбли → прогноз → сдача")
    ra.add_argument("--models")
    ra.add_argument("--step", type=int)
    ra.add_argument("--first-origin")
    ra.add_argument("--model")
    sub.add_parser("alerts", parents=[common], help="сигналы для закупщика: сейчас и точность на истории")
    sc_ = sub.add_parser("scenario", parents=[common], help="что если: Китай / нефть / сырьё на неделе отсечки")
    sc_.add_argument("--china", type=float, help="изменение Китая за неделю, %%")
    sc_.add_argument("--oil", type=float, help="изменение нефти, %%")
    sc_.add_argument("--costs", type=float, help="изменение нафты и этилена, %%")
    fe = sub.add_parser("fetch-external", parents=[common], help="скачать внешние ряды (Sina, 100ppi, FRED, ЦБ) до отсечки")
    fe.add_argument("--only", help="futures,macro,spot,positions,news,extra,freight,steo,weather,world")

    args = p.parse_args(argv)
    cfg = load_config(args.config)
    if args.target:
        cfg["target"] = args.target
    if args.origin:
        cfg["origin"] = args.origin
    if str(cfg["origin"]).lower() != "auto":
        cfg["origin"] = snap_origin(cfg["origin"])

    handlers = {
        "demo-data": cmd_demo_data, "catalog": cmd_catalog, "backtest": cmd_backtest, "holdout": cmd_holdout,
        "forecast": cmd_forecast, "leadlag": cmd_leadlag, "fetch-futures": cmd_fetch_futures,
        "fetch-external": cmd_fetch_external, "run-all": cmd_run_all, "alerts": cmd_alerts, "scenario": cmd_scenario,
    }
    try:
        handlers[args.cmd](cfg, args)
    except FileNotFoundError as e:
        sys.exit(f"Ошибка: {e}")
