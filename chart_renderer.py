from __future__ import annotations
import matplotlib
matplotlib.use("Agg")  # Headless mode for GitHub Actions
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd
import smc_engine as eng


def render_market_chart(
    h4_raw: pd.DataFrame,
    h1_raw: pd.DataFrame,
    ltf_raw: pd.DataFrame,
    result: dict,
    bars_to_show: int = 70,
    out_file: str = "smc_chart.png",
) -> str:
    """Renders current XAU/USD candles with detected SMC/ICT levels and returns image path."""
    ltf = eng.prepare_df(ltf_raw)
    ltf_s = eng.detect_market_structure(ltf, eng.SWING_LEFT, eng.SWING_RIGHT)

    direction = result.get("direction") or ("BUY" if ltf_s["bias"] == "BULLISH" else "SELL")
    pools = eng.detect_liquidity_pools(ltf, ltf_s["highs"], ltf_s["lows"])
    sweep = result.get("liquidity_sweep") or eng.detect_liquidity_sweep(
        ltf, direction, pools, ltf_s["highs"], ltf_s["lows"], lookback_bars=18
    )
    cisd = result.get("cisd") or (
        eng.detect_cisd(ltf, direction, sweep["extreme_idx"]) if sweep else None
    )
    fvg, ifvg = eng.find_unmitigated_fvg_and_ifvg(ltf, direction, min_bar_idx=2, max_bars_back=30)
    fvg = result.get("fvg") or fvg
    ifvg = result.get("ifvg") or ifvg

    recent_brk = result.get("ltf_structure_event") or next(
        (e for e in reversed(ltf_s["internal_events"]) if e["direction"] == direction), None
    )
    ob = result.get("order_block") or (
        eng.find_order_block(ltf, direction, recent_brk["bar_idx"]) if recent_brk else None
    )

    start_idx = max(0, len(ltf) - bars_to_show)
    view = ltf.iloc[start_idx:].copy()
    last_x = len(view) - 1

    fig, ax = plt.subplots(figsize=(13, 7), facecolor="#0B0F14")
    ax.set_facecolor("#0B0F14")

    # 1. Candlesticks
    for idx, row in view.iterrows():
        x = idx - start_idx
        o, h, l, c = row["open"], row["high"], row["low"], row["close"]
        col = "#00E676" if c >= o else "#FF5252"
        ax.plot([x, x], [l, h], color=col, linewidth=1.0, zorder=2)
        body_lo, body_h = min(o, c), max(abs(c - o), 0.05)
        ax.add_patch(patches.Rectangle((x - 0.32, body_lo), 0.64, body_h, facecolor=col, edgecolor=col, zorder=3))

    # 2. Structure Breaks (BOS / CHoCH / MSS / iMSS)
    for ev in ltf_s["internal_events"]:
        if ev["bar_idx"] >= start_idx:
            x0 = max(0, ev["origin_idx"] - start_idx)
            x1 = ev["bar_idx"] - start_idx
            col = "#00E676" if ev["direction"] == "BUY" else "#FF5252"
            ls = "-" if ev["scope"] == "EXTERNAL" else "--"
            ax.plot([x0, x1], [ev["broken_level"], ev["broken_level"]], color=col, linestyle=ls, linewidth=1.3, zorder=4)
            ax.text((x0 + x1) / 2, ev["broken_level"], f" {ev['type']}", color=col, fontsize=8, fontweight="bold", va="bottom")

    # 3. Liquidity Pools (Asian H/L, PDH/PDL)
    for lbl, val, col in [
        ("Asian H", pools.get("asian_high"), "#26A69A"),
        ("Asian L", pools.get("asian_low"), "#EF5350"),
        ("PDH", pools.get("pdh"), "#FFD54F"),
        ("PDL", pools.get("pdl"), "#FFD54F"),
    ]:
        if val is not None:
            ax.axhline(val, color=col, linestyle=":", linewidth=1.0, alpha=0.8)
            ax.text(last_x + 0.4, val, f"{lbl} {val:.2f}", color=col, fontsize=7.5, va="center")

    # 4. Liquidity Sweep & CISD
    if sweep and sweep["sweep_idx"] >= start_idx:
        sx = sweep["sweep_idx"] - start_idx
        marker = "v" if direction == "SELL" else "^"
        ax.scatter([sx], [sweep["swept_extreme"]], color="#FFAB00", s=85, marker=marker, zorder=5)
        ax.text(sx, sweep["swept_extreme"], " SWEEP", color="#FFAB00", fontsize=8, fontweight="bold", va="top" if direction == "BUY" else "bottom")

    if cisd and cisd["bar_idx"] >= start_idx:
        cx0 = max(0, cisd["origin_idx"] - start_idx)
        cx1 = cisd["bar_idx"] - start_idx
        ax.plot([cx0, cx1], [cisd["level"], cisd["level"]], color="#40C4FF", linestyle="-.", linewidth=1.5, zorder=4)
        ax.text(cx1, cisd["level"], f" CISD {cisd['level']:.2f}", color="#40C4FF", fontsize=8, fontweight="bold", va="center")

    # 5. Unmitigated FVG / iFVG / Order Block
    for zone, col, tag in [(fvg, "#00E676", "FVG"), (ifvg, "#E040FB", "iFVG"), (ob, "#2979FF", "OB")]:
        if zone and zone.get("bar_idx", -1) >= start_idx:
            zx = zone["bar_idx"] - start_idx
            rect = patches.Rectangle(
                (zx, zone["low"]), last_x - zx + 2, zone["high"] - zone["low"],
                facecolor=col, alpha=0.18, edgecolor=col, linewidth=1.2, zorder=1
            )
            ax.add_patch(rect)
            mid = zone.get("ce") or zone.get("mean_threshold")
            ax.text(zx + 0.4, mid, f"{tag} {mid:.2f}", color=col, fontsize=8, fontweight="bold", va="center")

    # 6. Entry / SL / TP1 (when trade setup is valid)
    if result.get("setup_valid"):
        for lbl, px, col in [
            ("ENTRY", result["entry"], "#29B6F6"),
            ("SL", result["stop_loss"], "#FF5252"),
            ("TP1", result["tp1"], "#00E676"),
        ]:
            ax.axhline(px, color=col, linestyle="--", linewidth=1.4, zorder=4)
            ax.text(
                0.5, px, f"{lbl}: {px:.2f}", color=col, fontsize=8.5, fontweight="bold",
                bbox=dict(facecolor="#0B0F14", alpha=0.85, edgecolor="none", pad=1.5), va="center"
            )

    h4_b = (result.get("h4_bias") or {}).get("bias", "N/A")
    h1_b = (result.get("h1_bias") or {}).get("bias", "N/A")
    last_px = float(ltf["close"].iloc[-1])
    status = result.get("strategy_name") or result.get("killzone", "Scan")
    ax.set_title(
        f"XAU/USD {eng.ENTRY_TF} | {last_px:.2f} | 4H: {h4_b} · 1H: {h1_b} | {status}",
        color="#FFFFFF", fontsize=11, fontweight="bold", pad=12,
    )
    ax.set_xlim(-1, last_x + 6)
    ax.tick_params(colors="#90A4AE", labelsize=8)
    ax.grid(color="#1E2836", linestyle="--", linewidth=0.5, alpha=0.6)
    for spine in ax.spines.values():
        spine.set_color("#1E2836")

    plt.tight_layout()
    plt.savefig(out_file, dpi=140, facecolor="#0B0F14")
    plt.close(fig)
    return out_file
