from __future__ import annotations
import matplotlib
matplotlib.use("Agg")  # Headless mode for GitHub Actions
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import pandas as pd
import smc_engine as eng


def _bias_style(bias: str) -> tuple[str, str, str, str]:
    """Returns (label_text, text_color, bg_color, border_color) for HUD bias pills."""
    if bias == "BULLISH":
        return "▲ BULLISH", "#00E676", "#0A2218", "#165B3C"
    if bias == "BEARISH":
        return "▼ BEARISH", "#FF5252", "#241118", "#5E212B"
    return "● NEUTRAL", "#94A3B8", "#172030", "#334155"


def render_market_chart(
    h4_raw: pd.DataFrame,
    h1_raw: pd.DataFrame,
    ltf_raw: pd.DataFrame,
    result: dict,
    bars_to_show: int = 100,
    out_file: str = "smc_chart.png",
) -> str:
    """Renders a studio-grade 240 DPI lossless PNG chart (100 candles) with smart label separation."""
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
    view = ltf.iloc[start_idx:].reset_index(drop=True)
    n = len(view)
    last_x = n - 1
    last_px = float(view["close"].iloc[-1])

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(18, 10.2), facecolor="#0A0E14")
    gs = GridSpec(3, 1, height_ratios=[0.64, 8.82, 0.40], hspace=0.04, figure=fig)
    fig.subplots_adjust(left=0.025, right=0.895, top=0.975, bottom=0.032)

    ax_hdr = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])
    ax_ftr = fig.add_subplot(gs[2])

    # ── 1. Top Institutional HUD Banner ──
    ax_hdr.set_facecolor("#0A0E14")
    ax_hdr.set_xlim(0, 1)
    ax_hdr.set_ylim(0, 1)
    ax_hdr.axis("off")
    ax_hdr.add_patch(patches.FancyBboxPatch(
        (0.0, 0.04), 1.0, 0.92,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor="#111722", edgecolor="#1E293B", linewidth=1.2, clip_on=False,
    ))

    h4_b = (result.get("h4_bias") or {}).get("bias", "NEUTRAL")
    h1_b = (result.get("h1_bias") or {}).get("bias", "NEUTRAL")
    h4_txt, h4_col, h4_bg, h4_bd = _bias_style(h4_b)
    h1_txt, h1_col, h1_bg, h1_bd = _bias_style(h1_b)

    raw_kz = result.get("killzone", "Scan")
    kz_label = "NEW YORK" if raw_kz == "NewYork" else str(raw_kz).upper()
    setup_valid = bool(result.get("setup_valid"))
    status_txt = (result.get("strategy_name") or "TRADE SIGNAL").upper() if setup_valid else "WAITING FOR CONFLUENCE"
    status_col = "#00E676" if setup_valid else "#FBBF24"
    status_bg = "#0A2218" if setup_valid else "#241D0E"
    status_bd = "#165B3C" if setup_valid else "#6B4E16"

    ax_hdr.text(0.015, 0.52, "XAU/USD", color="#F8FAFC", fontsize=16, fontweight="bold", va="center")
    ax_hdr.text(0.102, 0.52, f"{eng.ENTRY_TF.upper()}  ·  {n} CANDLES", color="#94A3B8", fontsize=10.8, fontweight="bold", va="center")
    ax_hdr.text(
        0.265, 0.52, f"PRICE  {last_px:.2f}", color="#38BDF8", fontsize=11.8, fontweight="bold",
        family="DejaVu Sans Mono", va="center",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#0B192C", edgecolor="#1E3A5F", linewidth=1.0),
    )
    ax_hdr.text(
        0.415, 0.52, f"4H  {h4_txt}", color=h4_col, fontsize=10.5, fontweight="bold", va="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=h4_bg, edgecolor=h4_bd, linewidth=1.0),
    )
    ax_hdr.text(
        0.535, 0.52, f"1H  {h1_txt}", color=h1_col, fontsize=10.5, fontweight="bold", va="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=h1_bg, edgecolor=h1_bd, linewidth=1.0),
    )
    ax_hdr.text(
        0.655, 0.52, f"SESSION  {kz_label}", color="#E2E8F0", fontsize=10.5, fontweight="bold", va="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#172030", edgecolor="#334155", linewidth=1.0),
    )
    ax_hdr.text(
        0.985, 0.52, status_txt, color=status_col, fontsize=10.8, fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=status_bg, edgecolor=status_bd, linewidth=1.0),
    )

    # ── 2. Main Candlestick Panel ──
    ax.set_facecolor("#0B1018")
    all_y = [float(view["low"].min()), float(view["high"].max())]
    for key in ("asian_high", "asian_low", "pdh", "pdl"):
        if pools.get(key) is not None:
            all_y.append(float(pools[key]))
    if setup_valid:
        for key in ("entry", "stop_loss", "tp1"):
            if result.get(key) is not None:
                all_y.append(float(result[key]))

    y_lo_raw, y_hi_raw = min(all_y), max(all_y)
    y_span = max(y_hi_raw - y_lo_raw, 5.0)
    y_pad = y_span * 0.085
    ax.set_ylim(y_lo_raw - y_pad, y_hi_raw + y_pad)
    ax.set_xlim(-1.5, last_x + 11.5)
    ax.grid(color="#182232", linestyle="--", linewidth=0.65, alpha=0.85, zorder=0)

    # Candlesticks
    for x in range(n):
        o = float(view["open"].iloc[x])
        h = float(view["high"].iloc[x])
        l = float(view["low"].iloc[x])
        c = float(view["close"].iloc[x])
        is_bull = c >= o
        body_col = "#00E676" if is_bull else "#FF4D5E"
        wick_col = "#34D399" if is_bull else "#FB7185"
        ax.plot([x, x], [l, h], color=wick_col, linewidth=1.15, solid_capstyle="round", zorder=2)
        body_lo = min(o, c)
        body_h = max(abs(c - o), y_span * 0.002)
        ax.add_patch(patches.Rectangle(
            (x - 0.34, body_lo), 0.68, body_h,
            facecolor=body_col, edgecolor=body_col, linewidth=0.5, zorder=3,
        ))

    # Smart 2D Collision-Avoidance Engine for Chart Pill Badges
    placed_boxes: list[tuple[float, float, float, float]] = []

    def place_badge(
        x: float,
        y: float,
        text: str,
        color: str,
        bg: str = "#0D131E",
        fontsize: float = 8.8,
        ha: str = "center",
        va: str = "center",
        half_w: float = 4.0,
        half_h_frac: float = 0.024,
        prefer_dir: int = 1,
        zorder: int = 8,
    ) -> float:
        half_h = y_span * half_h_frac
        tx, ty = float(x), float(y)
        for attempt in range(14):
            if attempt == 0:
                cand_y = ty
            else:
                step = ((attempt + 1) // 2) * (half_h * 2.15)
                sign = prefer_dir if (attempt % 2 == 1) else -prefer_dir
                cand_y = ty + sign * step
            cx = tx + (half_w if ha == "left" else -half_w if ha == "right" else 0.0)
            clash = False
            for bx, by, bw, bh in placed_boxes:
                if abs(cx - bx) < (half_w + bw) and abs(cand_y - by) < (half_h + bh):
                    clash = True
                    break
            if not clash:
                ty = cand_y
                placed_boxes.append((cx, ty, half_w, half_h))
                break
        if abs(ty - y) > half_h * 0.9:
            ax.plot([x, tx], [y, ty], color=color, linewidth=0.85, alpha=0.65, linestyle=":", zorder=zorder - 1)
        ax.text(
            tx, ty, text, color=color, fontsize=fontsize, fontweight="bold",
            family="DejaVu Sans Mono", ha=ha, va=va, zorder=zorder,
            bbox=dict(boxstyle="round,pad=0.28", facecolor=bg, edgecolor=color, linewidth=0.95, alpha=0.95),
        )
        return ty

    # ── 3. Unmitigated FVG / iFVG / Order Block Zones ──
    for zone, col, bg_hex, tag in [
        (fvg, "#00E676", "#0A2218", "FVG"),
        (ifvg, "#E040FB", "#220D29", "iFVG"),
        (ob, "#3B82F6", "#0D1C33", "OB"),
    ]:
        if zone and zone.get("bar_idx", -1) >= start_idx:
            zx = zone["bar_idx"] - start_idx
            rect = patches.Rectangle(
                (zx, zone["low"]), last_x - zx + 2.5, zone["high"] - zone["low"],
                facecolor=col, alpha=0.14, edgecolor=col, linewidth=1.25, zorder=1,
            )
            ax.add_patch(rect)
            mid = zone.get("ce") or zone.get("mean_threshold")
            ax.plot([zx, last_x + 2.5], [mid, mid], color=col, linestyle=":", linewidth=0.9, alpha=0.65, zorder=2)
            place_badge(
                last_x + 3.0, mid, f"{tag} {mid:.2f}", col, bg=bg_hex,
                fontsize=8.5, ha="left", half_w=4.2, prefer_dir=1, zorder=7,
            )

    # ── 4. Structure Breaks (External BOS/MSS/CHoCH & Internal iMSS/iCHoCH) ──
    for ev in ltf_s["internal_events"]:
        if ev["bar_idx"] >= start_idx:
            x0 = max(0, ev["origin_idx"] - start_idx)
            x1 = ev["bar_idx"] - start_idx
            is_buy = ev["direction"] == "BUY"
            col = "#00E676" if is_buy else "#FF5252"
            bg = "#0A2017" if is_buy else "#231016"
            ls = "-" if ev["scope"] == "EXTERNAL" else "--"
            lw = 1.65 if ev["scope"] == "EXTERNAL" else 1.25
            ax.plot([x0, x1], [ev["broken_level"], ev["broken_level"]], color=col, linestyle=ls, linewidth=lw, zorder=4)
            pref = 1 if is_buy else -1
            place_badge(
                (x0 + x1) / 2.0, ev["broken_level"] + y_span * 0.024 * pref,
                ev["type"], col, bg=bg, fontsize=8.4, ha="center", half_w=2.8, prefer_dir=pref, zorder=8,
            )

    # ── 5. CISD & Liquidity Sweep ──
    if cisd and cisd["bar_idx"] >= start_idx:
        cx0 = max(0, cisd["origin_idx"] - start_idx)
        cx1 = cisd["bar_idx"] - start_idx
        ax.plot([cx0, cx1 + 2.0], [cisd["level"], cisd["level"]], color="#38BDF8", linestyle="-.", linewidth=1.8, zorder=5)
        place_badge(
            cx1 + 2.3, cisd["level"], f"CISD {cisd['level']:.2f}", "#38BDF8", bg="#0B1E30",
            fontsize=8.5, ha="left", half_w=4.8, prefer_dir=1, zorder=9,
        )

    if sweep and sweep["sweep_idx"] >= start_idx:
        sx = sweep["sweep_idx"] - start_idx
        sy = sweep["swept_extreme"]
        is_sell = direction == "SELL"
        marker = "v" if is_sell else "^"
        pref = 1 if is_sell else -1
        ax.scatter([sx], [sy], color="#FBBF24", s=135, marker=marker, edgecolors="#0A0E14", linewidths=1.0, zorder=6)
        place_badge(
            sx, sy + y_span * 0.048 * pref, f"SWEEP · {sweep['pool']}", "#FBBF24", bg="#241C0A",
            fontsize=8.5, ha="center", half_w=7.8, prefer_dir=pref, zorder=9,
        )

    # ── 6. Right-Margin TradingView-Style Price Tags (Zero Overlap) ──
    right_tags: list[tuple[str, float, str, str, str, bool]] = []
    for lbl, key, col, bg in [
        ("PDH", "pdh", "#FACC15", "#24200A"),
        ("PDL", "pdl", "#FACC15", "#24200A"),
        ("ASIAN H", "asian_high", "#2DD4BF", "#0A2220"),
        ("ASIAN L", "asian_low", "#FB7185", "#241016"),
    ]:
        if pools.get(key) is not None:
            right_tags.append((lbl, float(pools[key]), col, bg, ":", False))

    right_tags.append(("LAST", last_px, "#38BDF8", "#38BDF8", "-", True))

    if setup_valid:
        for lbl, key, col, bg in [
            ("ENTRY", "entry", "#38BDF8", "#0B1E30"),
            ("SL", "stop_loss", "#FF5252", "#241016"),
            ("TP1", "tp1", "#00E676", "#0A2218"),
        ]:
            if result.get(key) is not None:
                right_tags.append((lbl, float(result[key]), col, bg, "--", False))

    right_tags.sort(key=lambda t: t[1])
    min_gap_y = y_span * 0.044
    adj_ys: list[float] = []
    for _, val, _, _, _, _ in right_tags:
        cy = val
        if adj_ys and (cy - adj_ys[-1]) < min_gap_y:
            cy = adj_ys[-1] + min_gap_y
        adj_ys.append(cy)

    trans = ax.get_yaxis_transform()
    for (lbl, val, col, bg, ls, solid_fill), ty in zip(right_tags, adj_ys):
        lw = 1.45 if lbl in ("ENTRY", "SL", "TP1") else (0.95 if lbl == "LAST" else 1.15)
        alpha = 0.90 if lbl in ("ENTRY", "SL", "TP1") else (0.50 if lbl == "LAST" else 0.78)
        ax.axhline(val, color=col, linestyle=ls, linewidth=lw, alpha=alpha, zorder=4 if lbl in ("ENTRY", "SL", "TP1") else 1)
        ax.text(
            1.008, ty, f" {lbl}  {val:.2f} ",
            transform=trans,
            color="#0A0E14" if solid_fill else col,
            fontsize=8.8, fontweight="bold", family="DejaVu Sans Mono",
            ha="left", va="center", clip_on=False, zorder=10,
            bbox=dict(boxstyle="round,pad=0.28", facecolor=bg, edgecolor=col, linewidth=1.0),
        )

    # ── 7. Axes & Crisp Footer Legend ──
    step = max(1, n // 10)
    ticks = list(range(0, n, step))
    ax.set_xticks(ticks)
    ax.set_xticklabels(
        [view["datetime"].iloc[t].strftime("%d %b  %H:%M") for t in ticks],
        color="#94A3B8", fontsize=9.0, fontweight="bold",
    )
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", colors="#64748B", labelsize=8.5, length=3, width=0.8, pad=4)
    ax.tick_params(axis="x", colors="#64748B", length=4, width=0.8, pad=6)
    for spine in ax.spines.values():
        spine.set_color("#1E293B")
        spine.set_linewidth(1.1)

    ax_ftr.set_facecolor("#0A0E14")
    ax_ftr.axis("off")
    legend_text = (
        "━━  External BOS / MSS      "
        "╌╌  Internal iMSS / iCHoCH      "
        "■  OB / FVG / iFVG Zones      "
        "─·─  CISD      "
        "▲/▼  Liquidity Sweep      "
        "···  Asian / PDH / PDL"
    )
    ax_ftr.text(
        0.5, 0.45, legend_text, color="#94A3B8", fontsize=9.8, fontweight="bold",
        ha="center", va="center",
    )

    plt.savefig(out_file, format="png", dpi=240, facecolor="#0A0E14")
    plt.close(fig)
    return out_file


def render_bro_chart(
    h1_raw: pd.DataFrame,
    ltf_raw: pd.DataFrame,
    bro_result: dict,
    bars_to_show: int = 100,
    out_file: str = "bro_chart.png",
) -> str:
    """Renders a 240 DPI lossless PNG chart for BRO Strategy (1H levels overlaid on 15M candles)."""
    ltf = eng.prepare_df(ltf_raw)
    levels = bro_result.get("levels_1h") or {}
    events = bro_result.get("events") or []

    start_idx = max(0, len(ltf) - bars_to_show)
    view = ltf.iloc[start_idx:].reset_index(drop=True)
    n = len(view)
    last_x = n - 1
    last_px = float(view["close"].iloc[-1])

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(18, 10.2), facecolor="#0A0E14")
    gs = GridSpec(3, 1, height_ratios=[0.64, 8.82, 0.40], hspace=0.04, figure=fig)
    fig.subplots_adjust(left=0.025, right=0.895, top=0.975, bottom=0.032)

    ax_hdr = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])
    ax_ftr = fig.add_subplot(gs[2])

    # ── 1. Header HUD ──
    ax_hdr.set_facecolor("#0A0E14")
    ax_hdr.set_xlim(0, 1)
    ax_hdr.set_ylim(0, 1)
    ax_hdr.axis("off")
    ax_hdr.add_patch(patches.FancyBboxPatch(
        (0.0, 0.04), 1.0, 0.92,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor="#111722", edgecolor="#1E293B", linewidth=1.2, clip_on=False,
    ))

    bias_txt = bro_result.get("bias", "● NEUTRAL")
    if "BULLISH" in bias_txt:
        b_col, b_bg, b_bd = "#00E676", "#0A2218", "#165B3C"
    elif "BEARISH" in bias_txt:
        b_col, b_bg, b_bd = "#FF5252", "#241118", "#5E212B"
    else:
        b_col, b_bg, b_bd = "#FBBF24", "#241D0E", "#6B4E16"

    status_txt = f"EVENT CONFIRMED  ({len(events)})" if events else "WATCHING 1H LEVELS"
    ax_hdr.text(0.015, 0.52, "XAU/USD", color="#F8FAFC", fontsize=16, fontweight="bold", va="center")
    ax_hdr.text(0.102, 0.52, "BRO STRATEGY  ·  1H → 15M", color="#94A3B8", fontsize=10.8, fontweight="bold", va="center")
    ax_hdr.text(
        0.335, 0.52, f"PRICE  {last_px:.2f}", color="#38BDF8", fontsize=11.8, fontweight="bold",
        family="DejaVu Sans Mono", va="center",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#0B192C", edgecolor="#1E3A5F", linewidth=1.0),
    )
    ax_hdr.text(
        0.49, 0.52, bias_txt, color=b_col, fontsize=10.5, fontweight="bold", va="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=b_bg, edgecolor=b_bd, linewidth=1.0),
    )
    ax_hdr.text(
        0.985, 0.52, status_txt, color=b_col, fontsize=10.8, fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=b_bg, edgecolor=b_bd, linewidth=1.0),
    )

    # ── 2. Main Candlestick Panel ──
    ax.set_facecolor("#0B1018")
    all_y = [float(view["low"].min()), float(view["high"].max())]
    for key in ("pdh", "pdl"):
        if levels.get(key) is not None:
            all_y.append(float(levels[key]))
    for lv in (levels.get("bsl") or []) + (levels.get("ssl") or []):
        all_y.append(float(lv["price"]))
    for ob in levels.get("swing_obs") or []:
        all_y.extend([float(ob["bar_low"]), float(ob["bar_high"])])
    for z in (levels.get("bull_fvgs") or []) + (levels.get("bear_fvgs") or []):
        all_y.extend([float(z["btm"]), float(z["top"])])

    y_lo_raw, y_hi_raw = min(all_y), max(all_y)
    y_span = max(y_hi_raw - y_lo_raw, 5.0)
    y_pad = y_span * 0.085
    ax.set_ylim(y_lo_raw - y_pad, y_hi_raw + y_pad)
    ax.set_xlim(-1.5, last_x + 11.5)
    ax.grid(color="#182232", linestyle="--", linewidth=0.65, alpha=0.85, zorder=0)

    # Candlesticks (15M)
    for x in range(n):
        o = float(view["open"].iloc[x])
        h = float(view["high"].iloc[x])
        l = float(view["low"].iloc[x])
        c = float(view["close"].iloc[x])
        is_bull = c >= o
        body_col = "#00E676" if is_bull else "#FF4D5E"
        wick_col = "#34D399" if is_bull else "#FB7185"
        ax.plot([x, x], [l, h], color=wick_col, linewidth=1.15, solid_capstyle="round", zorder=2)
        body_lo = min(o, c)
        body_h = max(abs(c - o), y_span * 0.002)
        ax.add_patch(patches.Rectangle(
            (x - 0.34, body_lo), 0.68, body_h,
            facecolor=body_col, edgecolor=body_col, linewidth=0.5, zorder=3,
        ))

    # 1H Swing OB Boxes
    for ob in levels.get("swing_obs") or []:
        is_bear = ob["bias"] == "BEARISH"
        col = "#b22833" if is_bear else "#1848cc"
        edge = "#FCA5A5" if is_bear else "#93C5FD"
        tag = "1H OB-" if is_bear else "1H OB+"
        rect = patches.Rectangle(
            (0, ob["bar_low"]), last_x + 2.5, ob["bar_high"] - ob["bar_low"],
            facecolor=col, alpha=0.22, edgecolor=edge, linewidth=1.1, zorder=1,
        )
        ax.add_patch(rect)
        mid = (ob["bar_high"] + ob["bar_low"]) / 2.0
        ax.text(
            last_x + 2.8, mid, f"{tag}", color=edge, fontsize=8.0, fontweight="bold",
            family="DejaVu Sans Mono", va="center", ha="left", zorder=7,
        )

    # 1H Swing FVG Boxes
    for z in (levels.get("bull_fvgs") or []) + (levels.get("bear_fvgs") or []):
        is_bull = z["bias"] == "BULLISH"
        col = "#089981" if is_bull else "#F23645"
        edge = "#6EE7B7" if is_bull else "#FCA5A5"
        tag = "1H FVG+" if is_bull else "1H FVG-"
        rect = patches.Rectangle(
            (0, z["btm"]), last_x + 2.5, z["top"] - z["btm"],
            facecolor=col, alpha=0.18, edgecolor=edge, linewidth=1.0, zorder=1,
        )
        ax.add_patch(rect)
        mid = (z["top"] + z["btm"]) / 2.0
        ax.text(
            last_x + 2.8, mid, f"{tag}", color=edge, fontsize=8.0, fontweight="bold",
            family="DejaVu Sans Mono", va="center", ha="left", zorder=7,
        )

    # Right-Margin Price Tags (PDH/PDL, BSL/SSL, LAST)
    right_tags: list[tuple[str, float, str, str, str, bool]] = []
    if levels.get("pdh") is not None:
        right_tags.append(("PDH", float(levels["pdh"]), "#FACC15", "#24200A", ":", False))
    if levels.get("pdl") is not None:
        right_tags.append(("PDL", float(levels["pdl"]), "#FACC15", "#24200A", ":", False))
    for lv in levels.get("bsl") or []:
        right_tags.append(("1H BSL", float(lv["price"]), "#fa451c", "#26120D", "--", False))
    for lv in levels.get("ssl") or []:
        right_tags.append(("1H SSL", float(lv["price"]), "#1ce4fa", "#0B2026", "--", False))
    right_tags.append(("LAST", last_px, "#38BDF8", "#38BDF8", "-", True))

    right_tags.sort(key=lambda t: t[1])
    min_gap_y = y_span * 0.044
    adj_ys: list[float] = []
    for _, val, _, _, _, _ in right_tags:
        cy = val
        if adj_ys and (cy - adj_ys[-1]) < min_gap_y:
            cy = adj_ys[-1] + min_gap_y
        adj_ys.append(cy)

    trans = ax.get_yaxis_transform()
    for (lbl, val, col, bg, ls, solid_fill), ty in zip(right_tags, adj_ys):
        lw = 0.95 if lbl == "LAST" else 1.25
        alpha = 0.55 if lbl == "LAST" else 0.85
        ax.axhline(val, color=col, linestyle=ls, linewidth=lw, alpha=alpha, zorder=2)
        ax.text(
            1.008, ty, f" {lbl}  {val:.2f} ",
            transform=trans,
            color="#0A0E14" if solid_fill else col,
            fontsize=8.6, fontweight="bold", family="DejaVu Sans Mono",
            ha="left", va="center", clip_on=False, zorder=10,
            bbox=dict(boxstyle="round,pad=0.26", facecolor=bg, edgecolor=col, linewidth=1.0),
        )

    # Highlight triggered 15M candle
    if events:
        ev_high = float(view["high"].iloc[-1])
        ev_low = float(view["low"].iloc[-1])
        is_bull_ev = "BULLISH" in bias_txt
        marker_y = ev_low - y_span * 0.03 if is_bull_ev else ev_high + y_span * 0.03
        marker_shape = "^" if is_bull_ev else "v"
        ax.scatter([last_x], [marker_y], color=b_col, s=160, marker=marker_shape, edgecolors="#0A0E14", linewidths=1.0, zorder=8)
        ev_summary = "\n".join(f"{e['label']} ({e['price']:.2f})" for e in events[:4])
        va_align = "top" if is_bull_ev else "bottom"
        text_y = marker_y - y_span * 0.025 if is_bull_ev else marker_y + y_span * 0.025
        ax.text(
            last_x, text_y, ev_summary, color=b_col, fontsize=8.4, fontweight="bold",
            family="DejaVu Sans Mono", ha="right", va=va_align, zorder=10,
            bbox=dict(boxstyle="round,pad=0.30", facecolor=b_bg, edgecolor=b_col, linewidth=1.0, alpha=0.95),
        )

    # ── 3. Axes & Footer ──
    step = max(1, n // 10)
    ticks = list(range(0, n, step))
    ax.set_xticks(ticks)
    ax.set_xticklabels(
        [view["datetime"].iloc[t].strftime("%d %b  %H:%M") for t in ticks],
        color="#94A3B8", fontsize=9.0, fontweight="bold",
    )
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", colors="#64748B", labelsize=8.5, length=3, width=0.8, pad=4)
    ax.tick_params(axis="x", colors="#64748B", length=4, width=0.8, pad=6)
    for spine in ax.spines.values():
        spine.set_color("#1E293B")
        spine.set_linewidth(1.1)

    ax_ftr.set_facecolor("#0A0E14")
    ax_ftr.axis("off")
    legend_text = (
        "···  PDH / PDL (Gold)      "
        "╌╌  1H BSL (Orange) / 1H SSL (Cyan)      "
        "■  1H Swing OB+ / OB-      "
        "■  1H Swing FVG+ / FVG-      "
        "▲/▼  15M Close or Sweep Trigger"
    )
    ax_ftr.text(
        0.5, 0.45, legend_text, color="#94A3B8", fontsize=9.6, fontweight="bold",
        ha="center", va="center",
    )

    plt.savefig(out_file, format="png", dpi=240, facecolor="#0A0E14")
    plt.close(fig)
    return out_file
