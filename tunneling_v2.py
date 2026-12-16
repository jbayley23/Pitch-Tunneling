"""
Pitch tunneling, version 2.

Run (after:  pip install pybaseball pandas numpy):
    python tunneling_v2.py --start 2026-03-26 --end 2026-09-28 --out season

Test the code without internet (synthetic data, checks the code only, no results):
    python tunneling_v2.py --selftest

Re-run the analysis from a saved pairs file without downloading again:
    python tunneling_v2.py --from-pairs season_pairs.csv --out season

Files written:
    <out>_pairs.csv       one row per consecutive pitch pair (different pitch types)
    <out>_pitchers.csv    leaderboard: TS+ and TS+ (release-neutral), plus outcomes
    <out>_validation.csv  the validation table that is also printed to the screen

Scores
------
TS+            100 = league average for the same pitch combinations (fastball->slider etc).
               > 100 means plate separation is large relative to the tunnel gap.
TS+ (release)  Same, but also removes the part explained by how far apart the two pitches
               were released. Use this to separate "tunneling" from "consistent release".
"""
import argparse
import numpy as np
import pandas as pd

Y0 = 50.0            # ft, where Statcast velocity/acceleration are defined
Y_PLATE = 17 / 12    # ft, front of the plate
Y_TUNNEL = 23.8      # ft from the plate (Baseball Prospectus convention)
MIN_TUNNEL_IN = 0.5  # inches, floor so the ratio cannot explode

TRAJ = ["vx0", "vy0", "vz0", "ax", "ay", "az", "plate_x", "plate_z"]
WHIFFS = {"swinging_strike", "swinging_strike_blocked", "missed_bunt"}
SWINGS = WHIFFS | {"foul", "foul_tip", "hit_into_play", "foul_bunt", "bunt_foul_tip"}


# ----------------------------------------------------------------- trajectories
def time_to_y(vy0, ay, y_target):
    a, b, c = 0.5 * ay, vy0, Y0 - y_target
    disc = np.sqrt(np.maximum(b * b - 4 * a * c, 0))
    t1, t2 = (-b - disc) / (2 * a), (-b + disc) / (2 * a)
    return np.where(t1 > 0, t1, t2)


def add_trajectory(df):
    """Anchor each path to the measured plate location, integrate back to y=50 ft."""
    df = df.copy()
    t_pl = time_to_y(df.vy0.values, df.ay.values, Y_PLATE)
    t_tn = time_to_y(df.vy0.values, df.ay.values, Y_TUNNEL)
    df["x0"] = df.plate_x - df.vx0 * t_pl - 0.5 * df.ax * t_pl**2
    df["z0"] = df.plate_z - df.vz0 * t_pl - 0.5 * df.az * t_pl**2
    df["x_tn"] = df.x0 + df.vx0 * t_tn + 0.5 * df.ax * t_tn**2
    df["z_tn"] = df.z0 + df.vz0 * t_tn + 0.5 * df.az * t_tn**2
    return df


# ------------------------------------------------------------------------ pairs
def build_pairs(raw):
    need = TRAJ + ["pitch_type", "at_bat_number", "pitch_number", "release_speed",
                   "balls", "strikes", "zone"]
    df = raw.copy()
    for c in TRAJ + ["at_bat_number", "pitch_number", "release_speed", "balls", "strikes",
                     "zone", "delta_run_exp", "game_pk", "pitcher"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")   # real data sometimes stores numbers as text
    df = df.dropna(subset=need).copy()
    df = add_trajectory(df).sort_values(["game_pk", "at_bat_number", "pitch_number"])
    g = df.groupby(["game_pk", "at_bat_number"])
    prev = g[["pitch_type", "pitch_number", "x0", "z0", "x_tn", "z_tn",
              "plate_x", "plate_z", "release_speed"]].shift(1)
    out = df.assign(
        prev_type=prev.pitch_type,
        gap=df.pitch_number - prev.pitch_number,
        rel_sep=np.hypot(df.x0 - prev.x0, df.z0 - prev.z0) * 12,
        tunnel_sep=np.hypot(df.x_tn - prev.x_tn, df.z_tn - prev.z_tn) * 12,
        plate_sep=np.hypot(df.plate_x - prev.plate_x, df.plate_z - prev.plate_z) * 12,
        speed_diff=df.release_speed - prev.release_speed,
    )
    out = out[(out.gap == 1) & out.prev_type.notna() & (out.prev_type != out.pitch_type)].copy()
    out["ratio"] = out.plate_sep / out.tunnel_sep.clip(lower=MIN_TUNNEL_IN)
    out["combo"] = out.prev_type + "->" + out.pitch_type
    keep = ["game_date", "game_pk", "at_bat_number", "pitch_number", "pitcher",
            "player_name", "p_throws", "stand", "balls", "strikes", "prev_type",
            "pitch_type", "combo", "release_speed", "speed_diff", "plate_x", "plate_z",
            "zone", "rel_sep", "tunnel_sep", "plate_sep", "ratio", "description",
            "events", "delta_run_exp"]
    return out[[c for c in keep if c in out.columns]].reset_index(drop=True)


# ------------------------------------------------------------- shared prep
def prep(pairs):
    d = pairs[~pairs.description.isin(["hit_by_pitch", "pitchout"])].copy()
    for c in ["tunnel_sep", "plate_sep", "rel_sep", "plate_x", "plate_z", "release_speed",
              "speed_diff", "zone", "balls", "strikes", "delta_run_exp"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["tunnel_sep", "plate_sep", "rel_sep", "plate_x", "plate_z",
                         "release_speed", "speed_diff", "zone", "balls", "strikes",
                         "delta_run_exp"]).copy()
    d["lt"] = np.log(d.tunnel_sep.clip(lower=MIN_TUNNEL_IN))
    d["lp"] = np.log(d.plate_sep.clip(lower=MIN_TUNNEL_IN))
    d["lr"] = np.log(d.rel_sep.clip(lower=MIN_TUNNEL_IN))
    for c in ["lt", "lp", "lr"]:
        d["a_" + c] = d[c] - d.groupby("combo")[c].transform("mean")
    d["a_ratio"] = d.a_lp - d.a_lt
    d["swing"] = d.description.isin(SWINGS).astype(float)
    d["whiff"] = d.description.isin(WHIFFS).astype(float)
    d["in_zone"] = (d.zone <= 9).astype(float)
    return d


def residual_ratio_release_neutral(d):
    """Within-combo residual of log(plate/tunnel) after removing release separation."""
    y, x = d.a_ratio.values, d.a_lr.values
    slope = (x * y).sum() / (x * x).sum()
    return y - slope * x, slope


# ------------------------------------------------------------ pitcher leaderboard
def pitcher_board(pairs, min_pairs):
    d = prep(pairs)
    cm = d.groupby("combo")[["plate_sep", "tunnel_sep"]].mean()
    d["exp_plate"] = d.combo.map(cm.plate_sep)
    d["exp_tun"] = d.combo.map(cm.tunnel_sep)
    cw = d[d.swing == 1].groupby("combo").whiff.mean()
    d["whiff_x"] = np.where(d.swing == 1, d.whiff - d.combo.map(cw), np.nan)
    cr = d.groupby("combo").delta_run_exp.mean()
    d["rv_x"] = d.delta_run_exp - d.combo.map(cr)
    d["chase_x"] = np.nan
    oz = (d.in_zone == 0)
    cc = d[oz].groupby("combo").swing.mean()
    d.loc[oz, "chase_x"] = d.loc[oz, "swing"] - d.loc[oz, "combo"].map(cc)
    g = d.groupby(["pitcher", "player_name"])
    b = g.agg(pairs=("ratio", "size"), games=("game_pk", "nunique"),
              plate=("plate_sep", "sum"), tun=("tunnel_sep", "sum"),
              eplate=("exp_plate", "sum"), etun=("exp_tun", "sum"),
              rel_sep=("rel_sep", "mean"),
              whiff_x=("whiff_x", "mean"), chase_x=("chase_x", "mean"),
              rv_x=("rv_x", "mean")).reset_index()
    b["TS_plus"] = 100 * (b.plate / b.tun) / (b.eplate / b.etun)
    b["pairs_per_game"] = b.pairs / b.games
    b = b[b.pairs >= min_pairs].drop(columns=["plate", "tun", "eplate", "etun"]).copy()
    # Release-neutral score: fit the relationship BETWEEN pitchers (log TS+ vs log average
    # release separation, weighted by pairs) and remove it. Fitting at the pair level
    # over-corrects, because tracking noise makes release and tunnel separation move together.
    y = np.log(b.TS_plus.values / 100)
    x = np.log(b.rel_sep.clip(lower=0.1).values)
    w = b.pairs.values.astype(float)
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    slope = (w * (x - xm) * (y - ym)).sum() / (w * (x - xm) ** 2).sum()
    b["TS_plus_release"] = 100 * np.exp(y - slope * (x - xm))
    return b.sort_values("TS_plus", ascending=False).reset_index(drop=True), slope


# ---------------------------------------------------------------- validation
def ols_cluster(y, X, cl):
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ (X.T @ y)
    e = y - X @ b
    S = pd.DataFrame(X * e[:, None]).groupby(cl).sum().values
    G = S.shape[0]
    V = XtXi @ (S.T @ S) @ XtXi * G / max(G - 1, 1)
    return b, np.sqrt(np.clip(np.diag(V), 0, None))


def controls(d):
    sgn = np.where(d.stand == "R", 1.0, -1.0)
    px, pz = d.plate_x.values * sgn, d.plate_z.values
    C = {"px": px, "pz": pz, "px2": px**2, "pz2": pz**2, "pxpz": px * pz,
         "px3": px**3, "pz3": pz**3, "px2pz": px**2 * pz, "pxpz2": px * pz**2,
         "speed": d.release_speed.values, "speed_diff": d.speed_diff.values,
         "platoon": (d.p_throws == d.stand).astype(float).values}
    for b in range(4):
        for s in range(3):
            if (b, s) != (0, 0):
                C[f"c{b}{s}"] = ((d.balls == b) & (d.strikes == s)).astype(float).values
    return pd.DataFrame(C, index=d.index)


def validate(pairs):
    d = prep(pairs)
    C = controls(d)
    # remove combo means (fixed effects) from everything, then regress
    def dm(a, key):
        a = pd.DataFrame(a) if not isinstance(a, pd.DataFrame) else a
        return a - a.groupby(key).transform("mean")
    Cd = dm(C, d.combo.values)
    Cd = (Cd - Cd.mean()) / Cd.std().replace(0, 1)
    rows = []
    specs = [  # (label, outcome column, row mask)
        ("whiff per swing", "whiff", d.swing == 1),
        ("chase (swing at pitches out of zone)", "swing", d.in_zone == 0),
        ("swing at pitches in zone", "swing", d.in_zone == 1),
        ("run value to batter (lower = better for pitcher)", "delta_run_exp", d.swing >= 0),
    ]
    for label, ycol, m in specs:
        m = m.values
        sub = d[m]
        for feats in (["a_lt", "a_lp"], ["a_ratio"]):
            y = sub[ycol].values
            y = y - pd.Series(y).groupby(sub.combo.values).transform("mean").values
            Fd = dm(sub[feats], sub.combo.values)
            X = np.column_stack([Fd.values, Cd[m].values])
            b, se = ols_cluster(y, X, sub.pitcher.values)
            for k, f in enumerate(feats):
                sd = sub[f].std()
                rows.append(dict(outcome=label, feature=f, n=len(sub),
                                 effect_per_1sd=b[k] * sd, ci_low=(b[k] - 1.96 * se[k]) * sd,
                                 ci_high=(b[k] + 1.96 * se[k]) * sd))
    return pd.DataFrame(rows)


def pitcher_checks(pairs, board):
    out = {}
    keep = board.pitcher.values
    dk = pairs[pairs.pitcher.isin(keep)]
    # split-half repeatability by game
    rs = []
    games = dk.game_pk.unique()
    for s in range(20):
        r = np.random.default_rng(s)
        half = dict(zip(games, r.integers(0, 2, len(games))))
        h = dk.game_pk.map(half)
        a = pitcher_board(dk[h == 0], 40)[0].set_index("pitcher").TS_plus
        b = pitcher_board(dk[h == 1], 40)[0].set_index("pitcher").TS_plus
        j = pd.concat([a, b], axis=1, join="inner").dropna()
        if len(j) > 10:
            r1 = np.corrcoef(j.iloc[:, 0], j.iloc[:, 1])[0, 1]
            rs.append(2 * r1 / (1 + r1))
    out["split-half reliability of TS+"] = float(np.mean(rs)) if rs else np.nan
    for col in ["whiff_x", "chase_x", "rv_x"]:
        j = board[["TS_plus", col]].dropna()
        out[f"spearman TS+ vs {col} (n={len(j)})"] = float(j.TS_plus.corr(j[col], method="spearman"))
    out["spearman TS+ vs release separation"] = float(board.TS_plus.corr(board.rel_sep, method="spearman"))
    out["spearman TS+ (release) vs release separation"] = float(board.TS_plus_release.corr(board.rel_sep, method="spearman"))
    return out


def report(pairs, out_prefix, min_pairs):
    board, slope = pitcher_board(pairs, min_pairs)
    board.round(3).to_csv(f"{out_prefix}_pitchers.csv", index=False)
    val = validate(pairs)
    val.round(4).to_csv(f"{out_prefix}_validation.csv", index=False)
    print(f"\nPairs: {len(pairs):,}   pitchers on board (>= {min_pairs} pairs): {len(board)}")
    print(f"Release-separation slope used for TS+ (release), fitted across pitchers: {slope:+.3f}")
    print("\nVALIDATION  (effect of a 1-SD better-than-average-for-this-combo feature;")
    print("units: probability for whiff/chase/swing, runs per pitch for run value)")
    print("  a_lt = tunnel gap (log), a_lp = plate separation (log), a_ratio = log(plate/tunnel)")
    print("  all results control for pitch location, velocity, speed change, count, platoon")
    print(val.round(4).to_string(index=False))
    print("\nPITCHER-LEVEL CHECKS")
    for k, v in pitcher_checks(pairs, board).items():
        print(f"  {k}: {v:+.2f}")
    cols = ["player_name", "pairs", "pairs_per_game", "TS_plus", "TS_plus_release", "rel_sep"]
    print("\nTOP 15 by TS+\n", board[cols].head(15).round(1).to_string(index=False))
    print("\nBOTTOM 15 by TS+\n", board[cols].tail(15).round(1).to_string(index=False))
    rel = board.sort_values("TS_plus_release", ascending=False)
    print("\nTOP 15 by TS+ (release-neutral)\n", rel[cols].head(15).round(1).to_string(index=False))


# ------------------------------------------------------------------- selftest
def selftest():
    """Checks the code runs end to end on SYNTHETIC data. Produces no real results."""
    rng = np.random.default_rng(0)
    types = ["FF", "SL", "CH", "CU", "SI"]
    rows = []
    for gid in range(60):
        for ab in range(1, 60):
            pit = 1000 + (gid % 12)
            for pn in range(1, rng.integers(2, 7)):
                vy0 = -rng.uniform(125, 140)
                ay = rng.uniform(20, 30)
                d = dict(game_pk=gid, game_date="2026-09-01", at_bat_number=ab, pitch_number=pn,
                         pitcher=pit, player_name=f"P{pit}", p_throws="R", stand=rng.choice(["L", "R"]),
                         pitch_type=rng.choice(types), vx0=rng.uniform(-8, 8), vy0=vy0,
                         vz0=rng.uniform(-8, 2), ax=rng.uniform(-20, 20), ay=ay,
                         az=rng.uniform(-35, -10), release_speed=-vy0 * 0.68,
                         balls=int(rng.integers(0, 4)), strikes=int(rng.integers(0, 3)),
                         zone=int(rng.choice([1, 5, 9, 11, 13])),
                         description=rng.choice(["ball", "foul", "swinging_strike", "called_strike",
                                                 "hit_into_play"]),
                         events=None, delta_run_exp=float(rng.normal(0, 0.1)))
                t = time_to_y(np.array([vy0]), np.array([ay]), Y_PLATE)[0]
                x0, z0 = rng.uniform(-2, 2), rng.uniform(5, 6.5)
                d["plate_x"] = x0 + d["vx0"] * t + 0.5 * d["ax"] * t * t
                d["plate_z"] = z0 + d["vz0"] * t + 0.5 * d["az"] * t * t
                rows.append(d)
    raw = pd.DataFrame(rows)
    for c in ["plate_x", "plate_z", "release_speed", "vx0", "zone", "balls"]:
        raw[c] = raw[c].astype(object)          # mimic text-typed numbers in real data
    # trajectory round trip
    tr = add_trajectory(raw.iloc[:200].astype({c: float for c in TRAJ}))
    y_tn = Y0 + tr.vy0 * time_to_y(tr.vy0.values, tr.ay.values, Y_TUNNEL) + 0.5 * tr.ay * time_to_y(tr.vy0.values, tr.ay.values, Y_TUNNEL) ** 2
    assert np.allclose(y_tn, Y_TUNNEL)
    pairs = build_pairs(raw)
    assert len(pairs) > 1000 and (pairs.prev_type != pairs.pitch_type).all()
    board, _ = pitcher_board(pairs, 50)
    assert len(board) >= 5 and board.TS_plus.notna().all()
    val = validate(pairs)
    assert val.effect_per_1sd.notna().all() and len(val) == 12
    print("selftest ok: pipeline runs end to end on synthetic data (code check only, no real results).")
    return pairs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--out", default="season")
    ap.add_argument("--min-pairs", type=int, default=100)
    ap.add_argument("--from-pairs")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        raise SystemExit
    if a.from_pairs:
        pairs = pd.read_csv(a.from_pairs)
    else:
        if not (a.start and a.end):
            raise SystemExit("Give --start and --end (YYYY-MM-DD), or --from-pairs FILE.")
        from pybaseball import statcast, cache
        cache.enable()
        raw = statcast(start_dt=a.start, end_dt=a.end)
        if "game_type" in raw:
            raw = raw[raw.game_type == "R"]
        pairs = build_pairs(raw)
        pairs.to_csv(f"{a.out}_pairs.csv", index=False)
    report(pairs, a.out, a.min_pairs)
