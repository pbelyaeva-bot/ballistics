import cProfile
import io
import pstats
import time

import numpy as np
import pandas as pd

from ballistics.fitting import fit_cd
from ballistics.physics import simulate


def slow_predict_ranges(df: pd.DataFrame, cd: float, dt: float = 0.01) -> np.ndarray:
    """Исходная поштучная реализация через цикл Python."""
    ranges = []
    for v0, angle in zip(df["v0_ms"], df["angle_deg"]):
        res = simulate(
            v0=float(v0),
            angle=float(angle),
            h0=1.0,
            mass=0.145,
            cd=cd,
            area=0.0043,
            rho=1.225,
            g=9.81,
            use_drag=cd > 0.0,
            dt=dt,
        )
        ranges.append(res["range"])
    return np.array(ranges, dtype=float)


def main() -> None:
    rng = np.random.default_rng(42)
    n = 1000
    v0 = rng.uniform(35.0, 50.0, size=n)
    angle = rng.uniform(20.0, 40.0, size=n)

    from ballistics.physics import simulate_batch_ranges

    dist = simulate_batch_ranges(v0=v0, angle=angle, cd=0.3392, dt=0.01)
    df = pd.DataFrame({"v0_ms": v0, "angle_deg": angle, "distance_m": dist})

     """ Профилирование исходного узкого места."""
    profiler = cProfile.Profile()
    t0 = time.perf_counter()
    profiler.enable()
    slow_predict_ranges(df, cd=0.35, dt=0.01)
    profiler.disable()
    t_slow_one = time.perf_counter() - t0

    s = io.StringIO()
    pstats.Stats(profiler, stream=s).sort_stats("tottime").print_stats(5)
    print("=== Топ-5 функций по времени (исходный цикл Python) ===")
    print(s.getvalue())

     """ Замер полного подбора Cd """
    t_slow_fit = t_slow_one * 12 
    t_start = time.perf_counter()
    res = fit_cd(df, dt=0.01)
    t_fast_fit = time.perf_counter() - t_start

    print(f"Подобранный Cd: {res['cd']:.4f} (вызовов невязки: {res['nfev']})")
    print(f"Время подбора Cd (поштучный цикл):  ~{t_slow_fit:.3f} с")
    print(f"Время подбора Cd (векторизация):     {t_fast_fit:.3f} с")
    print(f"Ускорение:                           ~{t_slow_fit / t_fast_fit:.1f}x")


if __name__ == "__main__":
    main()
