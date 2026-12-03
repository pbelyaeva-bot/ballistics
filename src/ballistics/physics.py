import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar


def _validate_sim_params(v0, angle, h0, mass, cd, area, rho, g, dt=None, max_time=None):
    if v0 <= 0.0:
        raise ValueError("Начальная скорость v0 должна быть больше нуля.")
    if not (0.0 <= angle <= 90.0):
        raise ValueError("Угол броска должен лежать в диапазоне [0, 90] градусов.")
    if h0 < 0.0:
        raise ValueError("Начальная высота h0 не может быть отрицательной.")
    if mass <= 0.0:
        raise ValueError("Масса тела mass должна быть больше нуля.")
    if g <= 0.0:
        raise ValueError("Ускорение свободного падения g должно быть больше нуля.")
    if cd < 0.0 or area < 0.0 or rho < 0.0:
        raise ValueError("Параметры cd, area и rho не могут быть отрицательными.")
    if dt is not None and dt <= 0.0:
        raise ValueError("Шаг интегрирования dt должен быть больше нуля.")
    if max_time is not None and max_time <= 0.0:
        raise ValueError("Максимальное время расчёта max_time должно быть больше нуля.")


def derivative(state, g, use_drag, k_drag):
    _, _, vx, vy = state

    if use_drag and k_drag > 0.0:
        speed = np.hypot(vx, vy)
        ax = -k_drag * speed * vx
        ay = -g - k_drag * speed * vy
    else:
        ax = 0.0
        ay = -g

    return np.array([vx, vy, ax, ay], dtype=float)


def analytical_vacuum(v0, angle, h0=0.0, g=9.81):
    """Точное аналитическое решение для полёта в вакууме (Cd = 0)."""
    if v0 <= 0.0 or g <= 0.0 or h0 < 0.0:
        raise ValueError("Некорректные входные параметры для аналитического расчёта.")

    angle_rad = np.radians(angle)
    vx0 = v0 * np.cos(angle_rad)
    vy0 = v0 * np.sin(angle_rad)

    discriminant = vy0**2 + 2.0 * g * h0
    flight_time = (vy0 + np.sqrt(max(0.0, discriminant))) / g
    flight_range = vx0 * flight_time
    max_height = h0 + (vy0**2) / (2.0 * g)

    vy_impact = vy0 - g * flight_time
    impact_speed = float(np.hypot(vx0, vy_impact))
    impact_angle = float(np.degrees(np.arctan2(vy_impact, vx0)))

    return {
        "time": float(flight_time),
        "range": float(flight_range),
        "max_height": float(max_height),
        "impact_speed": impact_speed,
        "impact_angle": impact_angle,
    }


def _find_ground_fraction(y0, vy0, y1, vy1, dt):
    """Ищет долю шага s in (0, 1) до пересечения y = 0 по кубическому многочлену Эрмита."""
    m0 = vy0 * dt
    m1 = vy1 * dt

    def y_poly(s):
        h00 = 2.0 * s**3 - 3.0 * s**2 + 1.0
        h10 = s**3 - 2.0 * s**2 + s
        h01 = -2.0 * s**3 + 3.0 * s**2
        h11 = s**3 - s**2
        return h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1

    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if y_poly(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _interp_state(s0, ds0, s1, ds1, s, dt):
    h00 = 2.0 * s**3 - 3.0 * s**2 + 1.0
    h10 = s**3 - 2.0 * s**2 + s
    h01 = -2.0 * s**3 + 3.0 * s**2
    h11 = s**3 - s**2
    return h00 * s0 + h10 * (ds0 * dt) + h01 * s1 + h11 * (ds1 * dt)


def simulate(
    v0, angle, h0, mass, cd, area, rho, g, use_drag, dt=0.005, max_time=300.0
):
    """Численное интегрирование траектории методом Рунге-Кутты 4-го порядка (RK4)."""
    _validate_sim_params(v0, angle, h0, mass, cd, area, rho, g, dt=dt, max_time=max_time)

    angle_rad = np.radians(angle)
    state = np.array(
        [0.0, h0, v0 * np.cos(angle_rad), v0 * np.sin(angle_rad)], dtype=float
    )
    k_drag = (0.5 * rho * cd * area / mass) if use_drag else 0.0

    t = 0.0
    states = [state.copy()]
    times = [0.0]
    steps = int(np.ceil(max_time / dt))

    for _ in range(steps):
        _, y_curr, _, vy_curr = state
        if y_curr < 0.0:
            break

        k1 = derivative(state, g, use_drag, k_drag)
        k2 = derivative(state + 0.5 * dt * k1, g, use_drag, k_drag)
        k3 = derivative(state + 0.5 * dt * k2, g, use_drag, k_drag)
        k4 = derivative(state + dt * k3, g, use_drag, k_drag)
        next_state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        _, y_next, _, vy_next = next_state
        if y_next <= 0.0 <= y_curr:
            frac = _find_ground_fraction(y_curr, vy_curr, y_next, vy_next, dt)
            ds_next = derivative(next_state, g, use_drag, k_drag)
            land_state = _interp_state(state, k1, next_state, ds_next, frac, dt)
            x_land, _, vx_land, vy_land = land_state
            states.append(np.array([x_land, 0.0, vx_land, vy_land], dtype=float))
            times.append(t + frac * dt)
            break

        state = next_state
        t += dt
        states.append(state.copy())
        times.append(t)

    states_arr = np.array(states)
    x = states_arr[:, 0]
    y = states_arr[:, 1]
    vx = states_arr[:, 2]
    vy = states_arr[:, 3]

    impact_speed = float(np.hypot(vx[-1], vy[-1]))
    impact_angle = float(np.degrees(np.arctan2(vy[-1], vx[-1])))

    return {
        "x": x,
        "y": y,
        "time": float(times[-1]),
        "range": float(x[-1]),
        "max_height": float(np.max(y)),
        "impact_speed": impact_speed,
        "impact_angle": impact_angle,
    }


def simulate_ivp(
    v0, angle, h0, mass, cd, area, rho, g, use_drag, max_time=300.0
):
    """Интегрирование через scipy.integrate.solve_ivp с событием касания земли."""
    _validate_sim_params(v0, angle, h0, mass, cd, area, rho, g, max_time=max_time)

    angle_rad = np.radians(angle)
    y0 = np.array(
        [0.0, h0, v0 * np.cos(angle_rad), v0 * np.sin(angle_rad)], dtype=float
    )
    k_drag = (0.5 * rho * cd * area / mass) if use_drag else 0.0

    def rhs(t, state):
        return derivative(state, g, use_drag, k_drag)

    def hit_ground(t, state):
        return state[1]

    hit_ground.terminal = True
    hit_ground.direction = -1

    sol = solve_ivp(
        rhs,
        t_span=(0.0, max_time),
        y0=y0,
        method="RK45",
        events=hit_ground,
        rtol=1e-12,
        atol=1e-13,
    )

    x_arr, y_arr, vx_arr, vy_arr = sol.y
    y_clean = np.maximum(0.0, y_arr)

    if sol.t_events and len(sol.t_events[0]) > 0:
        t_end = float(sol.t_events[0][-1])
        x_end, _, vx_end, vy_end = sol.y_events[0][-1]
        x_arr = x_arr.copy()
        y_clean = y_clean.copy()
        x_arr[-1] = x_end
        y_clean[-1] = 0.0
    else:
        t_end = float(sol.t[-1])
        x_end = float(x_arr[-1])
        vx_end = float(vx_arr[-1])
        vy_end = float(vy_arr[-1])

    impact_speed = float(np.hypot(vx_end, vy_end))
    impact_angle = float(np.degrees(np.arctan2(vy_end, vx_end)))

    return {
        "x": x_arr,
        "y": y_clean,
        "time": t_end,
        "range": float(x_end),
        "max_height": float(np.max(y_clean)),
        "impact_speed": impact_speed,
        "impact_angle": impact_angle,
    }


def find_optimal_angle(
    v0,
    h0=0.0,
    mass=0.145,
    cd=0.3392,
    area=0.0043,
    rho=1.225,
    g=9.81,
    use_drag=True,
    dt=0.01,
):
    """Находит угол броска (в градусах), дающий максимальную дальность полёта."""
    _validate_sim_params(v0, 45.0, h0, mass, cd, area, rho, g, dt=dt)

    def neg_range(angle_deg):
        res = simulate(
            v0=v0,
            angle=float(angle_deg),
            h0=h0,
            mass=mass,
            cd=cd,
            area=area,
            rho=rho,
            g=g,
            use_drag=use_drag,
            dt=dt,
        )
        return -res["range"]

    opt = minimize_scalar(neg_range, bounds=(1.0, 89.0), method="bounded")
    best_angle = float(opt.x)
    best_traj = simulate(
        v0=v0,
        angle=best_angle,
        h0=h0,
        mass=mass,
        cd=cd,
        area=area,
        rho=rho,
        g=g,
        use_drag=use_drag,
        dt=dt,
    )
    return {
        "optimal_angle": best_angle,
        "max_range": best_traj["range"],
        "time": best_traj["time"],
    } 


def _hermite_land_alpha(y0: float, y1: float, vy0_dt: float, vy1_dt: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        t2 = mid * mid
        t3 = t2 * mid
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + mid
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        y_mid = h00 * y0 + h10 * vy0_dt + h01 * y1 + h11 * vy1_dt
        if y_mid > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

def simulate_batch_ranges(
    v0: np.ndarray | list[float],
    angle: np.ndarray | list[float],
    h0: float = 1.0,
    mass: float = 0.145,
    cd: float = 0.35,
    area: float = 0.0043,
    rho: float = 1.225,
    g: float = 9.81,
    use_drag: bool = True,
    dt: float = 0.01,
    max_time: float = 300.0,
     ) -> np.ndarray:
    """Векторизованный расчёт дальностей полёта для массива ударов."""
    v0_arr = np.asarray(v0, dtype=float)
    angle_arr = np.asarray(angle, dtype=float)
    if v0_arr.shape != angle_arr.shape:
        raise ValueError("Массивы v0 и angle должны иметь одинаковую форму.")
    if v0_arr.size == 0:
        return np.array([], dtype=float)
    if np.any(v0_arr <= 0) or np.any(angle_arr < 0) or np.any(angle_arr > 90):
        raise ValueError("Некорректные значения скорости или угла в выборке.")
    if mass <= 0 or area <= 0 or rho < 0 or g <= 0 or cd < 0 or dt <= 0 or max_time <= 0 or h0 < 0:
        raise ValueError("Физические параметры и шаг должны быть положительными.")

    n = v0_arr.size
    rad = np.deg2rad(angle_arr)
    x = np.zeros(n, dtype=float)
    y = np.full(n, float(h0), dtype=float)
    vx = v0_arr * np.cos(rad)
    vy = v0_arr * np.sin(rad)

    k = (0.5 * rho * cd * area / mass) if use_drag else 0.0

    def deriv_vec(vx_in: np.ndarray, vy_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not use_drag or k == 0.0:
            return np.zeros_like(vx_in), np.full_like(vy_in, -g)
        speed = np.hypot(vx_in, vy_in)
        return -k * speed * vx_in, -g - k * speed * vy_in

    ranges = np.zeros(n, dtype=float)
    landed = np.zeros(n, dtype=bool)
    max_steps = int(np.ceil(max_time / dt))

    for _ in range(max_steps):
        if np.all(landed):
            break
        active = ~landed

        ax1, ay1 = deriv_vec(vx[active], vy[active])
        vx2 = vx[active] + 0.5 * dt * ax1
        vy2 = vy[active] + 0.5 * dt * ay1

        ax2, ay2 = deriv_vec(vx2, vy2)
        vx3 = vx[active] + 0.5 * dt * ax2
        vy3 = vy[active] + 0.5 * dt * ay2

        ax3, ay3 = deriv_vec(vx3, vy3)
        vx4 = vx[active] + dt * ax3
        vy4 = vy[active] + dt * ay3

        ax4, ay4 = deriv_vec(vx4, vy4)

        dx = (dt / 6.0) * (vx[active] + 2.0 * vx2 + 2.0 * vx3 + vx4)
        dy = (dt / 6.0) * (vy[active] + 2.0 * vy2 + 2.0 * vy3 + vy4)
        dvx = (dt / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
        dvy = (dt / 6.0) * (ay1 + 2.0 * ay2 + 2.0 * ay3 + ay4)

        x_next = x[active] + dx
        y_next = y[active] + dy
        vx_next = vx[active] + dvx
        vy_next = vy[active] + dvy

        hit = y_next <= 0.0
        if np.any(hit):
            active_idx = np.flatnonzero(active)
            hit_idx = active_idx[hit]
            for idx, x0_i, x1_i, y0_i, y1_i, vy0_i, vy1_i in zip(
                hit_idx,
                x[hit_idx],
                x_next[hit],
                y[hit_idx],
                y_next[hit],
                vy[hit_idx],
                vy_next[hit],
            ):
                alpha = _hermite_land_alpha(y0_i, y1_i, vy0_i * dt, vy1_i * dt)
                ranges[idx] = x0_i + alpha * (x1_i - x0_i)
                landed[idx] = True

        still_flying = ~hit
        if np.any(still_flying):
            active_idx = np.flatnonzero(active)
            fly_idx = active_idx[still_flying]
            x[fly_idx] = x_next[still_flying]
            y[fly_idx] = y_next[still_flying]
            vx[fly_idx] = vx_next[still_flying]
            vy[fly_idx] = vy_next[still_flying]

    if not np.all(landed):
        ranges[~landed] = x[~landed]
    return ranges
