# %%
import numpy as np
import plotly.graph_objects as go


# ==========================================
# 1. Solvers numéricos (escalar o vectorial)
# ==========================================

def _prepare_grid(x0, x_final, h):
    if h <= 0:
        raise ValueError("El tamaño de paso h debe ser positivo.")
    if x_final <= x0:
        raise ValueError("x_final debe ser mayor que x0.")

    interval_length = x_final - x0
    number_of_steps = int(round(interval_length / h))

    if not np.isclose(number_of_steps * h, interval_length):
        raise ValueError("La longitud del intervalo debe ser un múltiplo entero de h.")

    x_values = x0 + h * np.arange(number_of_steps + 1, dtype=float)
    return x_values, number_of_steps


def _init_y_array(y0, number_of_steps):
    y0_array = np.asarray(y0, dtype=float)
    if y0_array.ndim == 0:
        y_values = np.empty(number_of_steps + 1, dtype=float)
    else:
        y_values = np.empty((number_of_steps + 1,) + y0_array.shape, dtype=float)
    y_values[0] = y0_array
    return y_values


def explicit_euler(f, x0, y0, x_final, h):
    x_values, n_steps = _prepare_grid(x0, x_final, h)
    y_values = _init_y_array(y0, n_steps)
    for k in range(n_steps):
        slope = np.asarray(f(x_values[k], y_values[k]), dtype=float)
        y_values[k + 1] = y_values[k] + h * slope
    return x_values, y_values


def improved_euler_method(f, x0, y0, xf, h):
    x_values, n_steps = _prepare_grid(x0, xf, h)
    y_values = _init_y_array(y0, n_steps)
    for k in range(n_steps):
        x_k, y_k = x_values[k], y_values[k]
        k1 = np.asarray(f(x_k, y_k), dtype=float)
        k2 = np.asarray(f(x_values[k + 1], y_k + h * k1), dtype=float)
        y_values[k + 1] = y_k + 0.5 * h * (k1 + k2)
    return x_values, y_values


def runge_kutta_4(f, x0, y0, x_final, h):
    x_values, n_steps = _prepare_grid(x0, x_final, h)
    y_values = _init_y_array(y0, n_steps)
    for k in range(n_steps):
        x_k, y_k = x_values[k], y_values[k]
        k1 = np.asarray(f(x_k, y_k), dtype=float)
        k2 = np.asarray(f(x_k + 0.5 * h, y_k + 0.5 * h * k1), dtype=float)
        k3 = np.asarray(f(x_k + 0.5 * h, y_k + 0.5 * h * k2), dtype=float)
        k4 = np.asarray(f(x_k + h, y_k + h * k3), dtype=float)
        y_values[k + 1] = y_k + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return x_values, y_values


# ==========================================
# 2. Modelo compartimental CDMX (N = 6)
# ==========================================

ZONAS = [
    "1: Xochimilco",
    "2: Tláhuac",
    "3: Iztapalapa",
    "4: Iztacalco",
    "5: Venustiano Carranza",
    "6: Gustavo A. Madero (salida)",
]

# Aristas dirigidas j -> i según {1, 2} -> 3 -> {4, 5} -> 6
ARISTAS = [
    (0, 2), (1, 2),  # 1 -> 3, 2 -> 3
    (2, 3), (2, 4),  # 3 -> 4, 3 -> 5
    (3, 5), (4, 5),  # 4 -> 6, 5 -> 6
]


def construir_sistema_cdmx(
    areas_m2,
    C,
    k0,
    P_func,
    alpha=0.0,
    saturado=False,
    Q_max=None,
    K_sat=None,
    frac_hacia_4=0.5,
):
    """
    Devuelve F(t, V) para V en m^3 y t en horas.
    - Si saturado=False: q_out_i = k_i(t) * V_i (lineal con subsidencia k_i(t) = k0_i * exp(-alpha * t)).
    - Si saturado=True : q_out_i = Q_max_i * V_i / (V_i + K_i), modulada por exp(-alpha * t).
    Nota: si un nodo j alimenta a dos nodos (como 3 -> 4 y 3 -> 5), se reparte su descarga
    con pesos (frac_hacia_4, 1 - frac_hacia_4) para no duplicar masa.
    """
    areas_m2 = np.asarray(areas_m2, dtype=float)
    C = np.asarray(C, dtype=float)
    k0 = np.asarray(k0, dtype=float)
    n = len(areas_m2)

    if saturado:
        if Q_max is None or K_sat is None:
            raise ValueError("Debes indicar Q_max y K_sat cuando saturado=True.")
        Q_max = np.asarray(Q_max, dtype=float)
        K_sat = np.asarray(K_sat, dtype=float)

    # Reparto de salida de cada nodo j hacia sus receptores
    pesos_salida = np.zeros(n, dtype=float)
    for j, _ in ARISTAS:
        pesos_salida[j] += 1.0

    def F(t, V):
        V = np.maximum(np.asarray(V, dtype=float), 0.0)
        # P(t) en mm/h -> m/h (dividiendo entre 1000)
        p_m_h = float(P_func(t)) / 1000.0
        entrada_lluvia = areas_m2 * C * p_m_h

        factor_subs = np.exp(-alpha * t)
        if not saturado:
            descarga_total = (k0 * factor_subs) * V
        else:
            descarga_total = factor_subs * Q_max * (V / (V + K_sat))

        # Si j tiene múltiples salidas (p.ej. 3 -> 4 y 3 -> 5), dividimos su descarga entre sus destinos
        # (o 50/50 por defecto; ajustable según topología)
        flujo_arista = np.zeros((n, n), dtype=float)
        for j, i in ARISTAS:
            if j == 2 and i == 3:
                parte = frac_hacia_4
            elif j == 2 and i == 4:
                parte = 1.0 - frac_hacia_4
            else:
                parte = 1.0
            flujo_arista[j, i] = parte * descarga_total[j]

        salida_neta = np.sum(flujo_arista, axis=1)
        entrada_vecinos = np.sum(flujo_arista, axis=0)

        # El nodo 6 (índice 5) actúa como sumidero/salida del sistema
        dVdt = entrada_lluvia - salida_neta + entrada_vecinos
        dVdt[-1] = np.sum(flujo_arista[:, -1])
        return dVdt

    return F


# ==========================================
# 3. Ejemplo inicial de prueba (valores ilustrativos)
# ==========================================

if __name__ == "__main__":
    # Valores ilustrativos para probar la dinámica (reemplazar por datos reales y calibrados)
    areas = np.array([1.2e8, 0.8e8, 1.1e8, 0.3e8, 0.4e8, 1.4e8])  # m^2 por zona
    C_vals = np.array([0.35, 0.40, 0.75, 0.80, 0.80, 0.65])        # coeficiente de escorrentía
    k0_vals = np.array([0.25, 0.25, 0.30, 0.35, 0.35, 0.20])       # 1/h (caso lineal)
    Q_max_vals = np.array([1.5e5, 1.2e5, 2.5e5, 1.4e5, 1.6e5, 4.3e5])  # m^3/h (orden ~ 120 m^3/s * 3600)
    K_sat_vals = np.array([2.0e5, 1.8e5, 3.0e5, 1.5e5, 1.5e5, 5.0e5])  # m^3

    # Tormenta de prueba: 40 mm/h entre t=2h y t=6h, 0 mm/h el resto
    lluvia = lambda t: 40.0 if 2.0 <= t <= 6.0 else 0.0
    V0 = np.zeros(6)

    F_sat = construir_sistema_cdmx(
        areas_m2=areas,
        C=C_vals,
        k0=k0_vals,
        P_func=lluvia,
        alpha=0.0,
        saturado=True,
        Q_max=Q_max_vals,
        K_sat=K_sat_vals,
    )

    t_vals, V_rk4 = runge_kutta_4(F_sat, x0=0.0, y0=V0, x_final=24.0, h=0.25)
    _, V_euler = explicit_euler(F_sat, x0=0.0, y0=V0, x_final=24.0, h=0.25)

    print("Volumen máximo alcanzado (m^3) con RK4 (h=0.25 h):")
    for idx, nombre in enumerate(ZONAS):
        print(f"  {nombre:32s}: {V_rk4[:, idx].max():12.2f} m^3")

    # Gráfica de evolución en los nodos clave (ej. Iztapalapa y salida)
    fig = go.Figure()
    for idx in [2, 3, 4, 5]:
        fig.add_trace(go.Scatter(
            x=t_vals, y=V_rk4[:, idx],
            mode="lines", name=f"RK4 - {ZONAS[idx]}"
        ))
        fig.add_trace(go.Scatter(
            x=t_vals, y=V_euler[:, idx],
            mode="lines", name=f"Euler - {ZONAS[idx]}",
            line=dict(dash="dash")
        ))

    fig.update_layout(
    title="Volumen acumulado V_i(t) en nodos principales (modelo saturado)",
    xaxis_title="Tiempo t (horas)",
    yaxis_title="Volumen V_i (m³)",
    template="plotly_white",
)
    fig.show(renderer="vscode")

def construir_matriz_lineal_A(k, frac_hacia_4=0.5):
    """
    Construye la matriz A del sistema lineal dV/dt = A*V + f(t):
      A_ii = -k_i  (para nodos interiores; 0 para el sumidero final i=5)
      A_ij =  k_j  si existe arista j -> i (ponderado si hay bifurcación en j=2)
    """
    k = np.asarray(k, dtype=float)
    n = len(k)
    A = np.zeros((n, n), dtype=float)

    for j, i in ARISTAS:
        if j == 2 and i == 3:
            peso = frac_hacia_4
        elif j == 2 and i == 4:
            peso = 1.0 - frac_hacia_4
        else:
            peso = 1.0
        A[i, j] = peso * k[j]

    # Diagonal: -k_i para los nodos que descargan (0 a 4); nodo 5 (GAM) es sumidero
    for i in range(n - 1):
        A[i, i] = -k[i]

    return A
