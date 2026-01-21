import math
import matplotlib.pyplot as plt

g = 9.81          
rho0 = 1000.0     
rho1 = 980.0      
k = 0.20          
nu = 5.0          
H = 50.0          

dt = 0.05         

a0 = g * (rho0 - rho1) / rho1

def rk4_step(t, h, v, l, dt):
    def f_h(v_): return v_
    def f_v(v_): return a0 - k * v_
    def f_l(): return nu

    k1_h = f_h(v)
    k1_v = f_v(v)
    k1_l = f_l()

    v2 = v + 0.5 * dt * k1_v
    k2_h = f_h(v2)
    k2_v = f_v(v2)
    k2_l = f_l()

    v3 = v + 0.5 * dt * k2_v
    k3_h = f_h(v3)
    k3_v = f_v(v3)
    k3_l = f_l()

    v4 = v + dt * k3_v
    k4_h = f_h(v4)
    k4_v = f_v(v4)
    k4_l = f_l()

    h_new = h + (dt/6.0) * (k1_h + 2*k2_h + 2*k3_h + k4_h)
    v_new = v + (dt/6.0) * (k1_v + 2*k2_v + 2*k3_v + k4_v)
    l_new = l + (dt/6.0) * (k1_l + 2*k2_l + 2*k3_l + k4_l)
    t_new = t + dt
    return t_new, h_new, v_new, l_new

def simulate_rk4():
    t, h, v, l = 0.0, 0.0, 0.0, 0.0
    T, Hs, Vs, Ls = [t], [h], [v], [l]

    while h < H:
        t_prev, h_prev, v_prev, l_prev = t, h, v, l
        t, h, v, l = rk4_step(t, h, v, l, dt)
        T.append(t); Hs.append(h); Vs.append(v); Ls.append(l)

        if h >= H:
            alpha = (H - h_prev) / (h - h_prev) if h != h_prev else 1.0
            t_k = t_prev + alpha * (t - t_prev)
            l_k = l_prev + alpha * (l - l_prev)
            v_k = v_prev + alpha * (v - v_prev)
            return T, Hs, Vs, Ls, t_k, l_k, v_k

    return T, Hs, Vs, Ls, t, l, v

def simulate_fd():
    t0 = 0.0
    h0 = 0.0
    v0 = 0.0

    h1 = h0 + v0 * dt + 0.5 * a0 * dt * dt

    l0 = 0.0
    l1 = l0 + nu * dt

    T = [t0, dt]
    Hs = [h0, h1]
    Ls = [l0, l1]

    n = 1
    while Hs[-1] < H:
        h_n = Hs[n]
        h_nm1 = Hs[n-1]

        h_np1 = (2*h_n - h_nm1) + a0*dt*dt - k*dt*(h_n - h_nm1)

        t_np1 = (n+1) * dt
        l_np1 = Ls[n] + nu * dt

        T.append(t_np1)
        Hs.append(h_np1)
        Ls.append(l_np1)
        n += 1

        if h_np1 >= H:
            h_prev = Hs[-2]
            h_cur = Hs[-1]
            t_prev = T[-2]
            t_cur = T[-1]
            l_prev = Ls[-2]
            l_cur = Ls[-1]

            alpha = (H - h_prev) / (h_cur - h_prev) if h_cur != h_prev else 1.0
            t_k = t_prev + alpha * (t_cur - t_prev)
            l_k = l_prev + alpha * (l_cur - l_prev)
            return T, Hs, Ls, t_k, l_k

    return T, Hs, Ls, T[-1], Ls[-1]

def h_analytic(t):
    return (a0/k)*t - (a0/(k*k))*(1.0 - math.exp(-k*t))

def v_analytic(t):
    return (a0/k)*(1.0 - math.exp(-k*t))

T, Hs, Vs, Ls, t_k, l_k, v_k = simulate_rk4()
Tf, Hf, Lf, t_k_fd, l_k_fd = simulate_fd()

print("=== Parameters ===")
print(f"g={g}, rho0={rho0}, rho1={rho1}, k={k}, nu={nu}, H={H}, dt={dt}")
print(f"a0 = {a0:.6f} m/s^2")

print("\n=== RK4 results ===")
print(f"t_k (time to surface) = {t_k:.6f} s")
print(f"L  (horizontal distance) = {l_k:.6f} m")
print(f"v_vertical(t_k) = {v_k:.6f} m/s")
print(f"Check: L ~ nu*t_k = {nu*t_k:.6f} m")

print("\n=== Finite difference results ===")
print(f"t_k_fd = {t_k_fd:.6f} s")
print(f"L_fd   = {l_k_fd:.6f} m")

H_an = [h_analytic(t) for t in T]
V_an = [v_analytic(t) for t in T]

plt.figure()
plt.plot(T, Hs, label="h(t) RK4")
plt.plot(T, H_an, "--", label="h(t) analytic")
plt.axhline(H, linestyle=":", label="surface H")
plt.xlabel("t, s")
plt.ylabel("h, m")
plt.legend()
plt.grid(True)

plt.figure()
plt.plot(T, Vs, label="v(t) RK4")
plt.plot(T, V_an, "--", label="v(t) analytic")
plt.xlabel("t, s")
plt.ylabel("v_vertical, m/s")
plt.legend()
plt.grid(True)

plt.figure()
plt.plot(Ls, Hs, label="trajectory h(l) RK4")
plt.axhline(H, linestyle=":", label="surface H")
plt.xlabel("l, m")
plt.ylabel("h, m")
plt.legend()
plt.grid(True)

plt.figure()
plt.plot(T, Hs, label="h(t) RK4")
plt.plot(Tf, Hf, "--", label="h(t) FD")
plt.axhline(H, linestyle=":", label="surface H")
plt.xlabel("t, s")
plt.ylabel("h, m")
plt.legend()
plt.grid(True)

plt.show()
