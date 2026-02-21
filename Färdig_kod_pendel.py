import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# Läs in data
filnamn ="2 min lätt2.tsv" 
rader_att_skippa = 11
column_namn = ['index','time','x','y','z']
data = pd.read_csv(filnamn, sep='\t', skiprows=rader_att_skippa, names=column_namn)

# Extrahera som numpy-arrays
time = data.time.to_numpy()
x = data.x.to_numpy()
y = data.y.to_numpy()
z = data.z.to_numpy()

# Ursprunglig z(x) kurvanpassning
plt.plot(x, z, label='data')

def z_of_x(x, x0, z0, R):
    return z0 - np.sqrt(R**2 - (x - x0)**2)

x0_guess = 0
z0_guess = 950
R0_guess = 900
inital_guess = [x0_guess, z0_guess, R0_guess]

z_guess = z_of_x(x, *inital_guess)
plt.plot(x, z_guess, 'r', label='gissning')

parameter_fit, parameter_cov = curve_fit(z_of_x, x, z, inital_guess)
parameter_error = np.sqrt(np.diag(parameter_cov))

print(f'Kurvanpassade parametrar: x0 = {parameter_fit[0]:.3f}, z0 = {parameter_fit[1]:.3f}, R = {parameter_fit[2]:.3f}')
print(f'Parameterfel: {parameter_error}')

z_fit = z_of_x(x, *parameter_fit)
plt.plot(x, z_fit, 'g--', label='kurvanpassning')
plt.legend()
plt.show()

# Justera offset (baserat på tidigare mätningar)
x = data.x.to_numpy() - 24.556
z = data.z.to_numpy() - (950 - 909.568)

# Ny plott av koordinater
plt.plot(time, x, label='x-axel')
plt.legend()
plt.show()

plt.plot(time, y, label='y-axel')
plt.legend()
plt.show()

plt.plot(time, z, label='z-axel')
plt.legend()
plt.show()

# Beräkna theta(t)
R_fit = parameter_fit[2]  # Använd kurvanpassat R
theta = np.arcsin(x / R_fit)  # i radianer

plt.plot(time, theta, label='θ(t) från data')
plt.xlabel('Tid [s]')
plt.ylabel('Vinkel [rad]')
plt.legend()
plt.show()

#Kurvanpassning för θ(t) experiment 1 
def theta_model_1(t, theta0, omega, phi):
    return theta0 * np.sin(omega * t + phi)

# Gissa startvärden
theta0_guess = np.max(np.abs(theta))
omega_guess = 2 * np.pi  # ca 1 Hz
phi_guess = 0
initial_guess = [theta0_guess, omega_guess, phi_guess]

params, cov = curve_fit(theta_model_1, time, theta, p0=initial_guess)
theta0_fit, omega_fit, phi_fit = params

print(f'\nKurvanpassning för θ(t):')
print(f'θ₀ = {theta0_fit:.4f} rad, ω = {omega_fit:.4f}, φ = {phi_fit:.4f}')

# Plotta θ(t) och kurvanpassning
theta_fit = theta_model_1(time, *params)

plt.plot(time, theta, label='θ(t) från data')
plt.plot(time, theta_fit, 'r--', label='Kurvanpassning θ(t)')
plt.xlabel('Tid [s]')
plt.ylabel('Vinkel [rad]')
plt.legend()
plt.show()

#Kurvanpassning för θ(t) experiment 2 och 3
def theta_model_2(t, theta0, gamma, omega, phi):
    return theta0 * np.exp(-gamma * t) * np.sin(omega * t + phi)

# Gissa startvärden
theta0_guess = np.max(np.abs(theta))
gamma_guess = 0.05
omega_guess = 2 * np.pi  # ca 1 Hz
phi_guess = 0
initial_guess = [theta0_guess, gamma_guess, omega_guess, phi_guess]

params, cov = curve_fit(theta_model_2, time, theta, p0=initial_guess)
theta0_fit, gamma_fit, omega_fit, phi_fit = params

print(f'\nKurvanpassning för θ(t):')
print(f'θ₀ = {theta0_fit:.4f} rad, γ = {gamma_fit:.4f}, ω = {omega_fit:.4f}, φ = {phi_fit:.4f}')

# Plotta θ(t) och kurvanpassning
theta_fit = theta_model_2(time, *params)

plt.plot(time, theta, label='θ(t) från data')
plt.plot(time, theta_fit, 'r--', label='Kurvanpassning θ(t)')
plt.xlabel('Tid [s]')
plt.ylabel('Vinkel [rad]')
plt.legend()
plt.show()

m = 0.2  # kg
g = 9.81  # m/s²

# Skala om x, y, z till meter
x_m = x / 1000
y_m = y / 1000
z_m = z / 1000

# Beräkna hastighetskomponenter
vx = np.gradient(x_m, time)
vy = np.gradient(y_m, time)
vz = np.gradient(z_m, time)

# Total hastighet
v = np.sqrt(vx**2 + vy**2 + vz**2)

# Kinetisk energi
KE = 0.5 * m * v**2

# Potentiell energi
z0 = np.min(z_m)
PE = m * g * (z_m - z0)

# Total energi
E_tot = KE + PE

# Plot
plt.figure(figsize=(10, 6))
plt.plot(time, KE, label='Kinetisk Energi (KE)')
plt.plot(time, PE, label='Potentiell Energi (PE)')
plt.plot(time, E_tot, label='Total Energi', linestyle='--', alpha=0.7)
plt.xlabel('Tid [s]')
plt.ylabel('Energi [J]')
plt.title('Energier')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()