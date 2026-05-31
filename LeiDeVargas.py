import numpy as np
import matplotlib.pyplot as plt

def solver_vargas_avancado(tamanho=14, passos=50):
    dt = 0.002
    dx = dy = dz = 0.1
    valores = np.linspace(-1, 1, tamanho)
    X, Y, Z = np.meshgrid(valores, valores, valores, indexing='ij')
    
    u_x = np.ones_like(X) * 0.7
    p = np.cos(X) * np.sin(Y)
    rho = 1.0
    nu = 0.03
    N = 0.08
    G = -9.81
    raio_esfera = 0.35
    
    # CORREÇÃO: Uso de **2 para potência em todos os eixos
    distancia_centro = np.sqrt(X**2 + Y**2 + Z**2)
    esfera_mask = distancia_centro < raio_esfera
    
    for passo in range(passos):
        du_dx = (np.roll(u_x, -1, axis=0) - np.roll(u_x, 1, axis=0)) / (2 * dx)
        adveccao_x = u_x * du_dx
        
        grad_p_x = (1.0 / rho) * ((np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)) / (2 * dx))
        
        laplaciano_u_x = nu * (
            (np.roll(u_x, -1, axis=0) - 2 * u_x + np.roll(u_x, 1, axis=0)) / (dx**2) +
            (np.roll(u_x, -1, axis=1) - 2 * u_x + np.roll(u_x, 1, axis=1)) / (dy**2) +
            (np.roll(u_x, -1, axis=2) - 2 * u_x + np.roll(u_x, 1, axis=2)) / (dz**2)
        )
        
        bloco_hidrodinamico = -grad_p_x + laplaciano_u_x
        d_tau_de2 = 0.1 * (np.abs(laplaciano_u_x) + 1e-5)
        bloco_vargas = N / d_tau_de2
        
        du_dt = (bloco_vargas * bloco_hidrodinamico) + G - adveccao_x
        u_x += du_dt * dt
        
        # Condições de contorno (Obstáculo e paredes)
        u_x[esfera_mask] = 0.0
        u_x[0, :, :] = 0.0
        u_x[-1, :, :] = 0.0
        u_x[:, 0, :] = 0.0
        u_x[:, -1, :] = 0.0
        u_x[:, :, 0] = 0.0
        u_x[:, :, -1] = 0.0
        
    return X, Y, Z, u_x, esfera_mask

# Executa a simulação
X, Y, Z, U, esfera = solver_vargas_avancado()

# Configuração do gráfico 3D
fig = plt.figure(figsize=(11, 9))
ax = fig.add_subplot(111, projection='3d')

# CORREÇÃO: Removido o .flatten() para alinhar as dimensões do array de cores c
scat = ax.scatter(X[~esfera], Y[~esfera], Z[~esfera], c=U[~esfera], cmap='viridis', alpha=0.6, s=35, label='Fluido')
ax.scatter(X[esfera], Y[esfera], Z[esfera], color='red', alpha=0.9, s=50, label='Obstaculo')

fig.colorbar(scat, ax=ax, label='Campo de Velocidade Resultante (u_x)')
ax.set_title("Simulacao Avancada: Equacao de Vargas com Obstaculo Interno", fontsize=14, pad=20)
ax.set_xlabel("Eixo X")
ax.set_ylabel("Eixo Y")
ax.set_zlabel("Eixo Z")
ax.legend(loc='upper left')

plt.savefig("equacao_vargas_obstaculo.png", dpi=300)
plt.show()
