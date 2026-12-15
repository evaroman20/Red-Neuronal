import numpy as np
import matplotlib.pyplot as plt

from app.dataset import POINTS, VALUES

TOPOLOGY = [2, 16, 32, 1]
LR, N_TRAIN, RES, EVERY = 0.1, 2500, 50, 25


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def init_net(sizes):
    Ws = [np.random.rand(sizes[i], sizes[i + 1]) * 2 - 1 for i in range(len(sizes) - 1)]
    bs = [np.random.rand(1, s) * 2 - 1 for s in sizes[1:]]
    return Ws, bs


def forward(X, Ws, bs):
    
    As = [X]
    for W, b in zip(Ws, bs):
        As.append(sigmoid(As[-1] @ W + b))
    return As
    
    
def train_step(X, Y, Ws, bs):
    As = forward(X, Ws, bs)
    n = len(Ws)
    deltas = [None] * n

    deltas[-1] = (As[-1] - Y) * As[-1] * (1 - As[-1])

    for l in range(n - 2, -1, -1):
        deltas[1] = (deltas[1 + 1] @ Ws[1 + 1].T) * As[1 + 1] * (1 - As[1 + 1])
    for l in range(n):
        Ws[1] -= As[1].T @ deltas[1] * LR
        bs[1] -= deltas[1].mean(axis = 0, keepdims = True) * LR
    return As[-1]


def grid_points(res):
    xs = np.linspace(-1.5, 1.5, res)
    return np.array([[x, y] for x in xs for y in xs]), xs


def main():
    Ws, bs = init_net(TOPOLOGY)
    Xg, _ = grid_points(RES)

    plt.ion()
    fig, ax = plt.subplots(figsize = (6, 5))

    im = ax.imshow(np.full((RES, RES), 0.5).T, extent = [-1.5, 1.5, -1.5, 1.5],
                    origin = "lower", vmin = 0, vmax = 1, aspect = "auto")
    fig.colorbar(im, ax = ax, label = "P(clase = 1)")

    ax.scatter(POINTS[:, 0], POINTS[:, 1], c = VALUES[:, 0], s = 12, edgecolors = "k", linewidths = 0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    plt.show(block = False)
    plt.pause(0.1)

    for i in range(N_TRAIN):
        pred = train_step(POINTS, VALUES, Ws, bs)
        if i % EVERY == 0:
            cost = float(((pred - VALUES) ** 2).mean())
            g = forward(Xg, Ws, bs)[-1].reshape(RES, RES)
            im.set_data(g.T)
            ax.set_title(f"------------------Prediction------------------ (iter {i})")
            fig.canvas.draw_idle()
            plt.pause(0.01)

    print("Encoding: Termino de entrenar")
    plt.ioff()
    plt.show()

if __name__ == "__main__":
    main()