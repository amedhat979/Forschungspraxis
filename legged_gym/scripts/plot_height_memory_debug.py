import torch
import matplotlib.pyplot as plt
import matplotlib.animation as animation
#test of nearest interpolation of the synthetic map
# path = "height_memory_debug/synthticMapOneObstacletoCheckMovement.pt"
#test of bilinear interpolation of the synthetic map
# path = "height_memory_debug/bilinear_SyntheticMap.pt"
#is y defined in the opposite direction?
# path = "height_memory_debug/height_memory_debug_adjust_y_sign.pt"
#Reverse rolling memory logic
# path = "height_memory_debug/reverse_rolling_memory_order.pt"
#Test again on the MGDP terrain
path = "height_memory_debug/height_memory_debug.pt"

frames = torch.load(path, map_location="cpu")

fig, axs = plt.subplots(1, 5, figsize=(18, 4))

titles = [
    "Front scan",
    "Rolling memory",
    "Estimated below",
    "True below",
    "Error",
]

keys = [
    "front_scan",
    "height_memory",
    "estimated_below_scan",
    "true_below_scan",
    "raw_below_scan_error"
]

ims = []

for ax, title, key in zip(axs, titles, keys):
    data = frames[0][key].numpy()
    im = ax.imshow(data, origin="lower", aspect="auto")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ims.append(im)

def update(i):
    frame = frames[i]

    for im, key in zip(ims, keys):
        data = frame[key].numpy()
        im.set_data(data)
        im.set_clim(data.min(), data.max() + 1e-6)

    vx = frame["base_lin_vel"][0].item()
    vy = frame["base_lin_vel"][1].item()
    fig.suptitle(
        f"Step {frame['step']} | vx={vx:.3f}, vy={vy:.3f}",
        fontsize=14,
    )

    return ims

ani = animation.FuncAnimation(
    fig,
    update,
    frames=len(frames),
    interval=400,
    blit=False,
)

plt.tight_layout()
plt.show()