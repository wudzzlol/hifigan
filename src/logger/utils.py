import io

import matplotlib.pyplot as plt
from PIL import Image

plt.switch_backend("agg")  # fix RuntimeError: main thread is not in main loop


def plot_spectrogram(spectrogram):
    fig, ax = plt.subplots(figsize=(10, 3))
    im = ax.imshow(spectrogram.numpy(), aspect="auto", origin="lower")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)
