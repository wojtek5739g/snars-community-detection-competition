import os
import time

import numpy as np

from spectral import spectral_clustering

GROUP = "WOJCIECH_GRUNWALD"
AUTHORS = "Wojciech Grunwald"
REPO = "https://github.com/wojtek5739g/snars-community-detection-competition"

folder = "results/" + GROUP
os.makedirs(folder, exist_ok=True)

description = open(folder + "/description.txt", "w", encoding="utf-8")
description.write(AUTHORS + "\n")
description.write(REPO + "\n")

for file in sorted(os.listdir("data")):
    name = file.replace(".csv", "")
    A = np.loadtxt("data/" + file, delimiter=",")

    # D2-K=7 -> 7, for UNC k is unknown
    k = None
    if "K=" in name:
        k = int(name.split("K=")[1])

    start = time.time()
    labels = spectral_clustering(A, k)
    seconds = time.time() - start

    with open(folder + "/" + file, "w") as f:
        for i in range(len(labels)):
            f.write(f"{i + 1}, {labels[i]}\n")

    description.write(f"{name}, {seconds:.4f}\n")
    print(name, "communities:", len(set(labels)), "time:", round(seconds, 4))

description.close()
