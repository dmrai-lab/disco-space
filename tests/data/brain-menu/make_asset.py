"""Write an 18 x 18 x 10 synthetic brain asset with distinct tissue regions."""
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np


def main():
    directory = Path(__file__).parent
    shape = (18, 18, 10)
    x, y, z = np.indices(shape)
    mask = np.ones(shape, bool)
    wm = x < 7
    gm = (x >= 7) & (x < 12)
    csf = x >= 12
    variation = (y + z / shape[2]) / shape[1]
    fractions = np.zeros(shape + (3,), np.float32)
    fractions[wm, 0] = 0.88 + 0.1 * variation[wm]
    fractions[wm, 1] = 1 - fractions[wm, 0]
    fractions[gm, 1] = 0.78 + 0.21 * variation[gm]
    fractions[gm, 2] = 1 - fractions[gm, 1]
    fractions[csf, 1] = 0.01 + 0.2 * variation[csf]
    fractions[csf, 2] = 1 - fractions[csf, 1]
    fod = np.zeros(shape + (45,), np.float32)
    fod[wm, 0] = 1 / (2 * np.sqrt(np.pi))
    fod[wm, 3] = 0.4
    fod[wm, 10] = 0.2
    labels = np.zeros(shape, np.int32)
    labels[wm & (z <= 2)] = 1
    labels[wm & (z >= 7)] = 2
    regions = [{"id": 1, "name": "Lower", "hemisphere": "left", "lobe": "central"},
               {"id": 2, "name": "Upper", "hemisphere": "right", "lobe": "central"}]
    manifest = {
        "subject": "Synthetic brain crop",
        "source": {"dataset": "Synthetic brain crop", "license": "CC0-1.0"},
        "grid": {"shape": shape, "voxel_size_mm": [2.5] * 3, "affine": np.diag([2.5, 2.5, 2.5, 1]).tolist()},
        "fod": {"basis": "tournier07", "lmax": 8, "frame": "image"},
        "fractions": ["wm", "gm", "csf"],
        "parcellation": {"n_regions": len(regions)},
        "protocol": {"bvals_s_mm2": [0, 1000, 1000, 1000],
                     "bvecs": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], "bvec_frame": "image"},
    }
    arrays = {"fod_wm": fod, "fractions": fractions, "mask": mask, "labels": labels, "stop_mask": wm,
              "mean_b0": mask.astype(np.float32)}
    with ZipFile(directory / "asset.zip", "w") as archive:
        archive.writestr(ZipInfo("manifest.json"), json.dumps(manifest), ZIP_DEFLATED)
        archive.writestr(ZipInfo("regions.json"), json.dumps(regions), ZIP_DEFLATED)
        for name, array in arrays.items():
            data = io.BytesIO()
            np.save(data, array)
            archive.writestr(ZipInfo(f"{name}.npy"), data.getvalue(), ZIP_DEFLATED)


if __name__ == "__main__":
    main()
