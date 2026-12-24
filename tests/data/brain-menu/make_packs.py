"""Generate the small pack fixtures with the locked reader and writer installed."""
from pathlib import Path

import dmipy_sim as sim
from dmipy_replay import envelope_of
from dmipy_replay.replay.container import write_safetensors
from dmipy_sim.replay.bank import build_replay_pack


def main():
    directory = Path(__file__).parent
    envelope = envelope_of("connectome_2", B0_list=(3.0,), rho2_max=1e-4)
    shapes = {
        "cylinder": sim.Cylinder(radius=1e-6, orientation=(0.0, 0.0, 1.0)),
        "sphere": sim.Sphere(radius=5.05e-6),
    }
    for name, shape in shapes.items():
        walk = sim.walk(sim.spec.spec_of(shape), 32, 0.1, diffusivity=2e-9, seed=18,
                        K=256, require_gpu=False, envelope=envelope)
        build_replay_pack(walk, id=f"test/brain-{name}", license="CC0-1.0", citation="Synthetic brain replay fixture",
                          K=256, out_path=str(directory / f"{name}.rpk"))
    write_safetensors(directory / "legacy.rpk", {}, {"rpk": '{"walk_params":{"n_t":1001}}'})


if __name__ == "__main__":
    main()
