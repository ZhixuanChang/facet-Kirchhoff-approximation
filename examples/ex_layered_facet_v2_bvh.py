"""Switch CUDA visibility algorithms/scopes for finite rigid-cylinder S."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.layered_v2_cpp_validation.bvh_cases import make_bvh_case
from tools.layered_v2_cpp_validation.bvh_acceptance import run_acquisition


def main():
    output = ROOT/"examples/results/cuda_v2_bvh_example"
    output.mkdir(parents=True, exist_ok=True)
    weights = np.array([.7+.2j, -.1+.4j])
    for two in (False, True):
        scene, record, policy = make_bvh_case(two=two)
        for scope in ("target", "scene"):
            for algorithm in ("auto", "brute_force", "bvh"):
                result = run_acquisition(scene, record, policy, algorithm, scope, weights)
                name = f"{'two' if two else 'single'}-{scope}-{algorithm}"
                np.savez_compressed(output/(name+".npz"), H_sc=result["H_sc"], D_sc=result["D_sc"],
                                    frequencies=result["frequencies"], time=result["time"])
                print(name, result["stats"]["visibility"]["resolved_algorithm"], result["timings"])


if __name__ == "__main__":
    main()
