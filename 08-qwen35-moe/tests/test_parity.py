"""Check the pinned 35B and optional 0.8B GGUF against llama.cpp golden IDs."""
import argparse
from pathlib import Path
import subprocess


PROMPT = "Name the capital of France."
INPUT = [248045, 846, 198, 657, 279, 6511, 314, 9338,
         13, 248046, 198, 248045, 74455, 198, 248068, 198]
MOE = [90700, 8340, 25, 271, 16, 13, 220, 2972,
       27382, 1386, 279, 6007, 3296, 64700, 561, 1156]
DENSE = [90700, 8340, 25, 271, 16, 13, 220, 2972,
         2014, 53983, 279, 5952, 64700, 561, 1156, 369]
MOE_NO_THINK = [760, 6511, 314, 9338, 369, 2972, 57590, 159034,
                271, 46162, 303, 279, 9897, 81183, 919, 314]


def check(executable, model, gpu, expected, expected_input=INPUT, options=()):
    cmd = [executable, "-m", str(model), "-p", PROMPT, *options]

    def ids(*args):
        return list(map(int, subprocess.check_output(cmd + list(args)).split()))

    inputs = ids("--tokenize")
    assert inputs == expected_input, (inputs, expected_input)
    output = ids("--gpu", str(gpu), "--tokens", "-n", str(len(expected)))
    assert output == expected, (output, expected)
    print(f"{model.name}: matched {len(inputs)} input and {len(output)} output IDs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable")
    parser.add_argument("moe", type=Path)
    parser.add_argument("--dense", type=Path)
    parser.add_argument("--gpu", type=int, required=True)
    cfg = parser.parse_args()
    check(cfg.executable, cfg.moe, cfg.gpu, MOE)
    check(cfg.executable, cfg.moe, cfg.gpu, MOE_NO_THINK,
          INPUT[:-1] + [271, 248069, 271], ("--no-think",))
    if cfg.dense is not None:
        check(cfg.executable, cfg.dense, cfg.gpu, DENSE)
