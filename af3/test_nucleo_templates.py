"""Smoke-test C1' slots and a no-template control in one resident cf-af3 batch."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

SEQUENCE = "GGCGUACUGCCGUGGAAACACGGCAGUACGCC"
ORDER = ("plain", "one", "two", "plain", "other", "one", "two")


def template(spacing: float) -> dict[str, str]:
    """Two synthetic frames with the same coverage and different distances."""
    atoms = []
    for i, base in enumerate(SEQUENCE, 1):
        if i % 5:
            atoms.append(
                f"ATOM  {i:5d}  C1'   {base} A{i:4d}    {i * spacing:8.3f}{0:8.3f}{0:8.3f}  1.00  0.00           C"
            )
    return {"text": "\n".join(atoms) + "\nEND\n"}


def prepare(work: Path) -> None:
    a, b = template(2.5), template(6.0)
    job = {
        "name": "rna",
        "dialect": "alphafold3",
        "version": 2,
        "modelSeeds": [7],
        "sequences": [{"rna": {"id": "A", "sequence": SEQUENCE, "unpairedMsa": ""}}],
    }
    for name, slots in (("plain", []), ("one", [a]), ("two", [a, b]), ("other", [b])):
        body = {**job, "nucleo": {"templates": slots}} if slots else job
        (work / f"{name}.json").write_text(json.dumps(body))
    lines = [f"fold{i}.cif --job={name}.json --seed=7" for i, name in enumerate(ORDER)]
    (work / "jobs.txt").write_text("\n".join(lines) + "\n")


def coordinates(path: Path) -> list[tuple[float, ...]]:
    lines = path.read_text().splitlines()
    fields = [line for line in lines if line.startswith("_atom_site.")]
    columns = [fields.index("_atom_site.Cartn_" + k) for k in "xyz"]
    xyz = [tuple(float(row[j]) for j in columns) for line in lines if (row := line.split()) and row[0] == "ATOM"]
    if not xyz or not all(math.isfinite(x) for point in xyz for x in point):
        raise ValueError(f"{path.name} has missing or non-finite coordinates")
    return xyz


def check(work: Path) -> None:
    seen: dict[str, list[tuple[float, ...]]] = {}
    for i, name in enumerate(ORDER):
        xyz = coordinates(work / f"fold{i}.cif")
        if name in seen and xyz != seen[name]:
            raise ValueError(f"{name} changed on repeat in a warm batch")
        if name not in seen and xyz in seen.values():
            raise ValueError(f"{name} gave identical coordinates with different template inputs")
        seen[name] = xyz


def check_recovery(work: Path, command: list[str]) -> None:
    """Send malformed exports through the server's queue between two valid jobs."""
    reader = Path(command[0]).parent / "cpp/featurise/featurise"
    good = work / "input"
    subprocess.run(
        [str(reader), "af3-featurise", str(good), "--family=nucleo1", "--no-weights", "--job=two.json", "--seed=7"],
        cwd=work, check=True, timeout=60,
    )
    queue = work / "queue"
    queue.mkdir()
    errors = {
        "1": ("batch.rnaTemplates", "one to four slots"),
        "2": ("batch.rnaTemplate.1.mask", "mismatched RNA template input"),
        "3": ("batch.rnaTemplate.1.coords", "non-finite C1' coordinate"),
        "4": ("batch.rnaTemplate.1.mask", "binary C1' mask"),
    }
    for key in ("0", *errors, "5"):
        source = good
        if key in errors:
            source = work / f"bad{key}"
            shutil.copytree(good, source)
            index = source / "model.idx"
            lines = index.read_text().splitlines()
            (i,) = [i for i, line in enumerate(lines) if line.split()[1] == errors[key][0]]
            fields = lines[i].split()
            if key in ("1", "2"):
                fields[-1] = "1.5" if key == "1" else str(int(fields[-1]) - 1)
                lines[i] = " ".join(fields)
                index.write_text("\n".join(lines) + "\n")
            else:
                with (source / "model.bin").open("r+b") as f:
                    f.seek(int(fields[2]) * 4)
                    f.write(struct.pack("<f", math.nan if key == "3" else 0.5))
        (queue / f"{key}.job").write_text(f"{source}\n--seed=7\n--out={work}/served{key}.cif\n")
    (queue / "z.job").write_text("quit\n")
    subprocess.run([*command, f"--serve={queue}"], cwd=work, check=True, timeout=180)
    for key, (_, message) in errors.items():
        log = (queue / f"{key}.log").read_text()
        if (queue / f"{key}.done").read_text().strip() != "1" or message not in log or "trunk:" in log:
            raise ValueError(f"job {key} should have failed before the trunk ran\n{log}")
        if (work / f"served{key}.cif").exists():
            raise ValueError(f"invalid job {key} wrote a structure")
    for key in ("0", "5"):
        if (queue / f"{key}.done").read_text().strip() != "0":
            raise ValueError((queue / f"{key}.log").read_text())
        if coordinates(work / f"served{key}.cif") != coordinates(work / "fold2.cif"):
            raise ValueError(f"server changed the valid two-slot job {key}")


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights", type=Path, help="converted nucleo1 directory with RNA template weights")
    cli.add_argument("--plain", type=Path, help="also check the original unconditioned bundle")
    args = cli.parse_args()
    binary = Path(__file__).resolve().parents[1] / "cf-af3"
    common = [str(binary), "--model=nucleo1", "--steps=12", "--samples=1", "--recycles=1"]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        prepare(work)
        subprocess.run(
            [*common, f"--weights={args.weights.resolve()}", "--batch=jobs.txt"], check=True, cwd=work, timeout=300
        )
        check(work)
        check_recovery(work, [*common, f"--weights={args.weights.resolve()}"])
        if args.plain:
            plain = [*common, f"--weights={args.plain.resolve()}", "--seed=7"]
            subprocess.run([*plain, "--job=plain.json", "--out=base.cif"], check=True, cwd=work, timeout=120)
            if coordinates(work / "base.cif") != coordinates(work / "fold0.cif"):
                raise ValueError("no-template control changed with expanded weights")
            p = subprocess.run(
                [*plain, "--job=one.json", "--out=missing.cif"],
                check=False,
                capture_output=True,
                text=True,
                cwd=work,
                timeout=120,
            )
            if (
                not p.returncode
                or "no RNA template weights" not in p.stderr + p.stdout
                or (work / "missing.cif").exists()
            ):
                raise ValueError("a template job needs a bundle with RNA template weights")
    print("Nucleo template checks passed")


if __name__ == "__main__":
    main()
