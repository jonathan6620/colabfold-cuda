"""Build the SM 8.9 or SM 12.0 normalization kernels offline from pinned local packages."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tempfile

COMMON = {
    "libcue_ops.so": "50b8ced14cfadf7bdb1df0258c1cc7236e7f9938f6d1cba8d8fa2a2742ff569c",
    "run_fmha.h": "ee5eb67534096d7ec16c72c1ecc9953f5b76e827e999cbb787a798d38f07a1fd",
}

# These pairs were generated separately and checked with the native launcher.
# Require a known layout, symbol and launch size for each precompiled kernel.
NORMALIZATION = {
    89: {
        "norm0.cubin": "3916c58199f5e3661fe6fa1377021dc6be87fbf7c10901f7e0e77ac0ed89c0c0",
        "norm3.cubin": "83b787abb4bb31c569ca967678deda5275dfbc573620d08a1c13f9680b32358b",
    },
    120: {
        "norm0.cubin": "7904dcf65fa8f97039676199193e823349acd3b45be30e4c14066a2d9c9c03ce",
        "norm3.cubin": "9735a34839fbdc5feed5a47ec8ccfdb416f9a39a3001daad9af4f7f13b2d5230",
    },
}


def no_torch() -> None:
    if "torch" in sys.modules or importlib.util.find_spec("torch") is not None:
        raise RuntimeError("Run in isolation without PyTorch on the import path")


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Different file {path.name}")


def build(source: Path, arch: int) -> None:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    if triton.__version__ != "3.4.0":
        raise ValueError("Expected Triton 3.4.0")
    verify(source, "0177348734ebf2aafef3b1242ed798c51d04a9479ffa42c155b518f6ebb6a61f")
    spec = importlib.util.spec_from_file_location("cue_norm_check", source)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    fn = mod.layer_norm_transpose_forward_kernel
    for layout in (0, 3):
        types = [
            "*bf16",
            "*fp32",
            "*fp32",
            "*bf16",
            "*fp32",
            "*fp32",
            "constexpr",
            "i32",
        ] + ["constexpr"] * 7
        signature = dict(zip(fn.arg_names, types, strict=True))
        constants = dict(
            B=1,
            D=128,
            EPS=1e-5,
            TILE_N=64,
            TILE_D=64,
            ELEMENTWISE_AFFINE=True,
            LAYOUT=layout,
            NEEDS_INT64=False,
        )
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(6)}
        src = ASTSource(fn=fn, signature=signature, constexprs=constants, attrs=attrs)
        kernel = triton.compile(
            src,
            target=GPUTarget("cuda", arch, 32),
            options=dict(num_warps=8, num_stages=2),
        )
        no_torch()
        if (
            kernel.metadata.name,
            kernel.metadata.shared,
            kernel.metadata.num_warps,
        ) != ("layer_norm_transpose_forward_kernel", {0: 16896, 3: 33280}[layout], 8):
            raise ValueError("Incompatible normalization kernel")
        with Path(f"norm{layout}.cubin").open("xb") as out:
            out.write(kernel.asm["cubin"])
        print(
            layout,
            kernel.metadata.name,
            kernel.metadata.shared,
            kernel.metadata.num_warps,
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "packages",
        type=Path,
        help="Directory with triton/ and cuequivariance_ops/ from the pinned wheels",
    )
    p.add_argument("out", type=Path, help="New backend directory")
    p.add_argument("--arch", type=int, choices=sorted(NORMALIZATION), default=89)
    args = p.parse_args()
    hashes = COMMON | NORMALIZATION[args.arch]
    if not (sys.flags.isolated and sys.flags.no_site):
        p.error("Run with python3 -IBS")
    no_torch()
    site = args.packages.resolve()
    out = args.out.resolve()
    if out.exists() or not out.parent.is_dir():
        p.error("Output must be a new directory under an existing parent")
    root = site / "cuequivariance_ops"
    lib = root / "lib/libcue_ops.so"
    header = root / "equivariance/run_fmha.h"
    for file in (lib, header):
        verify(file, hashes[file.name])
    with tempfile.TemporaryDirectory(dir=out.parent) as wd:
        work = Path(wd)
        # Make exactly one installed package importable, even on a host
        # where the compiler and other packages share a site directory.
        allowed = work / "modules"
        allowed.mkdir()
        # Triton discovers the CUDA backend via its package entry points.
        metadata = "triton-3.4.0.dist-info"
        (allowed / metadata).symlink_to(site / metadata, target_is_directory=True)
        sys.path.insert(0, str(allowed))
        no_torch()
        os.environ.update(
            TRITON_CACHE_DIR=str(work / "cache"),
            CUDA_VISIBLE_DEVICES="-1",
            TRITON_DISABLE_LINE_INFO="1",
        )
        before = Path.cwd()
        try:
            os.chdir(work)
            # Load only Triton. Keep the rest of the installed packages hidden.
            spec = importlib.util.spec_from_file_location(
                "triton", site / "triton/__init__.py"
            )
            if not spec or not spec.loader:
                raise RuntimeError("Triton package not found")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            no_torch()
            build(root / "triton/fused_layer_norm_triton.py", args.arch)
        finally:
            os.chdir(before)
        no_torch()
        dest = work / "backend"
        dest.mkdir()
        for path in (lib, header, work / "norm0.cubin", work / "norm3.cubin"):
            shutil.copyfile(path, dest / path.name)
            verify(dest / path.name, hashes[path.name])
        dest.rename(out)
    print(
        "Four backend files verified. PyTorch was unavailable throughout compilation."
    )


if __name__ == "__main__":
    main()
