"""Explicit, additive MUSA kernel build; importing or training never invokes mcc."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ABI_VERSION = 1
SOURCE = Path(__file__).resolve().parent / 'musa_kernels' / 'source_order.cu'


def source_digest():
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()


def build(output, arch='mp_31', compiler=None):
    output = Path(output).resolve()
    if arch != 'mp_31':
        raise ValueError('DYNAMIGHT_MUSA_ARCH_UNVALIDATED: only mp_31 is supported')
    compiler = Path(compiler or Path(os.environ.get('MUSA_HOME', '/usr/local/musa')) / 'bin' / 'mcc').resolve()
    if not compiler.is_file():
        raise RuntimeError('DYNAMIGHT_MUSA_COMPILER_MISSING: specify --compiler')
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError('DYNAMIGHT_MUSA_BUILD_DIRECTORY_NOT_EMPTY: use a fresh output directory')
    library = output / 'source_order.so'
    command = [str(compiler), '-x', 'musa', '-O2', '-fno-fast-math', '-ffp-contract=off',
               '--offload-arch=' + arch, '-shared', '-fPIC', str(SOURCE), '-lmusart', '-o', str(library)]
    version = subprocess.run([str(compiler), '--version'], capture_output=True, text=True, check=True, timeout=30)
    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    for name, text in (('compiler.stdout', result.stdout), ('compiler.stderr', result.stderr)):
        with (output / name).open('x') as file:
            file.write(text)
    result.check_returncode()
    manifest = {'abi_version': ABI_VERSION, 'source_sha256': source_digest(), 'arch': arch,
                'compiler': str(compiler), 'compiler_version': version.stdout + version.stderr,
                'command': command, 'library': 'source_order.so',
                'library_sha256': hashlib.sha256(library.read_bytes()).hexdigest()}
    with (output / 'manifest.json').open('x') as file:
        json.dump(manifest, file, indent=2)
        file.write('\n')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arch', default='mp_31')
    parser.add_argument('--compiler')
    args = parser.parse_args()
    print(json.dumps(build(args.output, args.arch, args.compiler), indent=2))
