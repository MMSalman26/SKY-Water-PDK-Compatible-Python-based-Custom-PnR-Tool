"""Build the optional C++ kernels (pnr_tool._pnr_native).

The extension is optional: if pybind11 or a C++ compiler is missing, the
install still succeeds and pnr_tool falls back to pure Python.
"""

import sys

from setuptools import setup
from setuptools.command.build_ext import build_ext


class OptionalBuildExt(build_ext):
    def run(self):
        try:
            super().run()
        except Exception as exc:  # pragma: no cover
            print(f"WARNING: native kernels not built ({exc}); using pure Python.")

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as exc:  # pragma: no cover
            print(f"WARNING: could not build {ext.name} ({exc}); using pure Python.")


def _ext_modules():
    try:
        from pybind11.setup_helpers import Pybind11Extension
    except Exception:
        print("WARNING: pybind11 not installed; native kernels skipped (pure Python).")
        return []
    if sys.platform == "win32":
        args = ["/O2", "/fp:precise"]
    else:
        args = ["-O3", "-ffp-contract=off", "-fno-fast-math"]
    return [
        Pybind11Extension(
            "pnr_tool._pnr_native",
            ["pnr_tool/native/_pnr_native.cpp"],
            cxx_std=17,
            extra_compile_args=args,
            optional=True,
        ),
        Pybind11Extension(
            "pnr_tool._pnr_droute",
            ["pnr_tool/native/_droute.cpp"],
            cxx_std=17,
            extra_compile_args=args,
            optional=True,
        ),
    ]


setup(ext_modules=_ext_modules(), cmdclass={"build_ext": OptionalBuildExt})
