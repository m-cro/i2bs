from setuptools import Extension, setup

setup(
    ext_modules=[
        Extension(
            "i2bs._native",
            sources=["i2bs/_native.c"],
            extra_compile_args=["-O3", "-fopenmp-simd"],  # vectorized float sums (no OpenMP runtime)
            # The C code uses pthreads, so it doesn't build with MSVC (Windows). If it
            # fails to compile, install without it; the package falls back to pure Python.
            optional=True,
        )
    ]
)
