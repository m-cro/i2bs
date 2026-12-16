from setuptools import Extension, setup

setup(
    ext_modules=[
        Extension(
            "i2bs._native",
            sources=["i2bs/_native.c"],
            extra_compile_args=["-O3"],
        )
    ]
)
