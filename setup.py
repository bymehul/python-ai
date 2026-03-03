from setuptools import Extension, setup
from Cython.Build import cythonize
import numpy as np

extra_compile_args = [
    "-O3",
    "-march=native",
    "-fopenmp",
]
extra_link_args = [
    "-fopenmp",
]

extensions = [
    Extension(
        "model",
        ["model.pyx"],
        include_dirs=[np.get_include()],
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
    )
]

setup(
    ext_modules=cythonize(
        extensions,
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "nonecheck": False,
            "cdivision": True,
        },
    )
)
