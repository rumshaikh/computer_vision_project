# from distutils.core import setup
# from distutils.extension import Extension
from setuptools import setup
from setuptools import Extension
from Cython.Distutils import build_ext
import numpy
# from Cython.Build import cythonize


""" 
## Setup `.venv` using conda's `cv_proj` and install all the dependencies using `pip install -r requirements.txt`

## Now run `python setup_Unix.py build_ext` without the `--inplace` flag

If the above command fails with error `g++ failed`
1. Run these commands to check if the necessary libraries are installed
```
dpkg -l | grep glfw
dpkg -l | grep assimp
```

2. If the libraries are not installed, install those libraries using
```
sudo apt-get install libglfw3-dev
sudo apt-get install libassimp-dev
```

3. Look for those libraries in the system
```
ldconfig -v
```

4. It should output something like this
```
/usr/local/lib
/lib/x86_64-linux-gnu
  libglfw.so.3 -> libglfw.so.3.3
  libassimp.so.5 -> libassimp.so.5.0.0
```

5. Update the `library_dirs` according to the paths found in the output of `ldconfig -v`
```
library_dirs=["../lib", "/usr/local/lib", "/lib/x86_64-linux-gnu"],
```

## Run the AOS script: `python AOS_integrator.py`

If the execution fails with the error `cv2` is not defined, do the following
1. Remove `.venv`: `rm -rf .venv`
2. Install `opencv_python` using the command: `pip install opencv-python==4.5.5.64`
3. Check if the library has been installed correctly using python REPL: `python`
4. Run this command to check if the library has been installed: `import cv2`
5. If the command fails to run, delete the `.venv` and start over again
6. If the command succeeds (no error), exit from REPL using `exit()`
7. Install the dependencies: `pip install -r requirements.txt`
8. Run the AOS script
"""

# ext = Extension('glesLFR', sources=["glesLFRPyth.pyx","src\glesLFR.cpp","src\LFGenerator.cpp","src\stb_image.cpp","src\glad.c"], language="c++",)
# setup(name="glesLFR", ext_modules = cythonize([ext]),cmdclass = {'build_ext': build_ext})
ext_modules = [
    Extension(
        "pyaos",
        sources=[
            "pyaos.pyx",
            "../src/AOS.cpp",
            "../src/glad.c",
            "../src/image.cpp",
            "../src/utils.cpp",
            "../src/gl_utils.cpp",
        ],
        libraries=["glfw", "assimp"],
        include_dirs=[numpy.get_include(), "../include"],
        library_dirs=["../lib", "/usr/local/lib", "/lib/x86_64-linux-gnu"],
        language="c++",
        extra_compile_args=[
            "-Wall",
            "-std=c++17",
            "-ggdb",
            "-lpthread",
            "-I../include/",
            "-L../lib/",
        ],
    )
]


# Building
setup(
    name="pyaos",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
