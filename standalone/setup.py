"""Build the bundled PCL extension against the installing Python interpreter."""
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class PCLBuild(build_ext):
    def build_extension(self, extension):
        """Configure the bundled CMake source and write the module into the wheel."""
        source = Path(__file__).resolve().parent / "native" / "pcl"
        build = Path(self.build_temp).resolve()
        target = Path(self.get_ext_fullpath(extension.name)).resolve().parent
        subprocess.run(["cmake", "-S", str(source), "-B", str(build),
                        "-DCMAKE_BUILD_TYPE=Release", f"-DPython_EXECUTABLE={sys.executable}",
                        f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={target}"], check=True)
        subprocess.run(["cmake", "--build", str(build), "--config", "Release"], check=True)


setup(ext_modules=[Extension("_wrist_pcl", sources=[])], cmdclass={"build_ext": PCLBuild})
