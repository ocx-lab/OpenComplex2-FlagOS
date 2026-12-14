"""Mark wheels that bundle the prebuilt AscendC libraries as platform specific."""

from pathlib import Path

from setuptools import Distribution, setup


class OC2Distribution(Distribution):
    def has_ext_modules(self):
        libraries = Path(__file__).parent / "src/opencomplex2/ascend/lib"
        return super().has_ext_modules() or any(libraries.glob("*.so"))


setup(distclass=OC2Distribution)
