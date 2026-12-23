"""Everything is in pyproject.toml, except that a wheel holds a library for one platform.

`tools/build-wheel.sh` puts the library there and names the platform."""

import os

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel


class PlatformWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = "KIBAN_WHEEL_PLATFORM" not in os.environ

    def get_tag(self):
        platform = os.environ.get("KIBAN_WHEEL_PLATFORM")
        # Loaded with ctypes, so one wheel fits every Python 3.
        return ("py3", "none", platform) if platform else super().get_tag()


setup(cmdclass={"bdist_wheel": PlatformWheel})
