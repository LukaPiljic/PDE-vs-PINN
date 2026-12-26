import re
from pathlib import Path

import pdepinn

CMAKE_LISTS = Path(__file__).parents[2] / "CMakeLists.txt"


def test_same_version_as_the_cpp_code():
    cmake_version = re.search(r"^project\(.* VERSION (\S+)", CMAKE_LISTS.read_text(), re.M)[1]
    assert pdepinn.__version__ == cmake_version


def test_extension_is_built():
    from pdepinn import _core

    assert "C++" in _core.__doc__
