import pdepinn


def test_version_is_a_string():
    assert isinstance(pdepinn.__version__, str)
    assert pdepinn.__version__


def test_extension_is_built():
    from pdepinn import _core

    assert "C++" in _core.__doc__
