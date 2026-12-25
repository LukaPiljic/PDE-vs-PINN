import pdepinn


def test_version_is_a_string():
    assert isinstance(pdepinn.__version__, str)
    assert pdepinn.__version__
