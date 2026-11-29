import pde_blocks


def test_package_is_installed():
    assert isinstance(pde_blocks.__version__, str)
