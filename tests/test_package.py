import fabric_defect


def test_package_has_version():
    assert fabric_defect.__version__ == "0.1.0"


def test_labels_are_binary_and_ordered():
    assert fabric_defect.LABELS == ("normal", "defect")
