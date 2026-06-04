"""Unit tests for IoU calculation."""

from utils.geometry import iou


def test_iou_identical_boxes() -> None:
    box = (10, 10, 50, 50)
    assert iou(box, box) == 1.0


def test_iou_no_overlap() -> None:
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_iou_partial_overlap() -> None:
    a = (0, 0, 10, 10)
    b = (5, 5, 15, 15)
    result = iou(a, b)
    assert 0.0 < result < 1.0
