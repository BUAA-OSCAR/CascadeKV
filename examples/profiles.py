"""Constraints shared by the service generator and benchmark launchers."""

SPDK_READ_QD = 4


def validate_tp(tp):
    if type(tp) is not int or tp not in (1, 2, 4, 8):
        raise ValueError("CascadeKV requires TP 1, 2, 4 or 8")
