"""Scripted single-cube expert and v1 dataset collection."""


def execute_pick_place(*args, **kwargs):
    from tasks.tic_tac_toe.expert.probe import execute_pick_place as implementation

    return implementation(*args, **kwargs)

__all__ = ["execute_pick_place"]
