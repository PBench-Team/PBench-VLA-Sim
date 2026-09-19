from __future__ import annotations

from tasks.desk01_v2.cli import _parser as desk01_parser
from tasks.microwave.cli import _build_collect_parser as microwave_collect_parser
from tasks.tic_tac_toe.cli import _build_parser as tic_tac_toe_parser
from tasks.toaster_v2.cli import _build_parser as toaster_parser


def test_collection_cli_cadence_defaults_remain_50_50() -> None:
    cases = (
        desk01_parser().parse_args(["collect", "--output-root", "out"]),
        microwave_collect_parser().parse_args(
            ["--dataset-root", "out", "--max-workers", "7"]
        ),
        tic_tac_toe_parser().parse_args(["collect", "--output-dir", "out"]),
        toaster_parser().parse_args(["collect", "--output-dir", "out"]),
    )

    for args in cases:
        assert args.expert_hz == 50
        assert args.dataset_fps == 50


def test_collection_cli_accepts_25_50_cadence() -> None:
    cases = (
        desk01_parser().parse_args(
            [
                "collect",
                "--output-root",
                "out",
                "--expert-hz",
                "25",
                "--dataset-fps",
                "50",
            ]
        ),
        microwave_collect_parser().parse_args(
            [
                "--dataset-root",
                "out",
                "--max-workers",
                "7",
                "--expert-hz",
                "25",
                "--dataset-fps",
                "50",
            ]
        ),
        tic_tac_toe_parser().parse_args(
            [
                "collect",
                "--output-dir",
                "out",
                "--expert-hz",
                "25",
                "--dataset-fps",
                "50",
            ]
        ),
        toaster_parser().parse_args(
            [
                "collect",
                "--output-dir",
                "out",
                "--expert-hz",
                "25",
                "--dataset-fps",
                "50",
            ]
        ),
    )

    for args in cases:
        assert args.expert_hz == 25
        assert args.dataset_fps == 50
