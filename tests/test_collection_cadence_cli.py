from __future__ import annotations

import pytest

from tasks.collection.cli import _parser as unified_parser
from tasks.desk01_v2.cli import _parser as desk01_parser
from tasks.microwave.cli import _build_collect_parser as microwave_collect_parser
from tasks.tic_tac_toe.cli import _build_parser as tic_tac_toe_parser
from tasks.toaster_v2.cli import _build_parser as toaster_parser

CASES = (
    (desk01_parser, ["collect", "--output-root", "out"]),
    (microwave_collect_parser, ["--dataset-root", "out", "--max-workers", "7"]),
    (tic_tac_toe_parser, ["collect", "--output-dir", "out"]),
    (toaster_parser, ["collect", "--output-dir", "out"]),
    (unified_parser, ["collect", "--output-root", "out"]),
)


@pytest.mark.parametrize(("parser", "argv"), CASES)
def test_collection_cli_has_no_rate_options(parser, argv) -> None:
    args = parser().parse_args(argv)
    assert not hasattr(args, "expert_hz")
    assert not hasattr(args, "dataset_fps")
    with pytest.raises(SystemExit):
        parser().parse_args([*argv, "--dataset-fps", "30"])
