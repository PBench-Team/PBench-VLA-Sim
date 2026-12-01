from pathlib import Path

from tasks.tic_tac_toe.cli import _build_parser


def test_collection_cli_has_no_scene_version_or_preview_switch() -> None:
    args = _build_parser().parse_args(
        [
            "collect",
            "--output-dir",
            "out",
            "--split-manifest",
            "split.json",
        ]
    )
    assert not hasattr(args, "scene_version")
    assert not hasattr(args, "preview_every")
    assert not hasattr(args, "selection")
    assert args.output_dir == Path("out")
