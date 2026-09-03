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


def test_s2_cli_uses_frozen_split_by_default() -> None:
    args = _build_parser().parse_args(["s2", "--output-dir", "out"])
    assert args.split_manifest == Path(
        "tasks/tic_tac_toe/data/v1_split_seed42.json"
    )
    assert args.workers == 4


def test_collect_all_cli_defaults_to_four_parallel_shards() -> None:
    args = _build_parser().parse_args(
        [
            "collect-all",
            "--output-dir",
            "dataset",
            "--shard-root",
            "shards",
        ]
    )
    assert args.output_dir == Path("dataset")
    assert args.shard_root == Path("shards")
    assert args.num_shards == 4
    assert args.workers == 4
