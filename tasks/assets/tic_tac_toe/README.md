# Tic-Tac-Toe Board Asset

[English](README.md) | [中文](README.zh-CN.md)

This directory stores the 3×3 grid board mesh used by the `tic_tac_toe` simulation task.

## Asset Inventory

| Asset | File | Description |
| --- | --- | --- |
| Board | `raw/tic_tac_toe_board.stl` | Binary STL visual mesh |

Geometric bounds, triangle count, and SHA-256 checksum are pinned in [`manifest.json`](manifest.json).

## Units & Visual Conventions

The STL vertex AABB spans `0.2 × 0.2 × 0.018 m` (exported directly in meters), so runtime MJCF loading uses `scale="1 1 1"` rather than the `0.001` millimeter-to-meter scale used by `desk` assets. The board is rendered with a gray material defined in the task scene XML.

## Piece Reuse

Black and white pieces reuse the shared `30 mm` cube mesh from `../desk/raw/cube.stl` with two material instances (black and white) in [`tasks/tic_tac_toe/`](../../tic_tac_toe/README.md), avoiding duplicate STL geometry.

## License

Released under the repository's [Apache-2.0 License](../../../LICENSE).
