"""Decompose and regenerate the blade parameter matrices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from blade_design_cli import Matrix, _write_matrix, generate_profile_matrix

ID = np.array([1.0, 1.0, 1.0, 1.0, 1.0])

CURRENT_MATRICES: dict[str, Matrix] = {
    "blade_angle_matrix_deg": [
        (np.array([22.0, 24.0, 26.0, 28.0, 30.0]) + 20.0*ID).tolist(),
        [4.4, 6.934, 9.247, 12.337, 14.649],
        [-5.856, -3.134, -0.412, 2.310, 5.032],
        [-13.101, -12.039, -10.977, -9.915, -8.853],
        [-21.030, -20.757, -20.485, -20.213, -19.941],
        [-29.329, -29.411, -29.493, -29.575, -29.657],
        [-38.0, -38.0, -38.0, -38.0, -38.0],
    ],
    "blade_thickness_matrix": [
        [0.900, 0.864, 0.828, 0.792, 0.756],
        [1.065, 1.022, 0.980, 0.937, 0.895],
        [1.181, 1.134, 1.087, 1.040, 0.993],
        [1.250, 1.200, 1.150, 1.100, 1.050],
        [1.181, 1.134, 1.087, 1.040, 0.993],
        [1.065, 1.022, 0.980, 0.937, 0.895],
        [0.900, 0.864, 0.828, 0.792, 0.756],
    ],
    "blade_v_offset_matrix": [
        [0.0, 0.0, 0.0, 0.0, 0.167],
        [0.0, 0.0, 0.0, 0.0, 0.100],
        [0.0, 0.0, 0.0, 0.0, 0.033],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ],
    "blade_w_offset_matrix": [[0.0] * 5 for _ in range(7)],
}


def build_combined_matrix(
    matrices: dict[str, Matrix],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Concatenate the 7x5 parameter matrices horizontally into one 7x20 matrix."""
    blocks: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    start = 0
    for name, matrix in matrices.items():
        values = np.asarray(matrix, dtype=float)
        scale = float(np.max(np.abs(values))) or 1.0
        blocks.append(values / scale)
        metadata.append(
            {"name": name, "start": start, "columns": values.shape[1], "scale": scale}
        )
        start += values.shape[1]
    combined = np.hstack(blocks)
    if combined.shape != (7, 20):
        raise ValueError(f"expected a 7x20 combined matrix, got {combined.shape}")
    return combined, metadata


def decompose_combined_matrix(
    combined: np.ndarray,
    metadata: list[dict[str, Any]],
    rank: int,
) -> dict[str, Any]:
    left, singular_values, right = np.linalg.svd(combined, full_matrices=False)
    rank = min(rank, len(singular_values))
    return {
        "format": 1,
        "source_shape": list(combined.shape),
        "rank": rank,
        "blocks": metadata,
        "row_profiles": left[:, :rank].tolist(),
        "weights": singular_values[:rank].tolist(),
        "column_profiles": right[:rank, :].T.tolist(),
    }


def reconstruct_combined_matrix(decomposition: dict[str, Any]) -> np.ndarray:
    combined = generate_profile_matrix(
        decomposition["row_profiles"],
        decomposition["column_profiles"],
        decomposition["weights"],
    )
    return np.asarray(combined, dtype=float)


def split_combined_matrix(decomposition: dict[str, Any]) -> dict[str, Matrix]:
    combined = reconstruct_combined_matrix(decomposition)
    matrices: dict[str, Matrix] = {}
    for block in decomposition["blocks"]:
        start = block["start"]
        end = start + block["columns"]
        matrices[block["name"]] = (
            combined[:, start:end] * block["scale"]
        ).tolist()
    return matrices


def write_decomposition(path: Path, decomposition: dict[str, Any]) -> None:
    path.write_text(json.dumps(decomposition, indent=2) + "\n", encoding="utf-8")


def read_decomposition(path: Path) -> dict[str, Any]:
    decomposition = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(decomposition, dict) or decomposition.get("format") != 1:
        raise ValueError("unsupported blade decomposition file")
    if decomposition.get("source_shape") != [7, 20]:
        raise ValueError("decomposition must describe a 7x20 combined matrix")
    return decomposition


def maximum_error(source: Matrix, generated: Matrix) -> float:
    return max(
        abs(source[row][column] - generated[row][column])
        for row in range(len(source))
        for column in range(len(source[0]))
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate blade matrices from weighted profile products."
    )
    parser.add_argument("--input", type=Path, default=Path("turbine.scad"))
    parser.add_argument("--output", type=Path, default=Path("turbine_generated.scad"))
    parser.add_argument(
        "--decomposition",
        type=Path,
        default=Path("blade_matrix_decomposition.json"),
        help="File to write, or an existing decomposition file to reload.",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=3,
        choices=range(1, 8),
        help="Number of profile terms to retain.",
    )
    args = parser.parse_args()

    if args.decomposition.exists():
        decomposition = read_decomposition(args.decomposition)
        if args.rank > decomposition["rank"]:
            raise ValueError(
                f"requested rank {args.rank} exceeds stored rank {decomposition['rank']}"
            )
        if args.rank != decomposition["rank"]:
            decomposition = {
                **decomposition,
                "rank": args.rank,
                "row_profiles": [
                    row[:args.rank] for row in decomposition["row_profiles"]
                ],
                "weights": decomposition["weights"][:args.rank],
                "column_profiles": [
                    row[:args.rank] for row in decomposition["column_profiles"]
                ],
            }
    else:
        combined, metadata = build_combined_matrix(CURRENT_MATRICES)
        decomposition = decompose_combined_matrix(combined, metadata, args.rank)
        write_decomposition(args.decomposition, decomposition)
        print(f"wrote decomposition: {args.decomposition}")

    generated_matrices = split_combined_matrix(decomposition)
    text = args.input.read_text(encoding="utf-8")
    for name, source in CURRENT_MATRICES.items():
        generated = generated_matrices[name]
        _write_matrix(args.output, text, generated, name)
        text = args.output.read_text(encoding="utf-8")
        print(f"{name}: max error = {maximum_error(source, generated):.3e}")


if __name__ == "__main__":
    main()
