"""Typer CLI for editing blade-design matrices without transposing them."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import typer

app = typer.Typer(no_args_is_help=True, help=__doc__)


Matrix = list[list[float]]
Profile = list[list[float]]
SCAD_MATRIX_RE = r"(?ms)(^\s*{name}\s*=\s*)\[(.*?)\];"


def _validate_matrix(matrix: Matrix) -> Matrix:
    if not matrix or not matrix[0]:
        raise ValueError("matrix must contain at least one value")
    columns = len(matrix[0])
    if any(len(row) != columns for row in matrix):
        raise ValueError("matrix rows must all have the same length")
    return matrix


def _read_matrix(path: Path, matrix_name: str | None) -> tuple[str, Matrix]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        value: Any = json.loads(text)
        if not isinstance(value, list):
            raise ValueError("JSON input must contain a matrix array")
        return text, _validate_matrix(value)

    if not matrix_name:
        raise ValueError("--matrix is required when the input is not JSON")
    match = re.search(SCAD_MATRIX_RE.format(name=re.escape(matrix_name)), text)
    if not match:
        raise ValueError(f"matrix '{matrix_name}' was not found in {path}")
    rows = re.findall(r"\[([^\[\]]*)\]", match.group(2))
    matrix = [[float(value.strip()) for value in row.split(",") if value.strip()] for row in rows]
    return text, _validate_matrix(matrix)


def _format_value(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".") or "0"


def _write_matrix(
    path: Path,
    original_text: str,
    matrix: Matrix,
    matrix_name: str | None,
) -> None:
    _validate_matrix(matrix)
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
        return

    if not matrix_name:
        raise ValueError("--matrix is required when the output is not JSON")
    replacement = "[\n" + ",\n".join(
        "    [" + ", ".join(_format_value(value) for value in row) + "]"
        for row in matrix
    ) + "\n]"
    pattern = SCAD_MATRIX_RE.format(name=re.escape(matrix_name))
    updated, count = re.subn(pattern, rf"\g<1>{replacement};", original_text, count=1)
    if count != 1:
        raise ValueError(f"matrix '{matrix_name}' was not found in output document")
    path.write_text(updated, encoding="utf-8")


def _sample(matrix: Matrix, row_u: float, column_u: float) -> float:
    row_position = row_u * (len(matrix) - 1)
    column_position = column_u * (len(matrix[0]) - 1)
    row_0 = min(int(row_position), len(matrix) - 2)
    column_0 = min(int(column_position), len(matrix[0]) - 2)
    row_fraction = row_position - row_0
    column_fraction = column_position - column_0
    top = matrix[row_0][column_0] + (
        matrix[row_0][column_0 + 1] - matrix[row_0][column_0]
    ) * column_fraction
    bottom = matrix[row_0 + 1][column_0] + (
        matrix[row_0 + 1][column_0 + 1] - matrix[row_0 + 1][column_0]
    ) * column_fraction
    return top + (bottom - top) * row_fraction


def resample_matrix(matrix: Matrix, rows: int, columns: int) -> Matrix:
    if rows < 2 or columns < 2:
        raise ValueError("rows and columns must both be at least 2")
    return [
        [_sample(matrix, row / (rows - 1), column / (columns - 1)) for column in range(columns)]
        for row in range(rows)
    ]


def generate_profile_matrix(
    row_profiles: Profile,
    column_profiles: Profile,
    weights: list[float],
    bias: float = 0.0,
) -> Matrix:
    """Generate a matrix from weighted profile products.

    Each cell is ``bias + sum(weights[k] * row[i][k] * column[j][k])``.
    This is a sum of dot-product terms and does not transpose either axis.
    """
    if not row_profiles or not column_profiles or not weights:
        raise ValueError("profiles and weights must not be empty")
    terms = len(weights)
    if any(len(profile) != terms for profile in row_profiles):
        raise ValueError("every row profile must match the number of weights")
    if any(len(profile) != terms for profile in column_profiles):
        raise ValueError("every column profile must match the number of weights")
    return [
        [
            bias
            + sum(
                weights[term] * row_profile[term] * column_profile[term]
                for term in range(terms)
            )
            for column_profile in column_profiles
        ]
        for row_profile in row_profiles
    ]


def _read_profile_spec(path: Path) -> tuple[Profile, Profile, list[float], float]:
    value: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("profile spec must be a JSON object")
    try:
        row_profiles = value["row_profiles"]
        column_profiles = value["column_profiles"]
        weights = value["weights"]
    except KeyError as error:
        raise ValueError(f"profile spec is missing {error.args[0]}") from error
    bias = value.get("bias", 0.0)
    if not isinstance(row_profiles, list) or not isinstance(column_profiles, list):
        raise ValueError("row_profiles and column_profiles must be arrays")
    if not isinstance(weights, list):
        raise ValueError("weights must be an array")
    return row_profiles, column_profiles, weights, bias


def smooth_matrix(
    matrix: Matrix,
    axis: str,
    index: int | None = None,
    passes: int = 1,
    strength: float = 1.0,
) -> Matrix:
    _validate_matrix(matrix)
    if axis not in {"row", "column"}:
        raise ValueError("axis must be 'row' or 'column'")
    if passes < 1:
        raise ValueError("passes must be at least 1")
    if not 0 <= strength <= 1:
        raise ValueError("strength must be between 0 and 1")

    result = [row[:] for row in matrix]
    line_count = len(result) if axis == "row" else len(result[0])
    if index is not None and not 0 <= index < line_count:
        raise ValueError(f"index must be between 0 and {line_count - 1}")

    for _ in range(passes):
        source = [row[:] for row in result]
        selected = range(line_count) if index is None else [index]
        for line in selected:
            value_count = len(result[0]) if axis == "row" else len(result)
            for position in range(1, value_count - 1):
                if axis == "row":
                    previous = source[line][position - 1]
                    current = source[line][position]
                    following = source[line][position + 1]
                    result[line][position] = current + strength * (
                        (previous + 2 * current + following) / 4 - current
                    )
                else:
                    previous = source[position - 1][line]
                    current = source[position][line]
                    following = source[position + 1][line]
                    result[position][line] = current + strength * (
                        (previous + 2 * current + following) / 4 - current
                    )
    return result


def redistribute_matrix(
    previous: Matrix,
    modified: Matrix,
    axis: str,
    start: float = 0.0,
    end: float = 1.0,
) -> Matrix:
    _validate_matrix(previous)
    _validate_matrix(modified)
    if (len(previous), len(previous[0])) != (len(modified), len(modified[0])):
        raise ValueError("previous and modified matrices must have the same shape")
    if axis not in {"row", "column"}:
        raise ValueError("axis must be 'row' or 'column'")
    if not 0 <= start <= end <= 1:
        raise ValueError("start and end must satisfy 0 <= start <= end <= 1")

    count = len(previous) if axis == "row" else len(previous[0])
    result = [row[:] for row in previous]
    for position in range(count):
        coordinate = position / (count - 1)
        if coordinate <= start:
            weight = 0.0
        elif coordinate >= end:
            weight = 1.0
        else:
            weight = (coordinate - start) / (end - start)
        if axis == "row":
            for column in range(len(previous[0])):
                result[position][column] = previous[position][column] + weight * (
                    modified[position][column] - previous[position][column]
                )
        else:
            for row in range(len(previous)):
                result[row][position] = previous[row][position] + weight * (
                    modified[row][position] - previous[row][position]
                )
    return result


def _process_single(
    operation: str,
    input_path: Path,
    output_path: Path,
    matrix_name: str | None,
    transform: Any,
) -> None:
    original_text, matrix = _read_matrix(input_path, matrix_name)
    result = transform(matrix)
    _write_matrix(output_path, original_text, result, matrix_name)
    typer.echo(f"{operation}: wrote {output_path}")


@app.command()
def generate(
    spec: Path = typer.Option(..., "--spec", exists=True, readable=True),
    output_path: Path = typer.Option(..., "--output"),
    template: Path | None = typer.Option(
        None,
        "--template",
        exists=True,
        readable=True,
        help="Optional SCAD file to update instead of writing JSON.",
    ),
    matrix: str | None = typer.Option(None, "--matrix", help="SCAD variable name."),
) -> None:
    """Generate a matrix from weighted row/column profile products."""
    row_profiles, column_profiles, weights, bias = _read_profile_spec(spec)
    result = generate_profile_matrix(row_profiles, column_profiles, weights, bias)

    if template:
        original_text = template.read_text(encoding="utf-8")
        _write_matrix(output_path, original_text, result, matrix)
    else:
        if output_path.suffix.lower() != ".json":
            raise ValueError("--template is required when output is not JSON")
        output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    typer.echo(f"generate: wrote {output_path}")


@app.command()
def resample(
    input_path: Path = typer.Option(..., "--input", exists=True, readable=True),
    output_path: Path = typer.Option(..., "--output"),
    rows: int = typer.Option(..., min=2),
    columns: int = typer.Option(..., min=2),
    matrix: str | None = typer.Option(None, "--matrix", help="SCAD variable name."),
) -> None:
    """Reinterpolate a matrix to a new shape without transposing it."""
    _process_single(
        "resample",
        input_path,
        output_path,
        matrix,
        lambda values: resample_matrix(values, rows, columns),
    )


@app.command()
def smooth(
    input_path: Path = typer.Option(..., "--input", exists=True, readable=True),
    output_path: Path = typer.Option(..., "--output"),
    axis: str = typer.Option(..., "--axis", help="'row' smooths across columns; 'column' across rows."),
    index: int | None = typer.Option(None, "--index", help="Optional zero-based row or column."),
    passes: int = typer.Option(1, "--passes", min=1),
    strength: float = typer.Option(1.0, "--strength", min=0.0, max=1.0),
    matrix: str | None = typer.Option(None, "--matrix", help="SCAD variable name."),
) -> None:
    """Smooth every row/column or one selected row/column."""
    _process_single(
        "smooth",
        input_path,
        output_path,
        matrix,
        lambda values: smooth_matrix(values, axis, index, passes, strength),
    )


@app.command()
def redistribute(
    previous: Path = typer.Option(..., "--previous", exists=True, readable=True),
    modified: Path = typer.Option(..., "--modified", exists=True, readable=True),
    output_path: Path = typer.Option(..., "--output"),
    axis: str = typer.Option(..., "--axis", help="'row' distributes along rows; 'column' along columns."),
    start: float = typer.Option(0.0, "--start", min=0.0, max=1.0),
    end: float = typer.Option(1.0, "--end", min=0.0, max=1.0),
    matrix: str | None = typer.Option(None, "--matrix", help="SCAD variable name."),
) -> None:
    """Distribute the previous-to-modified change along one matrix axis."""
    previous_text, previous_matrix = _read_matrix(previous, matrix)
    _, modified_matrix = _read_matrix(modified, matrix)
    result = redistribute_matrix(previous_matrix, modified_matrix, axis, start, end)
    _write_matrix(output_path, previous_text, result, matrix)
    typer.echo(f"redistribute: wrote {output_path}")


if __name__ == "__main__":
    app()
