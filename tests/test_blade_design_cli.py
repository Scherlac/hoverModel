import unittest

from blade_design_cli import (
    generate_profile_matrix,
    redistribute_matrix,
    resample_matrix,
    smooth_matrix,
)


class BladeDesignMatrixTests(unittest.TestCase):
    def test_resample_preserves_corners_without_transposing(self) -> None:
        source = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]

        result = resample_matrix(source, 3, 2)

        self.assertEqual(result[0][0], 1.0)
        self.assertEqual(result[0][-1], 3.0)
        self.assertEqual(result[-1][0], 4.0)
        self.assertEqual(result[-1][-1], 6.0)

    def test_smooth_selected_row_keeps_endpoints(self) -> None:
        source = [[0.0, 10.0, 0.0], [2.0, 2.0, 2.0]]

        result = smooth_matrix(source, "row", index=0)

        self.assertEqual(result, [[0.0, 5.0, 0.0], [2.0, 2.0, 2.0]])

    def test_redistribute_column_change(self) -> None:
        previous = [[0.0], [0.0], [0.0]]
        modified = [[3.0], [6.0], [9.0]]

        result = redistribute_matrix(previous, modified, "row")

        self.assertEqual(result, [[0.0], [3.0], [9.0]])

    def test_generate_profile_matrix_uses_weighted_terms(self) -> None:
        rows = [[1.0, 2.0], [3.0, 4.0]]
        columns = [[5.0, 6.0], [7.0, 8.0]]

        result = generate_profile_matrix(rows, columns, [2.0, 0.5], bias=1.0)

        self.assertEqual(result, [[17.0, 23.0], [43.0, 59.0]])


if __name__ == "__main__":
    unittest.main()
