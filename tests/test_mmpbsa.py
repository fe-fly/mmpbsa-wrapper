"""Tests for mmpbsa_report.py."""

import csv
import os
import sys
import tempfile

import pytest

# Ensure the project root is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mmpbsa_report

# ---------------------------------------------------------------------------
# Fixtures: mock data files
# ---------------------------------------------------------------------------

MOCK_FINAL_RESULTS = """\
===============================================================================
GENERALIZED BORN:
===============================================================================

Complex:
Energy Component            Average    Std. Dev.   Std. Err. of Mean
-------------------------------------------------------------------------------
VDWAALS                   -60.1234      5.4321          0.5432
EEL                      -120.5678      8.7654          0.8765
EGB                       145.3456      6.5432          0.6543
ESURF                      -8.2345      1.2345          0.1234

G gas                    -180.6912     10.1234          1.0123
G solv                    137.1111      6.7890          0.6789

TOTAL                     -43.5801      7.8901          0.7890


Receptor:
Energy Component            Average    Std. Dev.   Std. Err. of Mean
-------------------------------------------------------------------------------
VDWAALS                   -30.0000      3.0000          0.3000
EEL                       -80.0000      5.0000          0.5000
EGB                       100.0000      4.0000          0.4000
ESURF                      -5.0000      1.0000          0.1000

G gas                    -110.0000      6.0000          0.6000
G solv                     95.0000      4.5000          0.4500

TOTAL                     -15.0000      5.0000          0.5000


Ligand:
Energy Component            Average    Std. Dev.   Std. Err. of Mean
-------------------------------------------------------------------------------
VDWAALS                   -10.0000      2.0000          0.2000
EEL                       -20.0000      3.0000          0.3000
EGB                        30.0000      2.5000          0.2500
ESURF                      -2.0000      0.5000          0.0500

G gas                     -30.0000      4.0000          0.4000
G solv                     28.0000      2.8000          0.2800

TOTAL                      -2.0000      3.0000          0.3000


Differences (Complex - Receptor - Ligand):
Energy Component            Average    Std. Dev.   Std. Err. of Mean
-------------------------------------------------------------------------------
DELTA VDWAALS              -45.1234      4.5678          0.4568
DELTA EEL                  -15.6789      3.4567          0.3457
DELTA EGB                   35.2345      5.6789          0.5679
DELTA ESURF                 -5.4321      1.2345          0.1235

DELTA G gas                -60.8023      5.6789          0.5679
DELTA G solv                29.8024      5.8901          0.5890

DELTA TOTAL                -31.0000      4.5678          0.4568
"""

MOCK_PER_RESIDUE = """\
Per-residue Decomposition:
Residue     Internal    van der Waals   Electrostatic   Polar Solvation   Non-Polar Solv.   TOTAL
ARG  50A     0.0000       -2.3456          -5.6789          4.3210           -0.5432        -4.2467
LEU  51A     0.0000       -3.4567          -0.1234          0.5678           -0.4321        -3.4444
ASP  52A     0.0000       -1.2345          -8.9012          6.7890           -0.3456        -3.6923
"""

MOCK_FRAME_DATA = """\
# Frame  VDWAALS  EEL  EGB  ESURF  TOTAL
1  -40.00  -10.00  30.00  -5.00  -25.00
2  -42.00  -12.00  32.00  -5.50  -27.50
3  -38.00  -14.00  28.00  -4.50  -28.50
4  -44.00  -16.00  34.00  -6.00  -32.00
5  -41.00  -11.00  31.00  -5.20  -26.20
"""


@pytest.fixture
def mock_results_dir(tmp_path):
    """Create a temporary directory with mock MMPBSA output files."""
    results_dir = tmp_path / "mmpbsa_run"
    results_dir.mkdir()

    # Write FINAL_RESULTS with embedded per-residue
    final_content = MOCK_FINAL_RESULTS + "\n" + MOCK_PER_RESIDUE
    (results_dir / "FINAL_RESULTS_MMPBSA.dat").write_text(final_content)

    # Write per-frame data
    (results_dir / "_MMPBSA_gb.dat").write_text(MOCK_FRAME_DATA)

    return results_dir


@pytest.fixture
def mock_results_dir_separate(tmp_path):
    """Create a temp dir with separate per-residue decomposition file."""
    results_dir = tmp_path / "mmpbsa_run2"
    results_dir.mkdir()

    (results_dir / "FINAL_RESULTS_MMPBSA.dat").write_text(MOCK_FINAL_RESULTS)
    (results_dir / "_MMPBSA_decomp_residue.dat").write_text(MOCK_PER_RESIDUE)
    (results_dir / "_MMPBSA_gb.dat").write_text(MOCK_FRAME_DATA)

    return results_dir


# ---------------------------------------------------------------------------
# Tests: parsing
# ---------------------------------------------------------------------------

class TestParseFinalResults:
    def test_sections_present(self, mock_results_dir):
        sections = mmpbsa_report.parse_final_results(str(mock_results_dir / "FINAL_RESULTS_MMPBSA.dat"))
        assert "complex" in sections
        assert "receptor" in sections
        assert "ligand" in sections
        assert "delta" in sections

    def test_complex_values(self, mock_results_dir):
        sections = mmpbsa_report.parse_final_results(str(mock_results_dir / "FINAL_RESULTS_MMPBSA.dat"))
        cx = sections["complex"]
        assert "VDWAALS" in cx
        avg, std, sem = cx["VDWAALS"]
        assert abs(avg - (-60.1234)) < 1e-4
        assert abs(std - 5.4321) < 1e-4
        assert abs(sem - 0.5432) < 1e-4

    def test_delta_total(self, mock_results_dir):
        sections = mmpbsa_report.parse_final_results(str(mock_results_dir / "FINAL_RESULTS_MMPBSA.dat"))
        delta = sections["delta"]
        assert "DELTA TOTAL" in delta
        avg, std, sem = delta["DELTA TOTAL"]
        assert abs(avg - (-31.0000)) < 1e-4
        assert abs(std - 4.5678) < 1e-4

    def test_delta_component_count(self, mock_results_dir):
        sections = mmpbsa_report.parse_final_results(str(mock_results_dir / "FINAL_RESULTS_MMPBSA.dat"))
        delta = sections["delta"]
        # Should have: DELTA VDWAALS, DELTA EEL, DELTA EGB, DELTA ESURF, DELTA G gas, DELTA G solv, DELTA TOTAL
        assert len(delta) >= 4


class TestParsePerResidue:
    def test_embedded_per_residue(self, mock_results_dir):
        residues, columns = mmpbsa_report.parse_per_residue_from_final(
            str(mock_results_dir / "FINAL_RESULTS_MMPBSA.dat")
        )
        assert len(residues) == 3
        assert residues[0]["Residue"] == "ARG  50A"
        assert abs(residues[0]["TOTAL"] - (-4.2467)) < 1e-4

    def test_separate_per_residue(self, mock_results_dir_separate):
        residues, columns = mmpbsa_report.parse_per_residue(
            str(mock_results_dir_separate / "_MMPBSA_decomp_residue.dat")
        )
        assert len(residues) == 3
        assert residues[1]["Residue"] == "LEU  51A"
        assert abs(residues[1]["TOTAL"] - (-3.4444)) < 1e-4

    def test_columns_parsed(self, mock_results_dir_separate):
        residues, columns = mmpbsa_report.parse_per_residue(
            str(mock_results_dir_separate / "_MMPBSA_decomp_residue.dat")
        )
        assert "Residue" in columns
        assert "TOTAL" in columns
        assert len(columns) == 7  # Residue + 6 energy columns


class TestParseFrameData:
    def test_frame_parsing(self, mock_results_dir):
        frames = mmpbsa_report.parse_frame_data(str(mock_results_dir))
        assert len(frames) == 5
        assert frames[0] == (1, -25.00)
        assert frames[4] == (5, -26.20)


# ---------------------------------------------------------------------------
# Tests: full pipeline via CLI
# ---------------------------------------------------------------------------

class TestFullPipeline:
    def test_embedded_per_residue_pipeline(self, mock_results_dir, tmp_path):
        output_dir = str(tmp_path / "report_out")
        mmpbsa_report.main(["--results-dir", str(mock_results_dir), "--output", output_dir])

        # Check summary.csv
        csv_path = os.path.join(output_dir, "summary.csv")
        assert os.path.exists(csv_path)
        with open(csv_path) as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
        # Should have rows for complex, receptor, ligand, delta
        sections_found = set(r["Section"] for r in rows)
        assert sections_found == {"complex", "receptor", "ligand", "delta"}

        # Check delta TOTAL value in CSV
        delta_total = [r for r in rows if r["Section"] == "delta" and r["Component"] == "DELTA TOTAL"]
        assert len(delta_total) == 1
        assert abs(float(delta_total[0]["Average"]) - (-31.0)) < 1e-4

        # Check plots exist
        plots_dir = os.path.join(output_dir, "plots")
        assert os.path.isdir(plots_dir)
        assert os.path.exists(os.path.join(plots_dir, "energy_components.png"))
        assert os.path.exists(os.path.join(plots_dir, "per_residue_heatmap.png"))
        assert os.path.exists(os.path.join(plots_dir, "per_residue_total.png"))
        assert os.path.exists(os.path.join(plots_dir, "convergence.png"))

        # Check report.html
        html_path = os.path.join(output_dir, "report.html")
        assert os.path.exists(html_path)
        with open(html_path) as fh:
            html = fh.read()
        assert "MM/PBSA" in html
        assert "DELTA TOTAL" in html
        assert "base64" in html  # embedded images

    def test_separate_per_residue_pipeline(self, mock_results_dir_separate, tmp_path):
        output_dir = str(tmp_path / "report_out2")
        mmpbsa_report.main(["--results-dir", str(mock_results_dir_separate), "--output", output_dir])

        assert os.path.exists(os.path.join(output_dir, "summary.csv"))
        assert os.path.exists(os.path.join(output_dir, "report.html"))
        assert os.path.exists(os.path.join(output_dir, "plots", "energy_components.png"))
        assert os.path.exists(os.path.join(output_dir, "plots", "per_residue_heatmap.png"))
        assert os.path.exists(os.path.join(output_dir, "plots", "convergence.png"))

    def test_no_per_residue(self, tmp_path):
        """Test pipeline works even without per-residue data."""
        results_dir = tmp_path / "no_residue"
        results_dir.mkdir()
        (results_dir / "FINAL_RESULTS_MMPBSA.dat").write_text(MOCK_FINAL_RESULTS)

        output_dir = str(tmp_path / "report_no_res")
        mmpbsa_report.main(["--results-dir", str(results_dir), "--output", output_dir])

        assert os.path.exists(os.path.join(output_dir, "summary.csv"))
        assert os.path.exists(os.path.join(output_dir, "report.html"))
        assert os.path.exists(os.path.join(output_dir, "plots", "energy_components.png"))
        # No per-residue plots
        assert not os.path.exists(os.path.join(output_dir, "plots", "per_residue_heatmap.png"))

    def test_missing_results_file(self, tmp_path):
        """Test that missing FINAL_RESULTS file causes exit."""
        results_dir = tmp_path / "empty"
        results_dir.mkdir()
        with pytest.raises(SystemExit):
            mmpbsa_report.main(["--results-dir", str(results_dir), "--output", str(tmp_path / "out")])


# ---------------------------------------------------------------------------
# Tests: plot file sizes (sanity check)
# ---------------------------------------------------------------------------

class TestPlotGeneration:
    def test_energy_bar_plot(self, tmp_path):
        delta = {
            "DELTA VDWAALS": (-45.0, 4.5, 0.45),
            "DELTA EEL": (-15.0, 3.4, 0.34),
            "DELTA EGB": (35.0, 5.6, 0.56),
            "DELTA TOTAL": (-31.0, 4.5, 0.45),
        }
        p = str(tmp_path / "bar.png")
        mmpbsa_report.plot_energy_bar(delta, p)
        assert os.path.exists(p)
        assert os.path.getsize(p) > 1000  # non-trivial PNG

    def test_convergence_plot(self, tmp_path):
        frames = [(i, -25 + i * 0.5) for i in range(1, 21)]
        p = str(tmp_path / "conv.png")
        mmpbsa_report.plot_convergence(frames, p)
        assert os.path.exists(p)
        assert os.path.getsize(p) > 1000
