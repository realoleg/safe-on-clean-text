import pandas as pd
import pytest
from conftest import REPO, requires_prepared_data

from safe_on_clean_text.reliability import reliability_report

PREDICTIONS = REPO / "results/runs/dreaddit/distilbert/seed_42/predictions.csv.gz"
N = 5
pytestmark = requires_prepared_data


@pytest.fixture(scope="module")
def report_dir(tmp_path_factory):
    output = tmp_path_factory.mktemp("reliability")
    reliability_report(PREDICTIONS, output, str(REPO / "configs/dreaddit.yaml"), n_replicates=N)
    return output


def test_report_lists_the_headline_metrics(report_dir):
    report = pd.read_csv(report_dir / "report.csv")
    m0 = report[(report["condition"] == "clean") & (report["method"] == "M0") & (report["alpha"] == 0.1)].set_index(
        "metric"
    )
    assert set(m0.index) == {
        "coverage",
        "c0",
        "c1",
        "c1_below_band",
        "workload_per_1000_pi=0.1",
        "uncertainty_referrals_per_1000_pi=0.1",
    }
    assert 0.85 <= m0.loc["coverage", "value"] <= 0.95
