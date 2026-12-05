"""Phase 09 tests verifying FastAPI endpoints, Workbench HTML, stress sweeps, and API latency."""

import time
from datetime import timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient
from src.api.app import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as tc:
        yield tc


def test_workbench_html_health_presets_and_calibration_report(client: TestClient) -> None:
    html_res = client.get("/")
    assert html_res.status_code == 200
    assert "Illiquid Bond Valuation" in html_res.text
    assert "#F6F4EF" in html_res.text

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    presets = client.get("/presets")
    assert presets.status_code == 200
    assert len(presets.json()["presets"]) == 4

    report = client.get("/calibration-report")
    assert report.status_code == 200
    rep_json = report.json()
    assert len(rep_json["model_comparison"]) == 5
    assert len(rep_json["stratum_breakdown_90"]) >= 6


def test_valuate_stress_sweep_shock_and_matured_bond_error(client: TestClient) -> None:
    preset_req = client.get("/presets").json()["presets"][1]["request"]

    # Base valuation vs +75 bps parallel sovereign shock
    r_base = client.post("/valuate", json={"request": preset_req, "curve_shock_bps": 0.0})
    r_shock = client.post("/valuate", json={"request": preset_req, "curve_shock_bps": 75.0})
    assert r_base.status_code == 200
    assert r_shock.status_code == 200

    p_base = r_base.json()
    p_shock = r_shock.json()
    assert p_shock["point_yield"] > p_base["point_yield"] + 0.005
    assert p_shock["point_clean_price"] < p_base["point_clean_price"]

    # Stress sweep must show strictly increasing width from 1d -> 180d staleness
    sweep_res = client.post("/stress-test", json={"request": preset_req, "curve_shock_bps": 0.0})
    assert sweep_res.status_code == 200
    widths = [pt["width_90_bps"] for pt in sweep_res.json()["points"]]
    assert all(w1 < w2 for w1, w2 in zip(widths, widths[1:], strict=False))

    # Batch valuation endpoint
    batch_res = client.post("/valuate/batch", json=[preset_req, preset_req])
    assert batch_res.status_code == 200
    assert batch_res.json()["count"] == 2

    # Matured bond returns clean HTTP 422
    matured_req = {**preset_req, "bond": {**preset_req["bond"], "maturity_date": preset_req["as_of_date"]}}
    bad_res = client.post("/valuate", json={"request": matured_req, "curve_shock_bps": 0.0})
    assert bad_res.status_code == 422

    # API single-bond latency over ASGI TestClient (warm-up + p50/p95 gates)
    for _ in range(3):
        client.post("/valuate", json={"request": preset_req, "curve_shock_bps": 0.0})

    lat_ms = []
    for _ in range(25):
        t0 = time.perf_counter()
        res = client.post("/valuate", json={"request": preset_req, "curve_shock_bps": 0.0})
        assert res.status_code == 200
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.percentile(lat_ms, 50)) < 35.0
    assert float(np.percentile(lat_ms, 95)) < 80.0
    assert isinstance(timedelta(days=1), timedelta)
