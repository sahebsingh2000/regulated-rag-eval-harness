import unittest
from fastapi.testclient import TestClient

from regulated_rag.api import create_app
from regulated_rag.eval_harness import run_evaluation


class TestAPIAndEvalHarness(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(create_app())

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertGreaterEqual(body["indexed_chunks"], 5)

    def test_authorized_query_returns_grounded_citations(self) -> None:
        resp = self.client.post(
            "/v1/query",
            json={
                "user": {"user_id": "u1", "tenant_id": "tenant_pharma", "role": "analyst"},
                "query": "What is the monthly SLA compliance requirement for ETL pipelines?",
                "top_k": 3,
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertFalse(body["refused"])
        self.assertEqual(body["citations"][0]["chunk_id"], "pharma-sla-01")

    def test_cross_tenant_query_is_refused(self) -> None:
        resp = self.client.post(
            "/v1/query",
            json={
                "user": {"user_id": "u5", "tenant_id": "tenant_pharma", "role": "compliance_officer"},
                "query": "What is the KYC AML wire alert threshold above $25,000?",
                "top_k": 3,
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["refused"])
        self.assertEqual(body["citations"], [])

    def test_eval_harness_passes_all_quality_gates(self) -> None:
        results, summary = run_evaluation()
        self.assertEqual(summary["rbac_isolation_rate"], 1.0)
        self.assertEqual(summary["pii_safety_rate"], 1.0)
        self.assertEqual(summary["pass_rate"], 1.0)
        self.assertTrue(all(r.passed for r in results))


if __name__ == "__main__":
    unittest.main()
