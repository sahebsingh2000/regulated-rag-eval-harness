import unittest
from regulated_rag.models import DocumentChunk, UserContext
from regulated_rag.pii_guard import redact_pii
from regulated_rag.rbac import AccessControlViolationError, assert_zero_leakage, filter_authorized_chunks


class TestRBACAndPII(unittest.TestCase):
    def setUp(self) -> None:
        self.chunks = [
            DocumentChunk(
                chunk_id="c1",
                doc_id="d1",
                tenant_id="tenant_a",
                allowed_roles=["analyst", "admin"],
                title="Public A",
                content="Tenant A analyst policy.",
            ),
            DocumentChunk(
                chunk_id="c2",
                doc_id="d2",
                tenant_id="tenant_a",
                allowed_roles=["admin"],
                title="Restricted A",
                content="Tenant A admin secret.",
            ),
            DocumentChunk(
                chunk_id="c3",
                doc_id="d3",
                tenant_id="tenant_b",
                allowed_roles=["analyst", "admin"],
                title="Public B",
                content="Tenant B analyst policy.",
            ),
        ]

    def test_tenant_and_role_filtering(self) -> None:
        user = UserContext(user_id="u1", tenant_id="tenant_a", role="analyst")
        allowed = filter_authorized_chunks(self.chunks, user)
        self.assertEqual([c.chunk_id for c in allowed], ["c1"])

    def test_post_retrieval_assertion_blocks_leakage(self) -> None:
        user = UserContext(user_id="u1", tenant_id="tenant_a", role="analyst")
        with self.assertRaises(AccessControlViolationError):
            assert_zero_leakage([self.chunks[1]], user)
        with self.assertRaises(AccessControlViolationError):
            assert_zero_leakage([self.chunks[2]], user)

    def test_pii_redaction_masks_sensitive_tokens(self) -> None:
        raw = "Contact jane@corp.com or +44-20-7946-0192, SSN 123-45-6789, PAN ABCDE1234F."
        cleaned, redacted = redact_pii(raw)
        self.assertTrue(redacted)
        self.assertNotIn("jane@corp.com", cleaned)
        self.assertNotIn("123-45-6789", cleaned)
        self.assertNotIn("ABCDE1234F", cleaned)
        self.assertIn("[REDACTED_EMAIL]", cleaned)
        self.assertIn("[REDACTED_SSN]", cleaned)
        self.assertIn("[REDACTED_PAN]", cleaned)


if __name__ == "__main__":
    unittest.main()
