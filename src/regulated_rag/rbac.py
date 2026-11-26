from typing import Iterable, List
from .models import DocumentChunk, UserContext


class AccessControlViolationError(PermissionError):
    """Raised when a post-retrieval security assertion detects unauthorized data."""


def filter_authorized_chunks(
    chunks: Iterable[DocumentChunk], user: UserContext
) -> List[DocumentChunk]:
    """Pre-retrieval filter: strictly enforce tenant_id and role membership."""
    authorized: List[DocumentChunk] = []
    user_role = user.role.strip().lower()
    for chunk in chunks:
        allowed = {r.strip().lower() for r in chunk.allowed_roles}
        if chunk.tenant_id == user.tenant_id and user_role in allowed:
            authorized.append(chunk)
    return authorized


def assert_zero_leakage(chunks: Iterable[DocumentChunk], user: UserContext) -> None:
    """Defense-in-depth post-retrieval assertion before synthesis."""
    user_role = user.role.strip().lower()
    for chunk in chunks:
        allowed = {r.strip().lower() for r in chunk.allowed_roles}
        if chunk.tenant_id != user.tenant_id or user_role not in allowed:
            raise AccessControlViolationError(
                f"RBAC violation: chunk={chunk.chunk_id} tenant={chunk.tenant_id} "
                f"not permitted for user={user.user_id} tenant={user.tenant_id} role={user.role}"
            )
