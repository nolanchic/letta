"""Schema-level regression tests for the Tool update path.

These tests intentionally do not touch the database — they lock in the Pydantic
serialization contract that the PATCH /tools handler relies on. See
``tests/managers/test_tool_manager.py`` for the DB-backed end-to-end regression
test covering the same fix (#3302).
"""

from letta.schemas.tool import ToolUpdate


def test_tool_update_omits_parallel_execution_when_unset():
    """Regression test for #3302: omitting enable_parallel_execution on a PATCH must not
    serialize it, so the existing DB value is not silently overwritten."""
    # When the client PATCHes only the description, the field is unset.
    update = ToolUpdate(description="updated description")

    dumped = update.model_dump(to_orm=True, exclude_none=True)

    # The omitted field must NOT appear in the update payload.
    assert "enable_parallel_execution" not in dumped
    # Sanity: the field the client did send is present.
    assert dumped["description"] == "updated description"


def test_tool_update_preserves_parallel_execution_when_explicitly_set():
    """Companion to the #3302 regression test: an explicit value (True or False) must still flow through."""
    for explicit_value in (True, False):
        update = ToolUpdate(enable_parallel_execution=explicit_value)
        dumped = update.model_dump(to_orm=True, exclude_none=True)
        assert dumped["enable_parallel_execution"] is explicit_value


def test_tool_update_parallel_execution_symmetric_with_default_requires_approval():
    """Both optional bools on ToolUpdate should behave the same way under exclude_none=True
    (this is the asymmetry that caused #3302)."""
    for field_name in ("enable_parallel_execution", "default_requires_approval"):
        omitted = ToolUpdate(description="x").model_dump(to_orm=True, exclude_none=True)
        assert field_name not in omitted, f"{field_name} leaked into payload when omitted"
