"""Phase 2: a language model writes these queries, so none of them may block the database or read something else."""

import threading

import pytest

from app.agent.sql_tool import LiveSQLInventoryTool
from app.agent.tools import Caller, ToolError, available_tools

ENDLESS = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT x FROM c"
SLOW = "SELECT count(*) FROM " + ", ".join(f"service_inventory t{i}" for i in range(16))

# One comparison of long texts is a single step for SQLite, so the time check does not run in between.
SLOW_LIKE = (
    "SELECT count(*) FROM service_inventory a, service_inventory b, service_inventory c "
    "WHERE a.region||hex(zeroblob(49000)) LIKE '%'||hex(zeroblob(24000))||'1'"
)


@pytest.mark.parametrize("sql", [f"SELECT count(*) FROM ({ENDLESS})", SLOW, "SELECT hex(zeroblob(900000000))", SLOW_LIKE])
def test_no_query_can_block_the_database(sql):
    tool = LiveSQLInventoryTool(max_seconds=0.3)
    errors = []

    def run():
        try:
            tool.execute_readonly_sql(sql)
        except ValueError as error:
            errors.append(str(error))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(5)
    assert not thread.is_alive(), "the query still runs"
    assert errors
    assert tool.execute_readonly_sql("SELECT count(*) AS n FROM service_inventory")["rows"] == [{"n": 4}]


@pytest.mark.parametrize("sql", ["SELECT name FROM sqlite_master", "SELECT * FROM pragma_table_info('service_inventory')"])
def test_a_query_reads_only_the_two_tables(sql):
    with pytest.raises(ValueError, match="service_inventory"):
        LiveSQLInventoryTool().execute_readonly_sql(sql)


def test_an_unknown_column_is_named_so_that_the_caller_can_correct_it():
    with pytest.raises(ValueError, match="no such column: nodes"):
        LiveSQLInventoryTool().execute_readonly_sql("SELECT nodes FROM service_inventory")


def test_joins_and_aggregates_still_work():
    rows = LiveSQLInventoryTool().execute_readonly_sql(
        "SELECT region, sum(active_nodes) AS nodes FROM service_inventory s "
        "JOIN active_incidents i ON i.service_name = s.service_name GROUP BY region"
    )["rows"]
    assert rows == [{"region": "eu-central-1", "nodes": 20}]


def test_a_result_that_does_not_fit_into_the_prompt_is_refused():
    tool = available_tools(Caller(), True)["query_inventory"]
    with pytest.raises(ToolError, match="too long"):
        tool.run(tool.arguments(sql="SELECT hex(zeroblob(2000)) AS x FROM service_inventory"), Caller(), [])
