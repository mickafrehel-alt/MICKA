"""Tests unitaires des outils de l'agent analyste de données."""

import asyncio

import pandas as pd
import pytest

from analyste_tools import aggregate_by, describe_columns, filter_rows, preview_rows, set_dataset
from mistralai import agents

CSV = """produit,region,prix,quantite,date
Clavier,Nord,29.9,10,2024-01-05
Souris,Sud,19.5,25,2024-01-06
Ecran,Nord,199.0,4,2024-01-10
Clavier,Sud,29.9,7,2024-02-01
Souris,Nord,19.5,30,2024-02-03
Ecran,Nord,199.0,6,2024-02-15
 Webcam ,Est,49.0,,2024-03-01
"""


@pytest.fixture()
def loaded():
    asyncio.run(set_dataset(CSV, "ventes.csv"))
    return "ventes.csv"


def test_set_dataset(loaded):
    result = asyncio.run(set_dataset(CSV, "ventes.csv"))
    assert result == {
        "file_name": "ventes.csv",
        "rows": 7,
        "columns": ["produit", "region", "prix", "quantite", "date"],
    }


def test_describe_columns(loaded):
    result = asyncio.run(describe_columns())
    assert result["file_name"] == "ventes.csv"
    assert result["columns"]["prix"]["mean"] == round((29.9 + 19.5 + 199.0 + 29.9 + 19.5 + 199.0 + 49.0) / 7, 4)
    assert result["columns"]["quantite"]["missing"] == 1
    assert result["columns"]["produit"]["top_values"]["Clavier"] == 2


def test_filter_rows_numeric(loaded):
    result = asyncio.run(filter_rows("prix", "gt", "100"))
    assert result["matching_rows"] == 2
    assert all(row["prix"] > 100 for row in result["preview"])


def test_filter_rows_contains_and_in(loaded):
    contains = asyncio.run(filter_rows("produit", "contains", "lav"))
    assert contains["matching_rows"] == 2
    in_list = asyncio.run(filter_rows("region", "in", ["Nord", "Est"]))
    assert in_list["matching_rows"] == 5


def test_filter_rows_nulls_and_unknown_column(loaded):
    nulls = asyncio.run(filter_rows("quantite", "is_null"))
    assert nulls["matching_rows"] == 1
    with pytest.raises(agents.ToolError, match="Colonne inconnue"):
        asyncio.run(filter_rows("inconnue", "eq", "x"))


def test_filter_rows_bad_value_for_numeric(loaded):
    with pytest.raises(agents.ToolError, match="doit être un nombre"):
        asyncio.run(filter_rows("prix", "gt", "beaucoup"))


def test_preview_rows(loaded):
    result = asyncio.run(preview_rows(offset=6, limit=5))
    assert result["total_rows"] == 7
    assert len(result["rows"]) == 1


def test_aggregate_by_count_only(loaded):
    result = asyncio.run(aggregate_by(["region"], ["count"]))
    by_region = {row["region"]: row["count"] for row in result["rows"]}
    assert by_region == {"Nord": 4, "Sud": 2, "Est": 1}


def test_aggregate_by_sum_and_mean(loaded):
    result = asyncio.run(aggregate_by(["produit"], ["sum", "mean"], value_column="quantite"))
    rows = {row["produit"]: row for row in result["rows"]}
    assert rows["Souris"]["sum"] == 55
    assert rows["Clavier"]["mean"] == 8.5


def test_aggregate_by_requires_value_column(loaded):
    with pytest.raises(agents.ToolError, match="value_column"):
        asyncio.run(aggregate_by(["region"], ["sum"]))


def test_no_dataset_loaded():
    agents_module_store = analyste_tools_module_store()
    agents_module_store.clear()
    with pytest.raises(agents.ToolError, match="Aucun fichier chargé"):
        asyncio.run(describe_columns())


def analyste_tools_module_store():
    from analyste_tools import _STORE

    return _STORE


def test_csv_parse_error():
    with pytest.raises(agents.ToolError, match="Impossible de lire"):
        asyncio.run(set_dataset('a,b\n"guillemet non fermé', "malforme.csv"))


def test_empty_csv():
    with pytest.raises(agents.ToolError, match="aucune donnée"):
        asyncio.run(set_dataset("a,b\n", "vide.csv"))


def test_session_isolation(loaded):
    from analyste_tools import _STORE

    ctx_other = agents.ToolCallbackContext(
        agents.CallbackSession(id="autre-session", turn_id="t1"), tool_call_id="c1"
    )
    with pytest.raises(agents.ToolError, match="Aucun fichier chargé"):
        asyncio.run(describe_columns(ctx_other))
    asyncio.run(set_dataset(ctx_other, "x,y\n1,2\n", "autre.csv"))
    assert isinstance(_STORE["autre-session"]["df"], pd.DataFrame)
