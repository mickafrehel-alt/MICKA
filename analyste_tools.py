"""Outils fixes de l'agent analyste de données.

Le modèle ne peut accéder aux données qu'à travers ces fonctions typées et
bornées : aucune exécution de code arbitraire, aucun accès direct au DataFrame.
Le jeu de données est stocké en mémoire par session.
"""

from __future__ import annotations

import io
from typing import Annotated, Literal

import pandas as pd
from pydantic import Field

from mistralai import agents

_STORE: dict[str, dict] = {}

_MAX_ROWS = 1_000_000

PreviewLimit = Annotated[
    int,
    Field(ge=1, le=50, description="Nombre maximum de lignes à renvoyer (entre 1 et 50)."),
]

Aggregation = Literal["count", "sum", "mean", "median", "min", "max", "nunique", "std"]

FilterOperator = Literal[
    "eq", "ne", "gt", "ge", "lt", "le", "contains", "in", "is_null", "not_null"
]


def _session_id(ctx: agents.ToolCallbackContext | None) -> str:
    return ctx.session.id if ctx is not None else "local"


def _dataset(ctx: agents.ToolCallbackContext) -> tuple[pd.DataFrame, str]:
    entry = _STORE.get(_session_id(ctx))
    if entry is None:
        raise agents.ToolError(
            "Aucun fichier chargé pour cette conversation. Retrouvez le fichier dans le "
            "Google Drive de l'utilisateur avec le connecteur Google Drive (recherche par "
            "nom), récupérez son contenu, puis appelez set_dataset."
        )
    return entry["df"], entry["file_name"]


def _py(value: object) -> object:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value


def _rows(df: pd.DataFrame, limit: int) -> list[dict]:
    return [
        {str(col): _py(val) for col, val in row.items()}
        for row in df.head(limit).to_dict(orient="records")
    ]


def _column(df: pd.DataFrame, name: str) -> pd.Series:
    if name not in df.columns:
        raise agents.ToolError(
            f"Colonne inconnue '{name}'. Colonnes disponibles : {', '.join(map(str, df.columns))}."
        )
    return df[name]


def _numeric_value(series: pd.Series, column: str, value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise agents.ToolError(
            f"La colonne '{column}' est numérique : la valeur de comparaison doit être un nombre, "
            f"pas '{value}'."
        ) from exc


def _mask(series: pd.Series, column: str, operator: str, value: object) -> pd.Series:
    numeric = pd.api.types.is_numeric_dtype(series)
    if operator == "is_null":
        return series.isna()
    if operator == "not_null":
        return series.notna()
    if value is None:
        raise agents.ToolError(f"L'opérateur '{operator}' exige une valeur.")
    if operator == "in":
        if not isinstance(value, list) or not value:
            raise agents.ToolError("L'opérateur 'in' exige une liste non vide de valeurs.")
        return series.astype(str).isin([str(v) for v in value])
    if not isinstance(value, str):
        value = str(value)
    if operator in ("gt", "ge", "lt", "le"):
        reference = _numeric_value(series, column, value) if numeric else value
        if not numeric and not pd.api.types.is_datetime64_any_dtype(series):
            raise agents.ToolError(
                f"Les comparaisons d'ordre ne s'appliquent qu'aux colonnes numériques ; "
                f"'{column}' est de type {series.dtype}."
            )
        if pd.api.types.is_datetime64_any_dtype(series):
            reference = pd.to_datetime(value)
        return {
            "gt": series > reference,
            "ge": series >= reference,
            "lt": series < reference,
            "le": series <= reference,
        }[operator]
    if operator == "eq":
        return series.astype(str) == value if not numeric else series == _numeric_value(series, column, value)
    if operator == "ne":
        return series.astype(str) != value if not numeric else series != _numeric_value(series, column, value)
    if operator == "contains":
        return series.astype(str).str.contains(value, case=False, regex=False, na=False)
    raise agents.ToolError(f"Opérateur inconnu : '{operator}'.")


@agents.tool(model_access="direct")
async def set_dataset(
    ctx: agents.ToolCallbackContext,
    /,
    csv_text: Annotated[
        str,
        Field(description="Contenu textuel complet du fichier CSV, tel que renvoyé par le connecteur Google Drive."),
    ],
    file_name: Annotated[
        str, Field(description="Nom du fichier, cité comme source dans les réponses.")
    ],
) -> dict:
    """Charge un fichier CSV comme jeu de données de la conversation. À appeler après avoir récupéré le contenu du fichier via le connecteur Google Drive ; remplace le jeu de données précédent."""
    try:
        df = pd.read_csv(io.StringIO(csv_text))
    except Exception as exc:
        raise agents.ToolError(
            f"Impossible de lire ce contenu comme CSV ({exc.__class__.__name__}). "
            "Demandez le fichier au format CSV brut (export ou téléchargement), pas un binaire."
        ) from exc
    if df.empty:
        raise agents.ToolError("Le CSV ne contient aucune donnée exploitable.")
    if len(df) > _MAX_ROWS:
        raise agents.ToolError(
            f"Le fichier contient {len(df):,} lignes : la limite est de {_MAX_ROWS:,}. "
            "Demandez un extrait ou un fichier filtré.".replace(",", " ")
        )
    _STORE[_session_id(ctx)] = {"df": df, "file_name": file_name}
    return {
        "file_name": file_name,
        "rows": int(len(df)),
        "columns": [str(col) for col in df.columns],
    }


@agents.tool(model_access="direct")
async def describe_columns(ctx: agents.ToolCallbackContext, /) -> dict:
    """Décrive les colonnes du fichier chargé : type détecté, valeurs manquantes et distinctes, et statistiques (min, max, moyenne, médiane) pour les colonnes numériques ou valeurs les plus fréquentes pour les autres."""
    df, file_name = _dataset(ctx)
    columns: dict[str, dict] = {}
    for col in df.columns:
        series = df[col]
        info = {
            "dtype": str(series.dtype),
            "non_null": int(series.notna().sum()),
            "missing": int(series.isna().sum()),
            "unique": int(series.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(series):
            info.update(
                {
                    "min": _py(series.min()),
                    "max": _py(series.max()),
                    "mean": round(float(series.mean()), 4) if series.notna().any() else None,
                    "median": _py(series.median()),
                }
            )
        else:
            top = series.value_counts(dropna=True).head(3)
            info["top_values"] = {str(k): int(v) for k, v in top.items()}
        columns[str(col)] = info
    return {"file_name": file_name, "rows": int(len(df)), "columns": columns}


@agents.tool(model_access="direct")
async def filter_rows(
    ctx: agents.ToolCallbackContext,
    /,
    column: Annotated[str, Field(description="Nom exact de la colonne à filtrer.")],
    operator: Annotated[
        FilterOperator,
        Field(
            description=(
                "eq (égal), ne (différent), gt, ge, lt, le (comparaisons numériques), "
                "contains (contient, insensible à la casse), in (valeur dans une liste), "
                "is_null, not_null."
            )
        ),
    ],
    value: Annotated[
        str | list[str] | None,
        Field(
            description=(
                "Valeur de comparaison ; une liste pour 'in'. Ignoré pour is_null et not_null."
            )
        ),
    ] = None,
    limit: PreviewLimit = 20,
) -> dict:
    """Filtre les lignes du fichier chargé selon une condition et renvoie le nombre total de lignes correspondantes plus un aperçu des premières lignes. Ne modifie jamais les données."""
    df, file_name = _dataset(ctx)
    series = _column(df, column)
    mask = _mask(series, column, operator, value)
    matching = df[mask]
    return {
        "file_name": file_name,
        "filter": {"column": column, "operator": operator, "value": value},
        "matching_rows": int(len(matching)),
        "total_rows": int(len(df)),
        "preview_rows": min(limit, len(matching)),
        "preview": _rows(matching, limit),
        "note": "Aperçu tronqué : seul le nombre de lignes est complet." if len(matching) > limit else None,
    }


@agents.tool(model_access="direct")
async def preview_rows(
    ctx: agents.ToolCallbackContext,
    /,
    offset: Annotated[int, Field(ge=0, description="Nombre de lignes à sauter.")] = 0,
    limit: PreviewLimit = 10,
) -> dict:
    """Affiche un extrait des lignes du fichier chargé, à partir d'un offset."""
    df, file_name = _dataset(ctx)
    window = df.iloc[offset : offset + limit]
    return {
        "file_name": file_name,
        "total_rows": int(len(df)),
        "offset": offset,
        "rows": _rows(window, limit),
    }


@agents.tool(model_access="direct")
async def aggregate_by(
    ctx: agents.ToolCallbackContext,
    /,
    group_by: Annotated[
        list[str], Field(description="Une ou plusieurs colonnes de regroupement.")
    ],
    aggregations: Annotated[
        list[Aggregation],
        Field(description="Agrégats à calculer : count, sum, mean, median, min, max, nunique, std."),
    ],
    value_column: Annotated[
        str | None,
        Field(
            description=(
                "Colonne à agréger. Laisser vide (None) pour un simple comptage de lignes "
                "par groupe ; obligatoire pour les autres agrégats."
            )
        ),
    ] = None,
    limit: Annotated[int, Field(ge=1, le=200, description="Nombre maximum de groupes renvoyés.")] = 50,
) -> dict:
    """Calcule des agrégats par groupe sur le fichier chargé (somme, moyenne, médiane, min, max, comptage, valeurs distinctes, écart-type) et renvoie le tableau résultat, trié par le premier agrégat décroissant."""
    df, file_name = _dataset(ctx)
    for col in group_by:
        _column(df, col)
    if value_column is not None:
        _column(df, value_column)
    non_count = [agg for agg in aggregations if agg != "count"]
    if non_count and value_column is None:
        raise agents.ToolError(
            "Les agrégats autres que 'count' exigent une value_column. "
            "Pour un simple comptage par groupe, demandez uniquement ['count']."
        )
    if value_column is None:
        grouped = df.groupby(list(group_by), dropna=False).size().rename("count")
        result = grouped.reset_index()
        sort_column = "count"
    else:
        result = (
            df.groupby(list(group_by), dropna=False)[value_column]
            .agg(list(aggregations))
            .reset_index()
        )
        sort_column = aggregations[0] if aggregations else None
    if sort_column and sort_column in result.columns:
        result = result.sort_values(sort_column, ascending=False)
    total_groups = int(len(result))
    return {
        "file_name": file_name,
        "group_by": group_by,
        "value_column": value_column,
        "total_groups": total_groups,
        "groups_shown": min(limit, total_groups),
        "rows": _rows(result, limit),
        "note": (
            f"Résultat tronqué aux {limit} premiers groupes sur {total_groups}."
            if total_groups > limit
            else None
        ),
    }
