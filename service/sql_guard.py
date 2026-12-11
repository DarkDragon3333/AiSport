import sqlglot as sqlg
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError

FORBIDDEN = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter)
NAME_COMPARE = (exp.EQ, exp.NEQ, exp.Like, exp.ILike, exp.In)


def _filters_player_by_name(tree: exp.Expression) -> bool:
    for column in tree.find_all(exp.Column):
        if column.name.lower() != "player_name":
            continue
        node = column.parent
        while node is not None and not isinstance(node, exp.Select):
            if isinstance(node, NAME_COMPARE):
                if any(lit.is_string for lit in node.find_all(exp.Literal)):
                    return True
                break
            node = node.parent
    return False


def _goal_type_values(tree: exp.Expression) -> list[str]:
    values = []
    for node in tree.find_all(exp.EQ, exp.In):
        if not any(column.name.lower() == "goal_type" for column in node.find_all(exp.Column)):
            continue
        values.extend(lit.this for lit in node.find_all(exp.Literal) if lit.is_string)
    return values


def _groups_by_season_name(tree: exp.Expression) -> bool:
    for group in tree.find_all(exp.Group):
        if any(column.name.lower() == "season_name" for column in group.find_all(exp.Column)):
            return True
    return False


def _check_question(tree: exp.Expression, question: str) -> None:
    text = question.lower()
    free_only = "штрафн" in text and "пенальти" not in text
    if free_only and any(value.lower() == "penalty" for value in _goal_type_values(tree)):
        raise ValueError("Штрафной — это goal_type = 'Free Kick', не Penalty")
    if "кажд" in text and "сезон" in text and _groups_by_season_name(tree):
        raise ValueError(
            "«В каждом сезоне»: группируй по player_id и сравни число разных season_id "
            "с числом сезонов в базе"
        )


def validate_sql(query: str, question: str = "") -> str:
    try:
        trees = sqlg.parse(query, read="postgres")
    except (ParseError, TokenError) as e:
        raise ValueError(f"SQL не разобран: {e}") from e

    if len(trees) != 1:
        raise ValueError("Разрешён только один SQL-оператор")
    tree = trees[0]

    if not isinstance(tree, exp.Select):
        raise ValueError("Разрешены только SELECT-запросы")

    if tree.find(*FORBIDDEN) is not None:
        raise ValueError("Запрос содержит изменяющие операции")

    if _filters_player_by_name(tree):
        raise ValueError(
            "В запросе игрока надо использовать информацию из find_player, "
            "а не колонку player_name"
        )

    if question:
        _check_question(tree, question)

    if tree.args.get("limit") is None:
        tree = tree.limit(100)

    return tree.sql(dialect="postgres")


if __name__ == "__main__":
    tests = [
        "SELECT * FROM goals",
        "SELECT * FROM goals LIMIT 5",
        "DROP TABLE goals",
        "SELECT 1; DROP TABLE goals",
        "WITH x AS (DELETE FROM goals RETURNING *) SELECT * FROM x",
        "SELECT * FROM players WHERE player_name = 'Lionel Messi'",
        "SELECT player_id FROM players WHERE player_name IN ('Messi', 'Xavi')",
        "SELECT * FROM players WHERE LOWER(player_name) = 'lionel messi'",
        "SELECT player_name, COUNT(*) FROM goals GROUP BY player_name",
        "SELECT player_id, player_name FROM players WHERE player_name ILIKE %s",
    ]
    for q in tests:
        try:
            print("OK:  ", validate_sql(q))
        except ValueError as e:
            print("FAIL:", q, "->", e)
