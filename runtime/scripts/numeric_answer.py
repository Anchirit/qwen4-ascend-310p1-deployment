# SPDX-License-Identifier: Apache-2.0
"""Opt-in Qwen4 single-line completion for unsigned integers and CSV of digits."""


def numeric_prompt(question: str, *, multiple: bool = False) -> str:
    """Prepare a raw prompt for a question that does not already have an answer cue."""
    if not question.strip():
        raise ValueError("Missing question")
    shape = ("只输出按顺序排列的数字串，保留前导零，用英文逗号分隔，不加空格。"
             if multiple else "只输出最终数字，保留编号的前导零。")
    return question + shape + "\n答案："


def numeric_stops() -> list[str]:
    """Pass to completions as stop. Do not use with free text or multiline tasks."""
    return ["\n", "。"]


def numeric_options(encode):
    """Use both scheduler-visible token stops and text stops for merged separators."""
    stops = numeric_stops()
    ids = []
    for text in [*stops, "\n\n"]:
        tokens = encode(text, False)
        if len(tokens) == 1:
            ids.append(tokens[0])
    return dict(stop=stops, stop_token_ids=ids)


def numeric_question(question: str, *, multiple: bool = False) -> str:
    """Pass the result as the user message. Do not use for free text or decimals."""
    if not question.strip():
        raise ValueError("Missing question")
    shape = ("按题目要求的顺序输出数字串，各项之间只用一个英文逗号连接，逗号后不能有空格。"
             "格式示例：12,34,56" if multiple else
             "只输出最终结果的一串阿拉伯数字。如需计算，请在内部完成")
    return (question + "【输出要求】" + shape +
            "。保留编号的前导零。不要写“答案”、空格、算式、解释或 Markdown。输出完立即结束。")


def after_blank(question, budget, choice, options, *, multiple=False):
    """Try chat once after a single leading separator. Never retry a non-empty answer."""
    ids = choice.get("token_ids")
    if (choice.get("finish_reason") != "stop" or choice.get("text") != ""
            or not ids or len(ids) != 1 or budget <= 1
            or ids[0] not in options["stop_token_ids"] or choice.get("stop_reason") != ids[0]):
        return None
    return numeric_question(question, multiple=multiple), budget - 1
