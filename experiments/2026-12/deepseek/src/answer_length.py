"""Length policy for the optional single-question CLI."""
import re


def count_chars(text):
    return len("".join(text.split()))


def bounded_answer(generate, verify, tries=3):
    """Return valid body, verification label and attempted lengths, or no body."""
    hint = ("请用中文直接回答本次问题，目标300字，尽量在280至320字之间，最少150字，最多400字。"
            "标点和引文计入字数，空白不计。先回应困惑，结合给定八部经典中的相关义理，"
            "说明与现实处境的联系，给出具体可行的建议。引用原句只用独立一行"
            "《经名》原文：“逐字原句”，没把握就不用引文。证据不足要坦诚说明。"
            "不重复凑字，不编造情节，不输出字数说明。")
    best = None
    lengths = []
    for _ in range(tries):
        body = generate(hint).strip()
        n = count_chars(body)
        lengths.append(n)
        label = verify(body)
        if label is None:
            reason = "引文无法核实，请去除不确定的引文，重新作答。"
        elif not re.search(r'[。！？!?][”」』）]*$', body):
            reason = "末句未完整结束，请重新组织并完整收尾。"
        elif 150 <= n <= 400:
            if best is None or abs(300 - n) < best[0]:
                best = (abs(300 - n), body, label)
            if 280 <= n <= 320:
                break
            reason = "请精简枝节，保留完整的义理解释和建议。" if n > 320 else "请补充问题中具体细节与义理之间的联系，或示范一句可用的话。"
        elif n < 150:
            reason = "回答太短，补充义理解释、具体做法及适用边界。"
        else:
            reason = "回答超长，请删去重复开场和次要例子，保留完整结尾。"
        hint += f"上次尝试共{n}字。{reason}请重新生成完整回答。"
    return (best[1], best[2], lengths) if best else (None, None, lengths)
