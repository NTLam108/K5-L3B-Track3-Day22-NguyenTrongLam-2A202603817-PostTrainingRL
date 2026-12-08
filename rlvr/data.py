"""Split tasks and calibrate offline group sampling."""

import copy
import json
import math

from rlvr.prompting import prompt_hash

_DIGITS = "0123456789"
_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


# ---------------------------------------------------------------------------
# Fingerprint
# ---------------------------------------------------------------------------

def _tokenize(expr: str) -> list[tuple[str, object]]:
    """Tách token: ("num", int), ("op", "+-*"), ("lp", "("), ("rp", ")")."""
    tokens: list[tuple[str, object]] = []
    i, n = 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
        elif ch in _DIGITS:
            j = i
            while j < n and expr[j] in _DIGITS:
                j += 1
            tokens.append(("num", int(expr[i:j])))
            i = j
        elif ch in "+-*":
            # Dấu "-" liền trước literal (không có khoảng trắng) được ghi nhận để parser
            # phân biệt dấu âm một ngôi với phép trừ.
            glued = ch == "-" and i + 1 < n and expr[i + 1] in _DIGITS
            tokens.append(("op", ch + ("!" if glued else "")))
            i += 1
        elif ch == "(":
            tokens.append(("lp", ch))
            i += 1
        elif ch == ")":
            tokens.append(("rp", ch))
            i += 1
        else:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")
    return tokens


class _Parser:
    """Recursive descent: expr := term (('+'|'-') term)*; term := factor ('*' factor)*."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else (None, None)

    def advance(self):
        token = self.peek()
        if token[0] is None:
            raise ValueError("Biểu thức kết thúc đột ngột.")
        self.pos += 1
        return token

    def parse(self):
        if not self.tokens:
            raise ValueError("Biểu thức rỗng.")
        node = self.expr()
        if self.pos != len(self.tokens):
            raise ValueError("Thừa token sau biểu thức.")
        return node

    def expr(self):
        node = self.term()
        while True:
            kind, value = self.peek()
            if kind == "op" and value[0] in "+-":
                self.advance()
                node = (value[0], node, self.term())
            else:
                return node

    def term(self):
        node = self.factor()
        while True:
            kind, value = self.peek()
            if kind == "op" and value == "*":
                self.advance()
                node = ("*", node, self.factor())
            else:
                return node

    def factor(self):
        kind, value = self.advance()
        if kind == "num":
            return ("num", value)
        if kind == "op" and value == "-!":
            kind2, value2 = self.advance()
            if kind2 != "num":
                raise ValueError("Dấu âm chỉ được đứng liền trước literal.")
            return ("num", -value2)
        if kind == "lp":
            node = self.expr()
            if self.advance()[0] != "rp":
                raise ValueError("Thiếu ngoặc đóng.")
            return node
        raise ValueError("Biểu thức sai cú pháp.")


def _canonical(node) -> str:
    if node[0] == "num":
        return str(int(node[1]))
    op, left, right = node
    left_s, right_s = _canonical(left), _canonical(right)
    if op in "+*" and right_s < left_s:
        left_s, right_s = right_s, left_s
    return "(" + left_s + op + right_s + ")"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    return _canonical(_Parser(_tokenize(expr)).parse())


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def _validate_task_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key in ("id", "family"):
        if not _is_nonempty_str(row.get(key)):
            raise ValueError(f"Trường {key} phải là str khác rỗng.")
    if not isinstance(row.get("expr"), str):
        raise ValueError("Trường expr phải là str.")
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not all(isinstance(message, dict) for message in prompt):
        raise ValueError("Trường prompt phải là danh sách message.")
    if row.get("split") not in _SPLITS:
        raise ValueError("Trường split phải là train_pool, dev hoặc heldout.")


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if isinstance(heldout_families, str) or not all(_is_nonempty_str(f) for f in heldout_families):
        raise ValueError("heldout_families phải là dãy tên họ.")
    heldout_set = set(heldout_families)

    prepared = []
    for row in rows:
        _validate_task_row(row)
        if row["family"] not in heldout_set and row["split"] not in ("train_pool", "dev"):
            raise ValueError("Họ không thuộc held-out phải có split train_pool hoặc dev.")
        fingerprint = expr_fingerprint(row["expr"])
        canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        prepared.append(((row["id"], _SPLIT_PRIORITY[row["split"]], canonical_json), row, fingerprint))
    prepared.sort(key=lambda item: item[0])

    result: dict[str, list[dict]] = {name: [] for name in _SPLITS}
    seen_ids, seen_prompts, seen_fingerprints = set(), set(), set()
    for _, row, fingerprint in prepared:
        p_hash = prompt_hash(row["prompt"])
        if row["id"] in seen_ids or p_hash in seen_prompts or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(p_hash)
        seen_fingerprints.add(fingerprint)
        target = "heldout" if row["family"] in heldout_set else row["split"]
        result[target].append(copy.deepcopy(row))
    return result


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if G == 1 or p in (0, 1):
        return 1.0
    return float(p ** G + (1 - p) ** G)


def _validate_passrates(passrates) -> dict[str, int]:
    """Kiểm từng dòng passrate, trả dict id -> c. ID trùng gây ValueError."""
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    by_id: dict[str, int] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        if not _is_nonempty_str(row.get("id")) or not _is_nonempty_str(row.get("family")):
            raise ValueError("id và family phải là str khác rỗng.")
        c = row.get("c")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError("c phải là int từ 0 đến 8.")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError("Trường n, nếu có, phải bằng 8.")
        if row["id"] in by_id:
            raise ValueError(f"ID trùng: {row['id']}")
        by_id[row["id"]] = c
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    _validate_passrates(passrates)

    eligible = sorted((row for row in passrates if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, cần {n}.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    queues: dict[str, list[str]] = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    order = sorted(queues)
    cursors = {family: 0 for family in order}
    selected: list[str] = []
    while len(selected) < n:
        for family in order:
            if cursors[family] < len(queues[family]):
                selected.append(queues[family][cursors[family]])
                cursors[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = _validate_passrates(passrates)
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if not isinstance(ids, list) or not all(isinstance(key, str) for key in ids):
        raise ValueError("ids phải là list str.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids bị lặp.")
    missing = [key for key in ids if key not in by_id]
    if missing:
        raise ValueError(f"ID thiếu trong passrates: {missing[:3]}")
    if not ids:
        return 0.0
    return sum(zero_std_prob(by_id[key] / 8, G) for key in ids) / len(ids)
