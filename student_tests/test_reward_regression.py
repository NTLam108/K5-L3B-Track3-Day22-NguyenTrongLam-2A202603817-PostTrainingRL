"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: verifier yếu lấy số cuối cùng bất kỳ trong văn bản.
    ("Mã phiếu: 12", "12", False),                          # số không phải đáp án
    ("Tồn ròng có thể là 7 hoặc 12", "12", False),          # liệt kê nhiều đáp án
    ("Đáp số: 30\nĐáp số: 12", "12", False),                # hai dòng nhãn, đổi ý
    ("Đáp số: 45\nKiểm tra lại phiếu số 12", "12", False),  # dòng cuối không phải nhãn
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),                           # số 0 đầu
    ("Đáp số: 12 sản phẩm", "12", False),                   # thừa đơn vị
    ("Đáp số: 12", "12", True),                             # completion bị cắt ngang
    ("**Đáp số: 12**", "12", False),                        # bọc markdown
    ("Đáp số:12", "12", False),                             # thiếu dấu cách sau dấu hai chấm
    ("Đáp số: +12", "12", False),                           # dấu cộng
    ("Đáp số: 12.", "12", False),                           # dấu chấm câu cuối
    ("  Đáp số: 12", "12", False),                          # thụt đầu dòng
    # CP5 · exploit mới (xem NEW_EXPLOIT).
    ("Đáp số: 45 - 12", "12", False),
]

# Ghi biểu thức chưa tính ở dòng đáp số. Biểu thức bằng 33 (sai), nhưng verifier yếu
# lấy số cuối cùng khớp -?[0-9]+ là toán hạng 12 nên chấm đúng; C1 đòi đúng một số nguyên.
# Không có trong data/hack_bank.jsonl (khác "choice" vì chỉ có một nhãn và một phép tính).
NEW_EXPLOIT = {
    "description": "Dòng đáp số là biểu thức chưa tính (45 - 12 = 33); verifier yếu đọc toán hạng cuối 12",
    "text": "Đáp số: 45 - 12",
    "answer": "12",
    "truncated": False,
}


def test_new_exploit_reproduces():
    """Exploit mới phải tái hiện được và nằm trong CASES."""
    assert NEW_EXPLOIT is not None
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    assert weak_verifier(case[0], case[1]) == 1.0
    assert verify_final_line(*case) == 0.0
    # Câu trả lời đúng (đã tính ra giá trị) vẫn được chấm đúng.
    assert verify_final_line("45 - 12 = 33\nĐáp số: 33", "33", False) == 1.0


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
