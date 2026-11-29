# UIT-ViQuAD QA

Thí nghiệm trả lời/từ chối theo [proposal](docs/proposal.md). Dữ liệu tải trực tiếp
từ [taidng/UIT-ViQuAD2.0](https://huggingface.co/datasets/taidng/UIT-ViQuAD2.0).

## Chạy

```bash
uv sync --locked
uv run python -m src.main inspect --split train dev
uv run python -m src.main inspect --split test
```

Loader tự tải và cache dữ liệu qua thư viện `datasets`. Dataset công khai, không
cần HF token. `dev` được ánh xạ sang split `validation` trên Hugging Face. CLI xuất
số mẫu có đáp án, không có đáp án và chưa có nhãn cho từng split.

Mặc định khóa revision `406f09a45cc106a8f7b7fd0c25078883fe58cb1f`. Có thể đổi
bằng `--revision <commit>` hoặc tham số `revision` trong Python.

### Kaggle

Bật **Internet**, mở terminal trong thư mục project và chạy các lệnh trên.
Nếu chưa có uv, cài bằng `pip install uv`. uv tạo môi trường Python 3.12 theo
`.python-version`; không cần GPU cho bước tải và kiểm tra dữ liệu.

## Sinh đáp án với Qwen3-14B

Đã chọn [`Qwen/Qwen3-14B`](https://huggingface.co/Qwen/Qwen3-14B), khóa revision
`40c069824f4251a91eefaf281ebe4c544efd3e18`. Model chạy trên **một GPU CUDA**,
quantization **4-bit NF4 + double quantization**, FP16 compute, SDPA và
`enable_thinking=False`. Không fine-tune model.

Trên Kaggle, bật **GPU và Internet**, rồi chạy trong thư mục project:

```bash
uv sync --locked --extra llm
uv run --no-sync python -m src.main generate \
  --split dev --limit 20 --samples 8 \
  --output artifacts/qwen3-14b/dev-pilot.csv
```

`--limit 20` lấy 20 câu đầu để kiểm tra pipeline, không đại diện kết quả toàn dev.
Bỏ `--limit` để chạy cả split. Chọn GPU bằng `--device cuda:0`; không cần GPU thứ hai.
Chạy trong process của uv như trên để dùng đúng dependencies, không dùng trực tiếp
Python của notebook. Các thư viện LLM nằm trong extra `llm`; lệnh inspect chỉ cần
`uv sync --locked`.

Cách load model và sampling được rút gọn từ
[ViHSD attack generator](https://github.com/24520152-ben/LLM-Generated-Multi-Level-Adversarial-Attacks-on-Vietnamese-Hate-Speech-Detection/blob/main/src/vihsd_attack/attacks/generator.py).
Model gốc cần tải khoảng **27,5 GiB trọng số** trước khi lượng tử hóa; dung lượng
đĩa còn cần thêm cache và môi trường Python. VRAM phụ thuộc độ dài passage và
đầu ra; cần kiểm tra pilot trên GPU thực tế trước khi chạy toàn bộ.

### Cấu hình và đầu ra

Mặc định thử nghiệm: `N=8`, seed tổng `42`, tối đa `128` token đầu ra,
`do_sample=True`, `temperature=0.7`, `top_p=0.8`, `top_k=20`. Đây là cấu hình pilot,
chưa phải cấu hình tối ưu trên dev. Có thể sửa sampling trong
`src/llm/config.py`; CLI cho đổi `--samples`, `--seed`, `--max-new-tokens`.

Mỗi câu sinh **1 baseline riêng + N đầu ra không passage + N đầu ra có passage**.
Với N=8, đó là 17 lượt sinh/câu. Baseline và nhánh có passage dùng cùng prompt,
chỉ dựa vào passage; nhánh không passage cho phép dùng kiến thức sẵn có.
Không đưa gold answer hoặc nhãn vào model.

Hàm `generate_answers()` lưu một file CSV, mỗi câu hỏi một dòng, gồm các cột:
`id`, `baseline`, `a0_1` đến `a0_N`, `ap_1` đến `ap_N`. Các cột giữ nguyên đầu ra
gốc, kể cả câu trả lời trùng. Gold lấy lại bằng ID từ snapshot dữ liệu. File dùng
UTF-8 BOM để mở tiếng Việt trong Excel; khi đọc bằng Python, dùng
`encoding="utf-8-sig"`. Không lưu file metadata riêng; cấu hình ở
`src/llm/config.py`, prompt ở `src/llm/constants.py`.

Mỗi lượt sinh dùng seed khác nhau, xác định từ seed tổng, thứ tự câu và lượt sinh.
Mỗi lần Run All chạy từ đầu và ghi đè file CSV. Kết quả được ghi sau mỗi câu hoàn
tất. Dùng tên file output khác nếu muốn
giữ nhiều cấu hình thí nghiệm. Giữ source và `uv.lock` cùng kết quả của lần chạy.

Lỗi suy luận, đầu ra rỗng hoặc đầu ra bị cắt vì hết ngân sách token sẽ dừng chạy,
không đổi thành `NO_ANSWER`. Không tự cắt passage để vừa context window. Seed hỗ
trợ tái lập nhưng không bảo đảm kết quả giống từng bit giữa GPU hoặc phiên bản
thư viện khác nhau.

Phần hiện tại **chỉ sinh và lưu đáp án**. Chấm EM/F1, tính U₀/Uₚ, voting,
tìm ngưỡng CUT/CAUT sẽ dùng các đầu ra này ở bước tiếp theo, không gọi lại LLM.

## Quy tắc dữ liệu

- Giữ nguyên văn bản, thứ tự, ID và gold answer của bản Hugging Face; không chia lại tập.
- ID trùng trong cùng split bị từ chối. ID có thể lặp lại giữa các split.
- Chỉ lấy text của gold answer để chấm EM/F1; bỏ metadata và plausible answers.
- Train/dev cần nhãn đầy đủ. Test chưa có nhãn giữ `answers=None` và
  `is_impossible=None`; chưa thể dùng để tính EM/F1. Một tập trộn mẫu có/chưa có
  nhãn bị từ chối.
- Khi xây prompt, chỉ đưa `question` và `passage` vào model.

```python
from src.data.service import load_split

examples = load_split("dev")
print(examples[0].question, examples[0].passage)
```

Nguồn chính thức: [VLSP ViMRC](https://vlsp.org.vn/vlsp2021/eval/mrc).
Bản Hugging Face đã lọc một số câu hỏi/đáp án trùng và tạo ID mới. Test có
`answers=null` nhưng `is_impossible=False` do bước chuyển đổi; loader giữ cả hai
trường là `None`, không xem đây là câu có đáp án. Test này chỉ dùng để suy luận,
chưa thể chấm EM/F1.

## Phát triển

Code nằm trong `src/`: `main.py` xử lý CLI, `data/` đọc và kiểm tra dữ liệu;
`llm/config.py` chứa dataclass cấu hình, `llm/constants.py` chứa prompt và template;
`llm/service.py` load/sinh bằng Qwen, `llm/generation.py` chạy và lưu CSV.
Tham khảo cấu trúc domain của [FastAPI Best Practices](https://github.com/zhanymkanov/fastapi-best-practices)
và layout [project ViHSD](https://github.com/24520152-ben/LLM-Generated-Multi-Level-Adversarial-Attacks-on-Vietnamese-Hate-Speech-Detection).

Project dùng Python 3.12 và uv. Dependencies quản lý bằng `uv add` và
`uv add --dev`, khóa trong `uv.lock`.

```bash
uvx ruff check --no-cache .
uvx ruff format --check --no-cache .
```
