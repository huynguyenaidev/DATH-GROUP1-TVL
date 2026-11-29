## 1. Cấu trúc thư mục

```text
DATH-GROUP1-TVL/
├── data/
│   ├── download.py                 # Tải và kiểm tra thống kê bộ dữ liệu IWSLT'15 En–Vi
│   └── iwslt15_en_vi/              # Dữ liệu train (133,317), tst2012 (1,553), tst2013 (1,268)
├── src/
│   ├── config.py                   # Cấu hình siêu tham số (Config) và hàm seed_everything()
│   ├── tokenizer.py                # Xây dựng BPE tokenizer (Lowercase + ByteLevel)
│   ├── dataset.py                  # TranslationDataset, lọc độ dài, padding động & tạo mask
│   ├── model.py                    # Cài đặt kiến trúc Transformer từ đầu (Post-Norm & Pre-Norm)
│   ├── train.py                    # Vòng lặp train/eval, Noam LR schedule, AMP bfloat16, grad accum
│   ├── test.py                     # Greedy decoding & đánh giá BLEU-1/2/4 (torchmetrics)
│   └── main.py                     # Script CLI chính để huấn luyện và đánh giá mô hình
├── tokenizer/
│   ├── tokenizer_src.json          # BPE Tokenizer tiếng Anh đã huấn luyện (16,000 tokens)
│   └── tokenizer_tgt.json          # BPE Tokenizer tiếng Việt đã huấn luyện (12,000 tokens)
├── weights/                        # Checkpoints theo epoch (.pt) cho các cấu hình & thực nghiệm
├── results/
│   ├── model_comparison.json       # Kết quả tổng hợp so sánh 5 mô hình
│   ├── hparam_comparison.json      # Kết quả khảo sát 7 cấu hình siêu tham số
│   ├── translation_examples.csv    # Ví dụ câu dịch định tính giữa các mô hình
│   └── figures/                    # Biểu đồ loss, BLEU, Noam LR, beam search, attention heatmap
├── *.ipynb                         # Các notebook huấn luyện, so sánh và trực quan hóa
├── report/                         # Báo cáo LaTeX (main.tex, main.pdf)
└── requirements.txt                # Danh sách thư viện Python phụ thuộc
```

### Tóm tắt các Jupyter Notebooks

- **Huấn luyện mô hình & biến thể:**
  - `transformer_ours.ipynb`: Huấn luyện `Transformer (Ours)` (Post-Norm) với cấu hình mặc định trong `Config`.
  - `transformer_prenorm.ipynb`: Huấn luyện biến thể `Pre-Norm` (`pre_norm=True`).
  - `transformer_no_pe.ipynb`: Thử nghiệm ablation bỏ Positional Encoding (`use_pe=False`).
  - `transformer_lib.ipynb`: Huấn luyện đối chứng bằng `torch.nn.Transformer` của PyTorch.
  - `Seq2Seq_lib.ipynb`: Huấn luyện baseline `Seq2Seq LSTM` (2 lớp, `hidden_size=512`, Scaled Dot-Product Attention).
- **Đánh giá, so sánh & trực quan hóa:**
  - `model_comparison.ipynb`: Tổng hợp loss, BLEU-1/2/4, số tham số và tốc độ suy luận của 5 mô hình vào `results/model_comparison.json`.
  - `hyperparameter_comparison.ipynb`: Khảo sát 7 cấu hình siêu tham số ($N \in \{1,2,4\}$, $d_{model} \in \{64,128,256\}$, $h \in \{2,4,8\}$) trong 15 epoch (`batch_size=64`).
  - `lr_and_beam_search.ipynb`: Vẽ đồ thị Noam LR schedule và so sánh Greedy Decoding vs. Beam Search ($k=3, 5$, length penalty $\alpha=0.6$).
  - `attention_heatmap.ipynb`: Trích xuất và vẽ heatmap Encoder Multi-Head Self-Attention và Decoder Cross-Attention.
  - `translation_examples.ipynb`: Sinh bảng so sánh các ví dụ dịch thực tế trên tập test (`results/translation_examples.csv`).

---

## 2. Cài đặt môi trường

Yêu cầu Python $\ge 3.10$ (khuyến nghị Python 3.13 hoặc môi trường Conda/venv có hỗ trợ PyTorch CUDA nếu huấn luyện trên GPU).

### Cách 1: Sử dụng Conda
```bash
conda create --name transformer-env python=3.13 -y
conda activate transformer-env
pip install -r requirements.txt
```

### Cách 2: Sử dụng `venv`
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 3. Chuẩn bị dữ liệu & Tokenizer

Bộ dữ liệu IWSLT'15 Anh–Việt và BPE tokenizer đã được đính kèm sẵn trong `data/iwslt15_en_vi/` và `tokenizer/`:
- `train`: 133,317 dòng (`train.en`, `train.vi`; còn 133,166 cặp sau khi bỏ dòng rỗng)
- `validation` (`tst2012`): 1,553 cặp câu (`tst2012.en`, `tst2012.vi`)
- `test` (`tst2013`): 1,268 cặp câu (`tst2013.en`, `tst2013.vi`)

Sau khi lọc các câu vượt quá `max_seq_len = 64` tokens, số mẫu còn lại là: **127,019** (train), **1,521** (valid), **1,202** (test).

---

## 4. Hướng dẫn chạy

### 4.1. Huấn luyện & Đánh giá qua CLI (`src/main.py`)

Chạy cấu hình mặc định (**Transformer Ours — Post-Norm**, `d_model=256`, `dff=1024`, `N=4`, `h=8`, `epoch=30`):
```bash
python src/main.py
```

Chạy biến thể **Pre-Norm**:
```bash
python src/main.py --pre_norm
```

Chạy biến thể **No Positional Encoding** (ablation):
```bash
python src/main.py --no_pe
```

Tùy chỉnh siêu tham số và thư mục lưu trọng số (ví dụ khảo sát `d_model=128`, `N=2`, `h=4`, `batch_size=64`, `epoch=15`):
```bash
python src/main.py \
  --d_model 128 --dff 512 --N 2 --h 4 \
  --batch_size 64 --epoch 15 \
  --weight_dir weights/custom_run
```

**Danh sách đầy đủ các tham số dòng lệnh của `src/main.py`:**
- Kiến trúc: `--d_model`, `--dff`, `--N`, `--h`, `--dropout`, `--max_seq_len`, `--no_pe`, `--pre_norm`
- Huấn luyện & tối ưu hóa: `--epoch`, `--batch_size`, `--accum_steps`, `--warmup_steps`, `--beta1`, `--beta2`, `--eps`, `--num_workers`, `--seed`
- Đường dẫn: `--root_data_path`, `--tokenizer_root_path`, `--weight_dir`

Sau khi kết thúc các epoch, `src/main.py` sẽ tự động chọn epoch có `validation_loss` nhỏ nhất và in điểm **BLEU-1**, **BLEU-2**, **BLEU-4** trên tập `tst2013`. Checkpoints được lưu tại `weights/<d_model>_<max_seq_len>_<batch_size>_<h>_<dff>_<N>[_no_pe][_pre_norm]/<epoch>.pt`.