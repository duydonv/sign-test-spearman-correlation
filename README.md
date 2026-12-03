# Sign Test & Spearman’s Rank Correlation

Bài tập lớn Thống kê Ứng dụng của Nhóm 5, HUST. Nhóm tự cài đặt kiểm định dấu và hệ số tương quan hạng Spearman bằng thư viện chuẩn Python. Dashboard minh họa hai phương pháp qua 6 ví dụ chính và 3 ví dụ phụ lục. Bạn có thể thay đổi một quan sát để xem ngoại lai ảnh hưởng thế nào đến kết quả.

## Chạy các ví dụ

Tải mã nguồn và vào thư mục dự án:

```bash
git clone https://github.com/duydonv/sign-test-spearman-correlation.git
cd sign-test-spearman-correlation
```

Chạy tất cả ví dụ bằng Python, hoặc chọn riêng từng phương pháp. Các lệnh này chỉ dùng thư viện chuẩn.

```bash
python main.py
python main.py sign
python main.py spearman
```

## Mở dashboard

Cài các thư viện và chạy Streamlit từ thư mục chứa `app.py`:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Đối chiếu kết quả với SciPy

Sau khi cài các thư viện trong `requirements.txt`, chạy:

```bash
python verify_with_scipy.py
```

Script thực hiện 12 phép đối chiếu cho Sign Test, t-test và Spearman, rồi kiểm tra quyết định ở sát ngưỡng tới hạn của Spearman. SciPy chỉ được gọi trong script đối chiếu này.

## Cấu trúc mã nguồn

| Đường dẫn | Nội dung |
| --- | --- |
| `core/sign_test.py` | Đếm dấu, tính xác suất nhị thức, p-value và miền bác bỏ. |
| `core/spearman.py` | Xử lý đồng hạng, tính tương quan trên hạng, tra ngưỡng và tính xấp xỉ cho mẫu lớn. |
| `core/comparisons.py` | Các phép tính để đối chiếu với t-test, Z-test và tương quan Pearson. |
| `data/examples.py` | Dữ liệu cho các ví dụ. |
| `ui/` | Biểu đồ và định dạng giao diện. |
| `main.py`, `app.py` | Chạy ví dụ trong terminal hoặc trên dashboard. |
| `.streamlit/config.toml` | Cấu hình giao diện Streamlit của dự án. |
