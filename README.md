# 🚗 Ứng Dụng Nhận Diện Biển Số Xe

Ứng dụng nhận diện và trích xuất nội dung biển số xe từ ảnh hoặc webcam.  
Kết hợp **YOLOv8** để phát hiện vùng biển số và **PaddleOCR** để nhận dạng ký tự.  
Giao diện đồ họa được xây dựng với **Tkinter** và **ttkbootstrap**.

---

## ✨ Tính năng

- 📷 **Mở ảnh** từ máy tính và nhận diện biển số.
- 🎥 **Chụp từ webcam** để xử lý trực tiếp.
- 🖼 **Hiển thị bounding box** xung quanh biển số.
- 📝 **Nhận diện ký tự** trên biển số bằng OCR.
- 💾 **Lưu kết quả** (ảnh + thông tin) vào file Excel.
- 🔍 Hỗ trợ **YOLOv8** cho phát hiện chính xác hơn.

---

## 📦 Yêu cầu cài đặt

Cài đặt Python 3.8+ và các thư viện cần thiết:

```bash
pip install opencv-python numpy ttkbootstrap pillow paddleocr openpyxl ultralytics
