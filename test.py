# --- NHÓM IMPORT THƯ VIỆN --- #
import cv2
import numpy as np
import tkinter as tk
import ttkbootstrap as ttk
from ttkbootstrap.constants import *
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from paddleocr import PaddleOCR
from datetime import datetime
from openpyxl import Workbook, load_workbook
from openpyxl.drawing.image import Image as ExcelImage
import os
import re
from itertools import combinations, chain
import subprocess

# Thêm YOLO imports
try:
    from ultralytics import YOLO

    yolo_available = True
    print("✅ YOLO available")
except ImportError:
    yolo_available = False
    print("⚠️ YOLO not available, using original method")

# --- KHỞI TẠO MÔ HÌNH --- #
ocr = PaddleOCR(use_textline_orientation=True, lang='en', det_db_box_thresh=0.5)

# Khởi tạo YOLO nếu có
yolo_model = None
if yolo_available:
    try:
        yolo_model = YOLO('best.pt') #Model yolov8 riêng cho xử lý biển số
        print("✅ YOLO model loaded")
    except Exception as e:
        print(f"❌ YOLO load failed: {e}")
        yolo_model = None

# --- BIẾN TOÀN CỤC --- #
saved_results = []
last_saved_img_path = None
use_yolo = True  # Cờ để bật/tắt YOLO
confidence_threshold = 0.5

# # --- TIỀN XỬ LÝ ẢNH: KHỬ NHIỄU --- #
# def apply_denoising(img):
#     """Áp dụng bộ lọc khử nhiễu (Median Blur) cho ảnh."""
#     # Kích thước kernel 5x5, phù hợp để loại bỏ nhiễu hạt mà vẫn giữ chi tiết tương đối
#     # Median blur rất hiệu quả với nhiễu "muối tiêu" (salt-and-pepper noise)
#     # và các loại nhiễu ngẫu nhiên khác.
#     if img is None or img.size == 0:
#         return img # Tránh xử lý ảnh rỗng
#     return cv2.medianBlur(img, 5)

# --- DETECT BIỂN SỐ BẰNG YOLO --- #
def detect_license_plates_yolo(img):
    """Sử dụng YOLO để detect các vùng có thể chứa biển số"""
    if not yolo_model or not use_yolo:
        return [img]  # Trả về ảnh gốc nếu không dùng YOLO
    try:
        results = yolo_model(img, conf=confidence_threshold, verbose=False)
        detected_regions = []

        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    confidence = float(box.conf[0].cpu().numpy())

                    # Mở rộng vùng một chút để đảm bảo không bị cắt biển số
                    margin = 10
                    x1 = max(0, x1 - margin)
                    y1 = max(0, y1 - margin)
                    x2 = min(img.shape[1], x2 + margin)
                    y2 = min(img.shape[0], y2 + margin)

                    # Crop vùng detect
                    detected_region = img[y1:y2, x1:x2]

                    if detected_region.size > 0:
                        detected_regions.append({
                            'image': detected_region,
                            'bbox': (x1, y1, x2, y2),
                            'confidence': confidence
                        })
                        print(f"🎯 YOLO detected region - Confidence: {confidence:.2f}")

        # Nếu không detect được gì, trả về ảnh gốc
        if not detected_regions:
            return [img]

        # Trả về các vùng detected, sắp xếp theo confidence
        detected_regions.sort(key=lambda x: x['confidence'], reverse=True)
        return [region['image'] for region in detected_regions]

    except Exception as e:
        print(f"❌ YOLO error: {e}")
        return [img]


# # --- KIỂM TRA CHUỖI CÓ PHẢI BIỂN SỐ HỢP LỆ KHÔNG  --- #
# def is_valid_license_plate(text):
#     pattern = r'^\d{2}[A-Z]{1,2}\s?\d{3,4}(\.\d{2}|\-\d{3}\.\d{2})?$'
#     return re.match(pattern, text.strip()) is not None


def recognize_plate_text(img):
    """
    Nhận diện văn bản biển số từ ảnh, bao gồm phát hiện vùng bằng YOLO,
    trích xuất văn bản bằng PaddleOCR, làm sạch, ghép cặp, và bỏ qua logo/nhãn hiệu.

    Args:
        img (numpy.ndarray): Ảnh đầu vào (OpenCV format).

    Returns:
        list: Danh sách các chuỗi biển số nhận diện được.
              Trả về [""] nếu không tìm thấy biển số nào hoặc có lỗi.
    """
    try:
        # Bước 1: Detect các vùng tiềm năng bằng YOLO (nếu có)
        # Hàm detect_license_plates_yolo trả về một list các ảnh vùng đã cắt.
        detected_regions = detect_license_plates_yolo(img)

        best_result = "" # Biến để lưu trữ kết quả biển số tốt nhất tìm được

        # Bước 2: Áp dụng OCR logic gốc lên từng vùng
        for region_img in detected_regions:
            # Kiểm tra xem vùng ảnh có hợp lệ không trước khi đưa vào OCR
            if region_img is None or region_img.size == 0:
                print("Skipping empty or invalid region image.")
                continue

            # Thực hiện OCR trên vùng ảnh
            result = ocr.predict(region_img, use_textline_orientation=True)
            print("Kết quả OCR thô:", result)

            # Kiểm tra kết quả OCR có hợp lệ không
            if not result or not isinstance(result, list) or len(result) == 0:
                continue

            texts = [] # Danh sách để lưu trữ các đoạn văn bản đã trích xuất từ vùng hiện tại

            # Trích xuất và làm sạch từng đoạn văn bản
            for res in result:
                if 'rec_texts' in res:
                    for text in res['rec_texts']:
                        if text:
                            clean_text = text.strip().replace(" ", "")
                            # Bỏ qua logo hoặc nhãn hiệu bắt đầu bằng chữ cái
                            # Ví dụ: "HONDA", "TOYOTA" mà không có số hoặc chữ cái sau số.
                            # Điều kiện:
                            # 1. Bắt đầu bằng ký tự không phải số (`^[^\d]`).
                            # 2. Không chứa số sau đó là chữ cái (để phân biệt với biển số có chữ sau số, ví dụ "29A").
                            #    regex `\d.*[A-Z]` tìm kiếm một chữ số, sau đó bất kỳ ký tự nào, sau đó là một chữ cái in hoa.
                            if re.match(r"^[^\d]", clean_text) and not re.search(r"\d.*[A-Z]", clean_text):
                                print(f"🚫 Bỏ qua logo/nhãn hiệu: {clean_text}")
                                continue

                            print("🔠 Văn bản:", clean_text)
                            texts.append(clean_text)

            # Tìm cặp văn bản khớp với định dạng biển số
            for i in range(len(texts) - 1):
                part1 = texts[i]
                part2 = texts[i + 1]

                # Nếu phần số đứng trước → đảo lại để khớp định dạng
                # Ví dụ: "12345 29A" sẽ thành "29A 12345"
                if (re.match(r"^\d{3,5}$", part1) or re.match(r"^\d{3}\.\d{2}$", part1)) and \
                        re.match(r"^\d{2}[A-Z]{1,2}$", part2):
                    print(f"🔄 Đảo thứ tự: {part1} {part2}")
                    part1, part2 = part2, part1

                # Ghép lại nếu đúng định dạng biển số (vd: "29A 123.45" hoặc "29A 12345")
                if re.match(r"^\d{2}[A-Z]{1,2}$", part1) and \
                        (re.match(r"^\d{3,5}$", part2) or re.match(r"^\d{3}\.\d{2}$", part2)):
                    plate = f"{part1} {part2}"
                    print("✅ Biển số nhận diện được:", plate)
                    best_result = plate
                    break # Dừng lại ngay khi tìm thấy một biển số hợp lệ từ vùng này

            # Nếu đã tìm thấy kết quả tốt từ bất kỳ vùng nào, dừng lại việc duyệt các vùng
            if best_result:
                break

        # Nếu không tìm thấy kết quả tốt nào từ các cặp ghép trong bất kỳ vùng nào,
        # trả về danh sách các văn bản thô từ vùng detected đầu tiên (nếu có).
        # Lưu ý: Logic bỏ qua logo cũng được áp dụng ở đây.
        if not best_result and detected_regions:
            # Chạy OCR lại trên vùng đầu tiên để lấy tất cả các text một cách "thô"
            result = ocr.predict(detected_regions[0], use_textline_orientation=True)
            if result and isinstance(result, list):
                texts = [] # Khởi tạo lại danh sách texts
                for res in result:
                    if 'rec_texts' in res:
                        for text in res['rec_texts']:
                            if text:
                                clean_text = text.strip().replace(" ", "")
                                # Áp dụng lại logic bỏ qua logo cho trường hợp này
                                if not (re.match(r"^[^\d]", clean_text) and not re.search(r"\d.*[A-Z]", clean_text)):
                                    texts.append(clean_text)
                return texts # Trả về danh sách các văn bản thô

        # Trả về kết quả cuối cùng:
        # - Nếu best_result đã được tìm thấy, trả về nó trong một danh sách.
        # - Nếu không, và biến 'texts' đã được khởi tạo và có dữ liệu, trả về 'texts'.
        # - Nếu không có gì, trả về một danh sách rỗng chứa một chuỗi rỗng.
        return [best_result] if best_result else (texts if 'texts' in locals() and texts else [""])

    except Exception as e:
        print(f"❌ Lỗi nhận diện: {e}")
        return [""] # Trả về danh sách rỗng chứa một chuỗi rỗng khi có lỗi

# --- VẼ BOUNDING BOX CHO YOLO DETECTION --- #
def draw_yolo_detections(img):
    """Vẽ bounding box của YOLO detections lên ảnh"""
    if not yolo_model or not use_yolo:
        return img

    try:
        results = yolo_model(img, conf=confidence_threshold, verbose=False)
        img_with_boxes = img.copy()

        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    confidence = float(box.conf[0].cpu().numpy())

                    # Vẽ bounding box
                    cv2.rectangle(img_with_boxes, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # Vẽ confidence score
                    label = f"Detection: {confidence:.2f}"
                    cv2.putText(img_with_boxes, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        return img_with_boxes
    except Exception as e:
        print(f"❌ Error drawing YOLO detections: {e}")
        return img

# --- CHUẨN HÓA KÍCH THƯỚC ẢNH --- #
def resize_image_to_fit(img, max_width=800, max_height=500):
    h, w = img.shape[:2]
    scale = min(max_width / w, max_height / h)
    new_size = (int(w * scale), int(h * scale))
    return cv2.resize(img, new_size)

# --- CHỌN ẢNH TỪ THƯ MỤC --- #
def open_image():
    file_path = filedialog.askopenfilename()
    if file_path:
        img = cv2.imread(file_path)
        img = resize_image_to_fit(img)
        process_and_display(img)

# --- CHỤP ẢNH QUA CAMERA VÀ NHẬN DIỆN TRỰC TIẾP --- #
def capture_from_webcam():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        messagebox.showerror("Lỗi", "Không mở được webcam")
        return

    frame_count = 0
    ocr_interval = 10  # Tần suất nhận diện mỗi 10 khung hình
    last_text = ""

    def show_frame():
        nonlocal frame_count, last_text
        ret, frame = cap.read()
        if ret:
            frame_resized = resize_image_to_fit(frame)

            # Vẽ YOLO detections
            frame_with_boxes = draw_yolo_detections(frame_resized)

            if frame_count % ocr_interval == 0:
                last_text = recognize_plate_text(frame_resized)
            frame_count += 1
            if isinstance(last_text, list):
                last_text = " ".join(last_text)

            # Hiển thị văn bản lên ảnh
            cv2.putText(frame_with_boxes, str(last_text), (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 2)
            result_label.config(text=f"Biển số nhận diện: {last_text}")

            # Chuyển đổi để hiển thị lên GUI
            frame_rgb = cv2.cvtColor(frame_with_boxes, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(frame_rgb)
            img_tk = ImageTk.PhotoImage(img_pil)
            panel_img.configure(image=img_tk)
            panel_img.image = img_tk
            panel_img.after(30, show_frame)
        else:
            cap.release()

    show_frame()


# --- XỬ LÝ VÀ HIỂN THỊ KẾT QUẢ ẢNH --- #
def process_and_display(img):
    # Vẽ YOLO detections
    img_with_boxes = draw_yolo_detections(img)

    # Nhận diện biển số
    text = recognize_plate_text(img)

    if isinstance(text, list):
        text = " ".join(text)
    cv2.putText(img_with_boxes, str(text), (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 2)
    result_label.config(text=f"Biển số nhận diện: {text}")
    img_rgb = cv2.cvtColor(img_with_boxes, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    img_tk = ImageTk.PhotoImage(img_pil)
    panel_img.configure(image=img_tk)
    panel_img.image = img_tk

    save_result() # Tự động lưu kết quả sau khi xử lý ảnh


# --- TOGGLE YOLO --- #
def toggle_yolo():
    global use_yolo
    use_yolo = not use_yolo
    status = "ON" if use_yolo else "OFF"
    yolo_button.config(text=f"YOLO: {status}")
    print(f"🎯 YOLO Detection: {status}")


# --- ĐIỀU CHỈNH CONFIDENCE --- #
def update_confidence():
    global confidence_threshold
    confidence_threshold = confidence_scale.get()
    confidence_label.config(text=f"YOLO Confidence: {confidence_threshold:.2f}")


# --- MỞ FILE EXCEL ĐÃ TẠO --- #
import sys  # thêm ở đầu file nếu chưa có

def open_excel_file():
    excel_path = "bien_so.xlsx"
    if os.path.exists(excel_path):
        try:
            if sys.platform.startswith('darwin'):  # macOS
                subprocess.run(['open', excel_path])
            elif sys.platform.startswith('linux'):
                subprocess.run(['xdg-open', excel_path])
            elif sys.platform.startswith('win'):
                os.startfile(excel_path)  # chỉ Windows mới dùng được dòng này
            else:
                messagebox.showwarning("Không hỗ trợ", "Không biết cách mở file trên hệ điều hành này.")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không mở được file: {e}")
    else:
        messagebox.showwarning("Thông báo", "Chưa có file Excel nào được tạo.")


# --- MỞ ẢNH ĐÃ LƯU GẦN NHẤT --- #
def open_last_saved_image():
    if last_saved_img_path and os.path.exists(last_saved_img_path):
        os.startfile(last_saved_img_path)
    else:
        messagebox.showwarning("Thông báo", "Chưa có ảnh nào được lưu.")


# --- LƯU KẾT QUẢ VÀ HÌNH ẢNH VÀO EXCEL --- #
def save_result():
    global last_saved_img_path
    text = result_label.cget("text").replace("Biển số nhận diện: ", "").strip()
    if not text:
        messagebox.showwarning("Cảnh báo", "Không có kết quả để lưu.")
        return

    timestamp = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    saved_results.append((timestamp, text))
    history_table.insert("", "end", values=(len(saved_results), timestamp, text))

    if not os.path.exists("saved_plates"):
        os.makedirs("saved_plates")

    img_path = f"saved_plates/{len(saved_results)}.png"
    panel_img.image._PhotoImage__photo.write(img_path, format="png")

    excel_path = "bien_so.xlsx"
    if os.path.exists(excel_path):
        wb = load_workbook(excel_path)
        ws = wb.active
    else:
        wb = Workbook()
        ws = wb.active
        ws.append(["STT", "Thời gian", "Biển số", "Ảnh"])  # Tiêu đề cột
        ws.column_dimensions["A"].width = 8
        ws.column_dimensions["B"].width = 20
        ws.column_dimensions["C"].width = 25
        ws.column_dimensions["D"].width = 25

    row_idx = ws.max_row + 1
    ws.append([len(saved_results), timestamp, text])
    img_for_excel = ExcelImage(img_path)
    img_for_excel.width = 150
    img_for_excel.height = 100
    ws.add_image(img_for_excel, f"D{row_idx}")

    last_saved_img_path = img_path
    wb.save(excel_path)
    messagebox.showinfo("Thành công", "Đã lưu kết quả và ảnh vào Excel.")


# --- GIAO DIỆN NGƯỜI DÙNG (GUI) --- #
root = ttk.Window(themename="cosmo")
root.title("Hệ thống nhận diện biển số xe với YOLO")
root.geometry("1000x900")

main_frame = ttk.Frame(root)
main_frame.pack(fill='both', expand=True, padx=10, pady=10)

# --- CÁC NÚT CHỨC NĂNG CHÍNH --- #
button_frame1 = ttk.Frame(main_frame)
button_frame1.pack(fill='x', pady=(0, 5))

ttk.Button(button_frame1, text="📁 Chọn ảnh", command=open_image, bootstyle=PRIMARY).pack(side='left', expand=True,
                                                                                         fill='x', padx=5)
ttk.Button(button_frame1, text="📷 Chụp webcam", command=capture_from_webcam, bootstyle=SUCCESS).pack(side='left',
                                                                                                     expand=True,
                                                                                                     fill='x', padx=5)
ttk.Button(button_frame1, text="💾 Lưu kết quả", command=save_result, bootstyle=INFO).pack(side='left', expand=True,
                                                                                          fill='x', padx=5)

# --- CÁC NÚT PHỤ --- #
button_frame2 = ttk.Frame(main_frame)
button_frame2.pack(fill='x', pady=(0, 10))

ttk.Button(button_frame2, text="📂 Mở Excel", command=open_excel_file, bootstyle=SECONDARY).pack(side='left',
                                                                                                expand=True, fill='x',
                                                                                                padx=5)
ttk.Button(button_frame2, text="🖼️ Mở ảnh đã lưu", command=open_last_saved_image, bootstyle=SECONDARY).pack(side='left',
                                                                                                            expand=True,
                                                                                                            fill='x',
                                                                                                            padx=5)

# Nút toggle YOLO
yolo_button = ttk.Button(button_frame2, text="YOLO: ON" if use_yolo else "YOLO: OFF",
                         command=toggle_yolo, bootstyle=WARNING)
yolo_button.pack(side='left', expand=True, fill='x', padx=5)

ttk.Button(button_frame2, text="❌ Thoát", command=root.destroy, bootstyle=DANGER).pack(side='left', expand=True,
                                                                                       fill='x', padx=5)

# --- ĐIỀU CHỈNH CONFIDENCE (chỉ hiển thị nếu có YOLO) --- #
if yolo_available:
    confidence_frame = ttk.Frame(main_frame)
    confidence_frame.pack(fill='x', pady=(0, 10))

    confidence_label = ttk.Label(confidence_frame, text=f"YOLO Confidence: {confidence_threshold:.2f}",
                                 font=("Arial", 10))
    confidence_label.pack(side='left', padx=5)

    confidence_scale = ttk.Scale(confidence_frame, from_=0.1, to=0.9, orient='horizontal',
                                 command=lambda x: update_confidence())
    confidence_scale.set(confidence_threshold)
    confidence_scale.pack(side='left', expand=True, fill='x', padx=5)

# --- HIỂN THỊ KẾT QUẢ BIỂN SỐ --- #
result_label = ttk.Label(main_frame, text="Biển số nhận diện: ", font=("Arial", 16), bootstyle=INFO)
result_label.pack(pady=10)

# --- HIỂN THỊ ẢNH --- #
panel_img = ttk.Label(main_frame)
panel_img.pack(pady=10)

# --- BẢNG LỊCH SỬ NHẬN DIỆN --- #
history_frame = ttk.Frame(main_frame)
history_frame.pack(fill='both', expand=True)

scrollbar = ttk.Scrollbar(history_frame, orient='vertical')
scrollbar.pack(side='right', fill='y')

history_table = ttk.Treeview(history_frame, columns=("STT", "Thời gian", "Biển số"), show="headings",
                             yscrollcommand=scrollbar.set)
history_table.pack(fill='both', expand=True)
scrollbar.config(command=history_table.yview)

history_table.heading("STT", text="STT")
history_table.heading("Thời gian", text="Thời gian")
history_table.heading("Biển số", text="Biển số")

history_table.column("STT", width=60, anchor="center")
history_table.column("Thời gian", width=200, anchor="center")
history_table.column("Biển số", width=400, anchor="center")

# --- KHỞI CHẠY ỨNG DỤNG --- #
print("🚀 Khởi chạy ứng dụng nhận diện biển số với YOLO")
print(f"🎯 YOLO Status: {'✅ Available' if yolo_available else '❌ Not Available'}")
root.mainloop()