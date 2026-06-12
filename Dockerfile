FROM python:3.10-slim

# Cài đặt các gói hệ thống cần thiết (ffmpeg rất quan trọng cho Whisper xử lý âm thanh)
RUN apt-get update && apt-get install -y \
    ffmpeg \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Cài đặt phiên bản CPU của PyTorch để giảm dung lượng image
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Copy requirements và cài đặt thư viện python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy toàn bộ mã nguồn vào image
COPY . .

# Expose port của Streamlit
EXPOSE 8501

# Tự động nạp dữ liệu vào DB (nếu chưa có) và khởi chạy Streamlit
CMD ["sh", "-c", "python database_loader.py && streamlit run app.py --server.port=8501 --server.address=0.0.0.0"]
