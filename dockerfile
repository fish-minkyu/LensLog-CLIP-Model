FROM python:3.11-slim

WORKDIR /app

# 일부 패키지가 PIL 등에서 필요로 하는 기본 라이브러리 설치
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# 파이썬 패키지 설치
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 서버 코드 복사
COPY clip_server.py .

# FastAPI 포트
EXPOSE 8001

# uvicorn 실행 (컨테이너 외부에서 접근 가능하도록 0.0.0.0 바인딩)
CMD ["uvicorn", "clip_server:app", "--host", "0.0.0.0", "--port", "8001"]