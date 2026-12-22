# 웹툰 말풍선 텍스트 분리

웹툰 이미지에서 말풍선 안의 글자만 찾아 지우고, 그 글자를 위치 정보가 담긴 JSON으로 분리하는 도구입니다.

웹툰을 여러 언어로 서비스하려면 언어마다 이미지를 통째로 따로 저장해야 합니다. 그림과 글자를 나누면 글자를 지운 이미지 한 장에 언어별 텍스트만 얹으면 됩니다.

## 처리 흐름

```text
웹툰 이미지
  ├─ 말풍선 감지      YOLOv8 세그멘테이션 모델 (Hugging Face 공개 가중치)
  └─ 글자 인식        Azure Computer Vision OCR
        ▼
  말풍선 안 글자만 선택   글자 영역이 말풍선과 50% 이상 겹칠 때만
        ▼
  같은 말풍선의 글자 상자 병합
        ├─ 글자를 지운 이미지    주변 배경색으로 채움
        └─ 텍스트 JSON         내용, 좌표, 신뢰도
```

말풍선 밖의 효과음은 그림의 일부로 보고 지우지 않습니다.

## 실행

Python 3.9 이상과 Azure Computer Vision 키가 필요합니다. 말풍선 감지 모델은 처음 실행할 때 내려받습니다.

```bash
pip install -r requirements.txt

# 이미지 한 장
python example_usage.py --image page.jpg \
  --model kitsumed/yolov8m_seg-speech-bubble \
  --api_key $AZURE_API_KEY --endpoint $AZURE_ENDPOINT

# 폴더 전체 (결과는 입력 폴더에 저장)
python batch_process.py --input_dir pages/ \
  --api_key $AZURE_API_KEY --endpoint $AZURE_ENDPOINT

# 글자를 화면 비율 좌표(%)로 변환
python overlay_text_on_image.py page_text.json -o page_overlay.json

# 감지 신뢰도와 겹침 비율을 바꿔 가며 비교
python tune_detection.py --image page.jpg \
  --api_key $AZURE_API_KEY --endpoint $AZURE_ENDPOINT
```

| 옵션 (`example_usage.py`) | 기본값 | 설명 |
|---|---|---|
| `--confidence` | 0.5 | 말풍선 감지 신뢰도 기준 |
| `--overlap` | 0.5 | 말풍선 안 글자로 볼 최소 겹침 비율 |
| `--merge_distance` | 20 | 글자 상자를 합칠 최대 거리(px) |
| `--no-merge` | | 글자 상자를 합치지 않음 |

## 파일 구성

| 파일 | 역할 |
|---|---|
| `speech_bubble_ocr.py` | 말풍선 감지, 글자 필터링, 상자 병합 |
| `azure_text_processor.py` | OCR 호출, 배경색 추정, 글자 지우기 |
| `batch_process.py` | 폴더 단위 처리 |
| `overlay_text_on_image.py` | 프론트엔드용 상대 좌표 JSON 생성 |
| `overlay_text_unified.py` | 글자를 다시 얹은 HTML 미리보기 생성 |
| `tune_detection.py` | 임계값 비교 |
| `server.py` | 업로드 처리용 FastAPI 서버 (Supabase 연동) |

`server.py`를 쓰려면 `.env.example`을 `.env`로 복사해 값을 채웁니다.

## 한계

- 글자를 지울 때 주변 배경색 하나로 채웁니다. 단색 말풍선에는 맞지만 그라데이션이나 그림 위 글자에는 자국이 남습니다.
- 말풍선 판정은 마스크가 아니라 사각형 영역 기준입니다.
- `server.py`는 여러 장 처리로 바뀐 `batch_process.py`의 반환 형식을 아직 따라가지 못했습니다. 명령줄 도구를 사용하세요.

샘플 이미지는 저작권 때문에 넣지 않았습니다. 직접 권리를 가진 이미지로 실행하세요.

## 참고

- [kitsumed/yolov8m_seg-speech-bubble](https://huggingface.co/kitsumed/yolov8m_seg-speech-bubble)
- [Azure Computer Vision OCR](https://learn.microsoft.com/azure/ai-services/computer-vision/overview-ocr)
