import os
import cv2
import json
import time
from PIL import Image
import numpy as np
from speech_bubble_ocr import SpeechBubbleOCR
import argparse

def assess_jpeg_quality(image_path):
    """JPEG 이미지의 품질을 평가합니다."""
    try:
        with Image.open(image_path) as img:
            if img.format != 'JPEG':
                return None
            
            # 양자화 테이블 추출
            qtables = img.quantization
            if not qtables:
                return None
            
            # 휴리스틱 기반 품질 추정
            if len(qtables) >= 2:  # 색상 및 휘도 테이블이 모두 있는 경우
                # 첫 번째 값들을 기준으로 품질 추정
                quality_y = 100 - (qtables[0][0] * 100) / 255  # 휘도
                quality_c = 100 - (qtables[1][0] * 100) / 255  # 색상
                quality = (quality_y + quality_c) / 2
            else:
                quality = 100 - (qtables[0][0] * 100) / 255
                
            return round(quality, 2)
    except Exception as e:
        print(f"품질 평가 중 오류 발생: {e}")
        return None

def parse_args():
    parser = argparse.ArgumentParser(description='Webtoon 이미지 내 말풍선 텍스트 추출 도구')
    parser.add_argument('--image', type=str, required=True, help='처리할 웹툰 이미지 경로')
    parser.add_argument('--model', type=str, default='./models/model.pt', 
                        help='사용할 YOLO 모델 파일 경로 (기본값: ./models/model.pt)')
    parser.add_argument('--api_key', type=str, required=True, help='Azure Computer Vision API 키')
    parser.add_argument('--endpoint', type=str, required=True, help='Azure Computer Vision API 엔드포인트')
    parser.add_argument('--lang', type=str, default='ko', help='OCR 언어 (ko, en, ja 등)')
    parser.add_argument('--output_dir', type=str, default='output', help='결과 저장 디렉토리')
    parser.add_argument('--overlap', type=float, default=0.5, 
                        help='텍스트가 말풍선 내에 있다고 판단할 최소 중첩 비율 (0.0-1.0)')
    parser.add_argument('--confidence', type=float, default=0.5, 
                        help='말풍선 감지 신뢰도 임계값 (0.0-1.0)')
    parser.add_argument('--jpeg_quality', type=int, default=95,
                        help='출력 이미지 JPEG 품질 (0-100)')
    parser.add_argument('--merge', action='store_true', default=True,
                        help='가까운 텍스트 박스 병합 활성화 (기본값: 활성화)')
    parser.add_argument('--no-merge', dest='merge', action='store_false',
                        help='텍스트 박스 병합 비활성화')
    parser.add_argument('--merge_distance', type=int, default=20,
                        help='텍스트 박스 병합 거리 임계값 (픽셀, 기본값: 20)')
    parser.add_argument('--merge_any_overlap', action='store_true', default=True,
                        help='겹치는 부분이 있는 모든 텍스트 박스 병합 (기본값: 활성화)')
    parser.add_argument('--no-merge_any_overlap', dest='merge_any_overlap', action='store_false',
                        help='겹침 기반 병합 비활성화, 거리만 사용')
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 출력 디렉토리 생성
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 파일명 추출
    image_basename = os.path.basename(args.image)
    name, ext = os.path.splitext(image_basename)
    
    # 현재 시간을 파일명에 추가
    current_time = time.strftime("%Y%m%d_%H%M%S")
    
    # 출력 경로 설정
    vis_output_path = os.path.join(args.output_dir, f"{current_time}_{name}_visualized.jpg")
    clean_output_path = os.path.join(args.output_dir, f"{current_time}_{name}_clean.jpg")
    json_output_path = os.path.join(args.output_dir, f"{current_time}_{name}_text.json")
    
    # 입력 이미지 품질 평가
    input_quality = assess_jpeg_quality(args.image)
    print(f"\n원본 이미지 JPEG 품질: {input_quality if input_quality is not None else '평가 불가'}")
    
    # 말풍선 OCR 프로세서 초기화
    processor = SpeechBubbleOCR(
        model_path=args.model,
        azure_api_key=args.api_key,
        azure_endpoint=args.endpoint,
        lang=args.lang,
        confidence_threshold=args.confidence
    )
    
    # 텍스트 박스 병합 설정
    processor.merge_boxes = args.merge
    processor.merge_distance_threshold = args.merge_distance
    processor.merge_any_overlap = args.merge_any_overlap
    
    print(f"이미지 처리 중: {args.image}")
    print(f"사용 모델: {args.model}")
    print(f"말풍선 감지 신뢰도 임계값: {args.confidence}")
    print(f"텍스트-말풍선 중첩 비율 임계값: {args.overlap}")
    print(f"출력 이미지 JPEG 품질 설정: {args.jpeg_quality}")
    
    merge_mode = "비활성화"
    if args.merge:
        if args.merge_any_overlap:
            merge_mode = f"활성화 (겹치는 모든 박스 병합, 거리 임계값: {args.merge_distance}px)"
        else:
            merge_mode = f"활성화 (거리 기반 병합, 임계값: {args.merge_distance}px)"
    
    print(f"텍스트 박스 병합: {merge_mode}")
    
    # 말풍선 내 텍스트만 처리
    text_results, clean_image = processor.process_image(
        args.image, 
        overlap_threshold=args.overlap
    )
    
    # 결과 시각화
    result_image = processor.visualize_results(args.image)
    
    # JPEG 품질 설정하여 결과 저장
    cv2.imwrite(vis_output_path, result_image, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
    cv2.imwrite(clean_output_path, clean_image, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
    
    # 처리된 이미지 품질 평가
    vis_quality = assess_jpeg_quality(vis_output_path)
    clean_quality = assess_jpeg_quality(clean_output_path)
    
    # JSON 형식으로 텍스트 결과 저장
    json_data = {
        "image": args.image,
        "total_texts": len(text_results),
        "image_quality": {
            "input": input_quality,
            "visualized": vis_quality,
            "clean": clean_quality
        },
        "texts": []
    }
    
    for idx, (key, item) in enumerate(text_results.items()):
        text_entry = {
            "id": idx,
            "text": item.get('text', ''),
            "bbox": item.get('bbox', []),
            "confidence": item.get('confidence', 0.0)
        }
        json_data["texts"].append(text_entry)
    
    with open(json_output_path, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)
    
    print(f"\n처리 완료!!")
    print(f"결과 시각화 이미지: {vis_output_path}")
    print(f"텍스트 삭제된 이미지: {clean_output_path}")
    print(f"추출된 텍스트 (JSON): {json_output_path}")
    print(f"말풍선 내 텍스트 개수: {len(text_results)}")
    print(f"\n이미지 품질 비교:")
    print(f"- 원본 이미지: {input_quality if input_quality is not None else '평가 불가'}")
    print(f"- 시각화 이미지: {vis_quality if vis_quality is not None else '평가 불가'}")
    print(f"- 클린 이미지: {clean_quality if clean_quality is not None else '평가 불가'}")

if __name__ == "__main__":
    main() 