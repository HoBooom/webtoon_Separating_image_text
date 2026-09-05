#!/usr/bin/env python3
"""
웹툰 이미지 배치 처리 스크립트

여러 웹툰 이미지를 한 번에 처리하여 말풍선 내 텍스트를 추출하고 제거합니다.
"""

import os
import cv2
import argparse
import glob
import time
import json
import logging
import traceback
from tqdm import tqdm
from speech_bubble_ocr import SpeechBubbleOCR

# 로깅 설정
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def process_image(processor, image_path, output_dir, overlap, merge_distance, visualize=False):
    """
    단일 이미지 처리 및 결과 저장
    
    Args:
        processor: SpeechBubbleOCR 인스턴스
        image_path: 처리할 이미지 경로
        output_dir: 결과 저장 디렉토리
        overlap: 텍스트-말풍선 중첩 비율 임계값
        merge_distance: 텍스트 박스 병합 거리 임계값
        visualize: 시각화 이미지 생성 여부
        
    Returns:
        추출된 텍스트 수
    """
    logger.debug(f"Processing image: {image_path}")
    logger.debug(f"Output directory: {output_dir}")
    logger.debug(f"Parameters - overlap: {overlap}, merge_distance: {merge_distance}, visualize: {visualize}")
    
    try:
        # 파일명 추출
        image_basename = os.path.basename(image_path)
        name, ext = os.path.splitext(image_basename)
        logger.debug(f"Image basename: {image_basename}, name: {name}, extension: {ext}")
        
        # 현재 시간을 파일명에 추가
        current_time = time.strftime("%Y%m%d_%H%M%S")
        
        # JPEG형식으로 저장 (시간 추가)
        clean_output_path = os.path.join(output_dir, f"{current_time}_{name}_clean.jpeg")
        json_output_path = os.path.join(output_dir, f"{current_time}_{name}_text.json")
        
        logger.debug(f"Clean output path: {clean_output_path}")
        logger.debug(f"JSON output path: {json_output_path}")
        
        # 말풍선 내 텍스트만 처리
        logger.info("Starting text extraction and processing...")
        text_results, clean_image = processor.process_image(
            image_path, 
            overlap_threshold=overlap,
            merge_distance=merge_distance
        )
        logger.debug(f"Text extraction completed. Found {len(text_results)} text regions")
        
        if clean_image is None:
            logger.error("Failed to process image: clean_image is None")
            return 0, None, None
        
        # PNG형식으로 저장
        logger.debug("Saving clean image...")
        save_success = cv2.imwrite(clean_output_path, clean_image)
        if not save_success:
            logger.error(f"Failed to save clean image to {clean_output_path}")
            return 0, None, None
        logger.debug("Clean image saved successfully")
        
        # JSON 형식으로 텍스트 결과 저장
        json_data = {
            "image": image_path,
            "total_texts": len(text_results),
            "merge_enabled": processor.merge_boxes,
            "merge_distance": processor.merge_distance_threshold if processor.merge_boxes else None,
            "merge_any_overlap": processor.merge_any_overlap if processor.merge_boxes else None,
            "default_font_settings": {
                "font_path": "/System/Library/Fonts/Supplemental/NotoSansKR.ttc",  # 구글 Noto Sans Korean 폰트 기본 경로
                "font_size": 18,
                "font_weight": "bold",
                "text_align": "center"
            },
            "texts": []
        }
        
        for idx, (key, item) in enumerate(text_results.items()):
            text_entry = {
                "id": idx,
                "text": item.get('text', ''),
                "bbox": item.get('bbox', []),
                "confidence": item.get('confidence', 0),
            }
            json_data["texts"].append(text_entry)
        
        logger.debug("Saving JSON data...")
        with open(json_output_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        logger.debug("JSON data saved successfully")
        
        # 시각화 이미지 생성 (선택사항)
        if visualize:
            logger.debug("Creating visualization...")
            vis_output_path = os.path.join(output_dir, f"{current_time}_{name}_visualized{ext}")
            result_image = processor.visualize_results(image_path)
            cv2.imwrite(vis_output_path, result_image)
            logger.debug(f"Visualization saved to {vis_output_path}")
        
        return len(text_results), clean_output_path, json_output_path
        
    except Exception as e:
        logger.error(f"Error in process_image: {str(e)}")
        logger.error(f"Stack trace: {traceback.format_exc()}")
        return 0, None, None

def process_images_batch(input_dir, api_key, endpoint):
    """
    이미지 배치 처리 함수
    
    Args:
        input_dir (str): 입력 이미지가 있는 디렉토리 경로
        api_key (str): Azure API 키
        endpoint (str): Azure 엔드포인트
    
    Returns:
        dict: 처리 결과를 담은 딕셔너리
    """
    logger.debug(f"Starting batch processing")
    logger.debug(f"Input directory: {input_dir}")
    logger.debug(f"API key exists: {'Yes' if api_key else 'No'}")
    logger.debug(f"Endpoint exists: {'Yes' if endpoint else 'No'}")
    
    try:
        start_time = time.time()
        
        # OCR 처리기 초기화
        logger.info("Initializing OCR processor...")
        ocr = SpeechBubbleOCR(
            model_path="kitsumed/yolov8m_seg-speech-bubble",  # Hugging Face 모델
            azure_api_key=api_key,
            azure_endpoint=endpoint,
            lang="ko"
        )
        logger.debug("OCR processor initialized successfully")
        
        # 디렉토리 내 이미지 파일 찾기
        logger.debug("Searching for image files...")
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png','*.JPEG']:
            found_files = glob.glob(os.path.join(input_dir, ext))
            logger.debug(f"Found {len(found_files)} files with extension {ext}")
            image_files.extend(found_files)
        
        if not image_files:
            logger.error(f"No image files found in directory: {input_dir}")
            return {"error": "No image files found in the input directory"}
        
        logger.debug(f"Total images found: {len(image_files)}")
        
        # 모든 이미지 처리
        processed_files = []
        total_texts_count = 0
        
        for image_file in tqdm(image_files, desc="Processing images"):
            logger.info(f"Processing image: {image_file}")
            texts_count, clean_path, json_path = process_image(
                processor=ocr,
                image_path=image_file,
                output_dir=input_dir,
                overlap=0.5,
                merge_distance=20,
                visualize=True
            )
            
            if clean_path and json_path:
                processed_files.append({
                    "original": image_file,
                    "clean_image": clean_path,
                    "json_data": json_path,
                    "text_count": texts_count
                })
                total_texts_count += texts_count
            else:
                logger.error(f"Failed to process image: {image_file}")
        
        processing_time = time.time() - start_time
        logger.info(f"Processing completed in {processing_time:.2f} seconds")
        
        if not processed_files:
            logger.error("No files were successfully processed")
            return {"error": "No files were successfully processed"}
        
        result = {
            "processed_files": processed_files,
            "total_files": len(processed_files),
            "total_texts": total_texts_count,
            "processing_time": processing_time
        }
        
        logger.debug(f"Processing results: {result}")
        return result
        
    except Exception as e:
        logger.error(f"Error in process_images_batch: {str(e)}")
        logger.error(f"Stack trace: {traceback.format_exc()}")
        return {"error": str(e)}

def main():
    parser = argparse.ArgumentParser(description='웹툰 이미지 배치 처리 스크립트')
    parser.add_argument('--input_dir', required=True, help='입력 이미지가 있는 디렉토리')
    parser.add_argument('--api_key', required=True, help='Azure API 키')
    parser.add_argument('--endpoint', required=True, help='Azure 엔드포인트')
    
    args = parser.parse_args()
    
    try:
        logger.info("Starting main process...")
        result = process_images_batch(args.input_dir, args.api_key, args.endpoint)
        
        if "error" in result:
            logger.error(f"Processing failed: {result['error']}")
            print(f"오류 발생: {result['error']}")
            return
            
        logger.info("Processing completed successfully")
        print("처리 완료:")
        print(f"정리된 이미지: {result['processed_files'][0]['clean_image']}")
        print(f"텍스트 데이터: {result['processed_files'][0]['json_data']}")
        print(f"추출된 텍스트 수: {result['total_texts']}")
        print(f"처리 시간: {result['processing_time']}초")
    except Exception as e:
        logger.error(f"Error in main: {str(e)}")
        logger.error(f"Stack trace: {traceback.format_exc()}")
        print(f"오류 발생: {str(e)}")

if __name__ == "__main__":
    main() 