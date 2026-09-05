from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import os
import json
from supabase import create_client, Client
from dotenv import load_dotenv
import time
from typing import Optional, List
import traceback
import logging
from batch_process import process_images_batch

# 로깅 설정을 DEBUG 레벨로 변경
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 환경 변수 로드 전 현재 디렉토리 확인
current_dir = os.getcwd()
logger.debug(f"Current working directory: {current_dir}")
logger.debug(f"Looking for .env file in: {current_dir}")

# .env 파일 존재 여부 확인
env_file_path = os.path.join(current_dir, '.env')
if os.path.exists(env_file_path):
    logger.debug(f".env file found at: {env_file_path}")
else:
    logger.warning(f".env file not found at: {env_file_path}")

# 환경 변수 로드
load_dotenv()

# Azure 환경 변수 확인
azure_api_key = os.getenv('AZURE_API_KEY')
azure_endpoint = os.getenv('AZURE_ENDPOINT')

logger.debug(f"AZURE_API_KEY loaded: {'Yes' if azure_api_key else 'No'}")
logger.debug(f"AZURE_ENDPOINT loaded: {'Yes' if azure_endpoint else 'No'}")
if azure_api_key:
    # API 키의 처음 4자리만 표시하여 보안 유지
    logger.debug(f"AZURE_API_KEY first 4 chars: {azure_api_key[:4]}***")
if azure_endpoint:
    logger.debug(f"AZURE_ENDPOINT value: {azure_endpoint}")

app = FastAPI()

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Supabase 클라이언트 초기화
supabase: Client = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY")
)

class ProcessRequest(BaseModel):
    input_dir: str
    episode_title: str
    series_id: int
    episode_number: int

class DeleteSeriesRequest(BaseModel):
    series_id: int

class DeleteEpisodeRequest(BaseModel):
    series_id: int
    episode_id: int

@app.post("/process-images")
async def process_images(
    files: List[UploadFile] = File(...),
    episode_title: str = Form(...),
    series_id: str = Form(...),
    episode_number: str = Form(...)
):
    try:
        logger.info(f"Processing request - Episode: {episode_title}, Series: {series_id}, Number: {episode_number}")
        
        # 임시 디렉토리 생성
        temp_dir = f"temp/{series_id}/{episode_number}"
        os.makedirs(temp_dir, exist_ok=True)
        logger.debug(f"Created temp directory: {temp_dir}")

        # 업로드된 파일들 저장
        saved_files = []
        for file in files:
            # 파일 이름에서 특수문자 제거 및 안전한 파일명으로 변환
            safe_filename = "".join(c for c in file.filename if c.isalnum() or c in ('-', '_', '.'))
            file_location = os.path.join(temp_dir, safe_filename)
            
            try:
                logger.debug(f"Saving file: {safe_filename}")
                with open(file_location, "wb") as buffer:
                    content = await file.read()
                    buffer.write(content)
                saved_files.append(file_location)
                logger.debug(f"Successfully saved file: {file_location}")
            except Exception as e:
                logger.error(f"Error saving file {safe_filename}: {str(e)}")
                logger.error(traceback.format_exc())
                continue

        if not saved_files:
            logger.error("No files were successfully processed")
            return JSONResponse(
                status_code=400,
                content={"error": "No files were successfully processed"}
            )

        # 환경 변수에서 API 키와 엔드포인트 가져오기
        api_key = os.getenv('AZURE_API_KEY')
        endpoint = os.getenv('AZURE_ENDPOINT')

        logger.debug(f"API Key exists: {bool(api_key)}, Endpoint exists: {bool(endpoint)}")

        if not api_key or not endpoint:
            logger.error("Azure API credentials not configured")
            return JSONResponse(
                status_code=500,
                content={"error": "Azure API credentials not configured"}
            )

        # 배치 처리 함수 호출
        try:
            logger.info("Starting batch processing")
            result = process_images_batch(
                input_dir=temp_dir,
                api_key=api_key,
                endpoint=endpoint
            )
            logger.info("Batch processing completed successfully")

            # Supabase Storage에 파일 업로드
            try:
                logger.info("Uploading processed files to Supabase")
                
                # 정리된 이미지 업로드
                clean_image_path = result['clean_image_path']
                storage_image_path = f"episodes/{series_id}/{episode_number}/clean_image.png"
                
                with open(clean_image_path, "rb") as f:
                    supabase.storage.from_("webtoon-images").upload(
                        storage_image_path,
                        f
                    )
                logger.debug(f"Uploaded clean image to {storage_image_path}")

                # JSON 데이터 업로드
                json_path = result['json_path']
                storage_json_path = f"episodes/{series_id}/{episode_number}/text_data.json"
                
                with open(json_path, "rb") as f:
                    supabase.storage.from_("webtoon-data").upload(
                        storage_json_path,
                        f
                    )
                logger.debug(f"Uploaded JSON data to {storage_json_path}")

                # 공개 URL 생성
                clean_image_url = supabase.storage.from_("webtoon-images").get_public_url(storage_image_path)
                json_data_url = supabase.storage.from_("webtoon-data").get_public_url(storage_json_path)

                logger.info("File uploads completed successfully")
                
                return {
                    "clean_image_url": clean_image_url,
                    "json_data_url": json_data_url,
                    "total_texts": result['total_texts'],
                    "processing_time": result['processing_time']
                }

            except Exception as e:
                logger.error(f"Supabase upload error: {str(e)}")
                logger.error(traceback.format_exc())
                return JSONResponse(
                    status_code=500,
                    content={"error": f"Failed to upload files to Supabase: {str(e)}"}
                )

        except Exception as e:
            logger.error(f"Image processing error: {str(e)}")
            logger.error(traceback.format_exc())
            return JSONResponse(
                status_code=500,
                content={"error": f"Image processing error: {str(e)}"}
            )

    except Exception as e:
        logger.error(f"Server error: {str(e)}")
        logger.error(traceback.format_exc())
        return JSONResponse(
            status_code=500,
            content={"error": f"Server error: {str(e)}"}
        )

def format_error_message(error):
    """에러 메시지를 문자열로 변환"""
    if isinstance(error, HTTPException):
        return error.detail
    if isinstance(error, dict):
        return str(error.get('message', '알 수 없는 오류가 발생했습니다.'))
    return str(error)

@app.delete("/series/{series_id}")
async def delete_series(series_id: int):
    try:
        # 시리즈 존재 여부 확인
        series = supabase.table("series").select("*").eq("id", series_id).single().execute()
        
        if not series.data:
            raise HTTPException(status_code=404, detail=f"시리즈 ID {series_id}를 찾을 수 없습니다.")

        # 시리즈의 모든 에피소드 조회
        episodes = supabase.table("episodes").select("*").eq("series_id", series_id).execute()
        
        # 각 에피소드의 저장소 파일 삭제
        storage_errors = []
        for episode in episodes.data:
            try:
                # 이미지 파일 삭제
                image_path = f"episodes/{series_id}/{episode['episode_number']}/clean_image.png"
                supabase.storage.from_("webtoon-images").remove([image_path])
                
                # JSON 파일 삭제
                json_path = f"episodes/{series_id}/{episode['episode_number']}/text_data.json"
                supabase.storage.from_("webtoon-data").remove([json_path])
            except Exception as e:
                storage_errors.append(f"에피소드 {episode['id']} 파일 삭제 실패: {format_error_message(e)}")

        # 시리즈의 모든 에피소드 삭제
        try:
            episodes_result = supabase.table("episodes").delete().eq("series_id", series_id).execute()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"에피소드 삭제 중 오류 발생: {format_error_message(e)}")

        # 시리즈 삭제
        try:
            series_result = supabase.table("series").delete().eq("id", series_id).execute()
            if not series_result.data:
                raise HTTPException(status_code=500, detail="시리즈 삭제 중 오류가 발생했습니다.")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"시리즈 삭제 중 오류 발생: {format_error_message(e)}")

        response_message = "시리즈가 성공적으로 삭제되었습니다."
        if storage_errors:
            response_message += f" (경고: {'; '.join(storage_errors)})"

        return {"message": response_message}

    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=format_error_message(e))

@app.delete("/episodes/{episode_id}")
async def delete_episode(episode_id: int, series_id: int):
    try:
        # 에피소드 정보 조회
        episode = supabase.table("episodes").select("*").eq("id", episode_id).single().execute()
        
        if not episode.data:
            raise HTTPException(status_code=404, detail=f"에피소드 ID {episode_id}를 찾을 수 없습니다.")

        if episode.data["series_id"] != series_id:
            raise HTTPException(status_code=400, detail="에피소드가 지정된 시리즈에 속하지 않습니다.")

        storage_errors = []
        # 저장소 파일 삭제
        try:
            # 이미지 파일 삭제
            image_path = f"episodes/{series_id}/{episode.data['episode_number']}/clean_image.png"
            supabase.storage.from_("webtoon-images").remove([image_path])
            
            # JSON 파일 삭제
            json_path = f"episodes/{series_id}/{episode.data['episode_number']}/text_data.json"
            supabase.storage.from_("webtoon-data").remove([json_path])
        except Exception as e:
            storage_errors.append(f"파일 삭제 실패: {format_error_message(e)}")

        # 에피소드 삭제
        try:
            result = supabase.table("episodes").delete().eq("id", episode_id).execute()
            if not result.data:
                raise HTTPException(status_code=500, detail="에피소드 삭제 중 오류가 발생했습니다.")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"에피소드 삭제 중 오류 발생: {format_error_message(e)}")

        response_message = "에피소드가 성공적으로 삭제되었습니다."
        if storage_errors:
            response_message += f" (경고: {'; '.join(storage_errors)})"

        return {"message": response_message}

    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=format_error_message(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5001, log_level="debug") 