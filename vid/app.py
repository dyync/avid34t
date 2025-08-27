import uvicorn
import redis.asyncio as redis
import time
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from datetime import datetime
import os
from diffusers import StableVideoDiffusionPipeline
from diffusers.utils import export_to_video
from PIL import Image
import torch
import logging

LOG_PATH = './logs'
LOGFILE_CONTAINER = f'{LOG_PATH}/logfile_container_video.log'
os.makedirs(os.path.dirname(LOGFILE_CONTAINER), exist_ok=True)
logging.basicConfig(filename=LOGFILE_CONTAINER, level=logging.INFO, 
                   format='[%(asctime)s - %(name)s - %(levelname)s - %(message)s]')
logging.info(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] started logging in {LOGFILE_CONTAINER}')

current_pipeline = None

def load_pipeline(model_id, torch_dtype, variant):
    try:
        global current_pipeline
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [load_pipeline] trying to load pipeline: {model_id}')
        
        if current_pipeline is None:
            print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [load_pipeline] Loading model onto multiple GPUs...')
            print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [load_pipeline] Available GPUs: {torch.cuda.device_count()}')
            
            current_pipeline = StableVideoDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                variant=variant
            )
            
            # Distribute model components across both GPUs
            # Move UNet to GPU 0 (usually the most memory-intensive)
            current_pipeline.unet = current_pipeline.unet.to('cuda:0')
            print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [load_pipeline] UNet moved to GPU 0')
            
            # Move VAE to GPU 1 (decoder/encoder)
            current_pipeline.vae = current_pipeline.vae.to('cuda:1')
            print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [load_pipeline] VAE moved to GPU 1')
            
            # Move scheduler and other components to GPU 0
            current_pipeline.scheduler = current_pipeline.scheduler.to('cuda:0')
            
            # Handle feature extractor if it exists
            if hasattr(current_pipeline, 'feature_extractor'):
                current_pipeline.feature_extractor = current_pipeline.feature_extractor.to('cuda:0')
            
            # Enable memory optimizations
            current_pipeline.enable_vae_slicing()
            print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [load_pipeline] VAE slicing enabled')
            
            print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [load_pipeline] Model successfully distributed across GPUs 0 and 1')
            
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [load_pipeline] [success] Pipeline loaded!')
        return True
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [load_pipeline] [error] Failed to load pipeline: {e}')
        raise

def generate_video(model_id, input_image_path, torch_dtype, variant, 
                  decode_chunk_size=8, motion_bucket_id=180, noise_aug_strength=0.1,
                  output_path="output_svd.mp4", fps=10):
    try:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [generate_video] trying to load pipeline: {model_id}')
        load_pipeline(model_id, torch_dtype, variant)
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [generate_video] Pipeline loaded!')
        
        # Load input image
        input_image = Image.open(input_image_path)
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [generate_video] Input image loaded: {input_image.size}')
        
        start_time = time.time()
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [generate_video] generating video from image: {input_image_path}')
        
        # Generate video frames using multi-GPU setup
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [generate_video] Starting video generation with multi-GPU...')
        frames = current_pipeline(
            input_image,
            decode_chunk_size=decode_chunk_size,
            motion_bucket_id=motion_bucket_id,
            noise_aug_strength=noise_aug_strength
        ).frames[0]
        
        # Export to video file
        export_to_video(frames, output_path, fps=fps)
        
        processing_time = time.time() - start_time
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [generate_video] finished generating video! Saved to {output_path} in {processing_time:.2f}s')
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [generate_video] Generated {len(frames)} frames')
        
        return {
            "output_path": output_path,
            "processing_time": f"{processing_time:.2f}s",
            "status": "success",
            "frames_generated": len(frames),
            "gpus_used": f"GPU 0 and GPU 1"
        }
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [generate_video] [error]: {e}')
        return {
            "error": str(e),
            "status": "failed"
        }

redis_connection = None

def start_redis(req_redis_port):
    try:
        r = redis.Redis(host="redis", port=req_redis_port, db=0)
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [start_redis] Redis started successfully.')
        return r
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [START] [start_redis] Failed to start Redis on port {req_redis_port}: {e}')
        raise

app = FastAPI()

@app.get("/")
async def root():
    return 'Hello from video generation server with Multi-GPU support!'

@app.get("/videos/{video_name}")
async def get_video(video_name: str):
    """
    Serve generated MP4 videos.
    Example: /videos/output_svd.mp4
    """
    video_path = f"./{video_name}"
    if not os.path.exists(video_path):
        raise HTTPException(status_code=404, detail="Video not found")
    if not video_name.lower().endswith('.mp4'):
        raise HTTPException(status_code=400, detail="Only MP4 files are supported")
    return FileResponse(video_path, media_type="video/mp4")

@app.get("/gpu_status")
async def gpu_status():
    """Check GPU status and memory usage"""
    try:
        gpu_info = []
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            memory_allocated = torch.cuda.memory_allocated(i) / 1024**3
            memory_reserved = torch.cuda.memory_reserved(i) / 1024**3
            gpu_info.append({
                "gpu_id": i,
                "name": gpu_name,
                "memory_allocated_gb": round(memory_allocated, 2),
                "memory_reserved_gb": round(memory_reserved, 2)
            })
        
        return JSONResponse({
            "gpu_count": torch.cuda.device_count(),
            "gpus": gpu_info,
            "model_loaded": current_pipeline is not None
        })
    except Exception as e:
        return JSONResponse({"error": str(e)})

@app.post("/generate")
async def generate(request: Request):
    try:
        req_data = await request.json()
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [generate] req_data > {req_data}')
        logging.info(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [generate] req_data > {req_data}')
        
        if req_data["method"] == "status":
            return JSONResponse({"result_status": 200, "result_data": "ok"})
            
        if req_data["method"] == "generate_video":
            print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [generate_video] trying to generate video...')
            logging.info(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [generate_video] trying to generate video...')
            
            result = generate_video(
                req_data["model_id"],
                req_data["input_image_path"],
                eval(req_data["torch_dtype"]),
                req_data.get("variant", "fp16"),
                req_data.get("decode_chunk_size", 8),
                req_data.get("motion_bucket_id", 180),
                req_data.get("noise_aug_strength", 0.1),
                req_data.get("output_path", "output_svd.mp4"),
                req_data.get("fps", 10)
            )
            
            return JSONResponse({"result_status": 200, "result_data": result})
            
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')
        return JSONResponse({"result_status": 500, "result_data": str(e)})

@app.on_event("startup")
async def startup_event():
    """Initialize on startup"""
    print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [STARTUP] Server starting with {torch.cuda.device_count()} GPUs')
    for i in range(torch.cuda.device_count()):
        gpu_name = torch.cuda.get_device_name(i)
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] [STARTUP] GPU {i}: {gpu_name}')

if __name__ == "__main__":
    # Set environment variables for better memory management
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    uvicorn.run(
        app, 
        host=os.getenv("VID_IP", "0.0.0.0"), 
        port=int(os.getenv("VID_PORT", "41054"))
    )