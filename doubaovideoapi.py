import os
import time
import json
from typing import Dict, Any, Optional
import torch
import av
from PIL import Image
import numpy as np
import requests
from fractions import Fraction
import base64
import imghdr
from comfy.comfy_types import IO, ComfyNodeABC
from comfy_api.input import VideoInput
from comfy_api.input_impl import VideoFromFile
import folder_paths

from volcenginesdkarkruntime import Ark

def _log_error(message):
    """统一的错误输出函数"""
    print(f"[GLM_Nodes] 错误：{message}")

def tensor2pil(image):
    return Image.fromarray(np.clip(255. * image.cpu().numpy().squeeze(), 0, 255).astype(np.uint8))

def pil2tensor(image):
    return torch.from_numpy(np.array(image).astype(np.float32) / 255.0).unsqueeze(0)

def create_empty_tensor():
    """创建一个正确格式的空张量"""
    return torch.zeros((1, 3, 512, 512))

def extract_frames_from_video(video_path):
    """Extract all frames from a video file"""
    frames = []
    
    try:
        container = av.open(video_path)
        for frame in container.decode(video=0):
            # Convert PyAV frame to PIL image
            img = frame.to_image()
            # Convert PIL image to tensor
            tensor = pil2tensor(img)
            frames.append(tensor)
        
        container.close()
        
        # If no frames were extracted, return None
        if not frames:
            return None
            
        # Stack all frames to create a batch tensor [N, C, H, W]
        return torch.cat(frames, dim=0)
        
    except Exception as e:
        print(f"Error extracting video frames: {str(e)}")
        return None

def query_task(client, task_id: str, max_retries: int = 15, wait_seconds: int = 10) -> Dict[str, Any]:
    """
    查询任务状态并等待任务完成
    
    Args:
        client: Ark客户端
        task_id: 任务ID
        max_retries: 最大重试次数
        wait_seconds: 每次查询间隔时间(秒)
    
    Returns:
        任务结果
    """
    for i in range(max_retries):
        print(f"检查任务状态, 尝试 {i+1}/{max_retries}...")
        
        try:
            status_resp = client.content_generation.tasks.get(task_id=task_id)
            
            if hasattr(status_resp, 'status'):
                status = status_resp.status
                print(f"状态: {status}")
                
                if status in ["succeeded", "failed"]:
                    return status_resp
            
            time.sleep(wait_seconds)
            
        except Exception as e:
            print(f"查询任务状态时出错: {e}")
            time.sleep(wait_seconds)
    
    return None

class DouBaoVideoGenerate(ComfyNodeABC):
    """
    DouBao视频生成节点
    基于火山引擎豆包图生视频API
    """
    
    def __init__(self):
        self.temp_dir = os.path.join(folder_paths.get_temp_directory(), "doubao")
        os.makedirs(self.temp_dir, exist_ok=True)
    
    # 修改返回类型为VIDEO和IMAGE
    RETURN_TYPES = (IO.VIDEO, "IMAGE")
    RETURN_NAMES = ("video", "frames")
    FUNCTION = "generate_video"
    CATEGORY = "hhy"
    
    # 定义节点输入参数
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "prompt": ("STRING", {"multiline": True, "default": "Transform this image into a cinematic scene with dynamic motion"}),
                "api_key": ("STRING", {"default": ""}),
                "model": (["doubao-seedance-1-0-lite-i2v-250428", "doubao-seedance-1-0-pro-250528"], {"default": "doubao-seedance-1-0-lite-i2v-250428"}),
                "resolution": (["1080p", "720p", "480p"], {"default": "720p"}),
                "ratio": (["adaptive", "16:9", "4:3", "1:1", "3:4", "9:16", "21:9", "9:21", "keep_ratio"], {"default": "adaptive"}),
                "duration": (["5", "10"], {"default": "5"}),
                "fps": (["24", "16"], {"default": "24"}),
                "seed": ("INT", {"default": 42, "min": -1, "max": 4294967295}),
            },
            "optional": {
                "watermark": (["false", "true"], {"default": "false"}),
                "camera_fixed": (["false", "true"], {"default": "false"}),
            }
        }
    
    def generate_video(self, image, prompt, api_key, model, resolution, ratio, duration, fps, seed, watermark="false", camera_fixed="false"):
        """
        生成视频
        """
        # 创建临时文件路径
        temp_image = os.path.join(self.temp_dir, "temp_doubao_input.png")
        temp_video = os.path.join(self.temp_dir, f"temp_doubao_output_{int(time.time())}.mp4")
        
        try:
            # 保存tensor图像为临时文件
            pil_image = tensor2pil(image)
            pil_image.save(temp_image)
            
            # 读取图片文件并编码为base64
            with open(temp_image, "rb") as f:
                image_data = f.read()
            
            # 检测图片格式
            img_format = imghdr.what(None, image_data)
            if img_format == 'jpeg':
                img_format = 'jpg'
            elif img_format is None:
                img_format = 'png'
            
            # 编码为Base64并按API要求的格式构建
            encoded_image = base64.b64encode(image_data).decode('utf-8')
            image_data_uri = f"data:image/{img_format};base64,{encoded_image}"
            
            # 构建完整提示词，带参数
            params = []
            params.append(f"rs {resolution}")
            params.append(f"--rt {ratio}")
            params.append(f"--dur {duration}")
            params.append(f"--fps {fps}")
            params.append(f"--wm {watermark}")
            params.append(f"--seed {seed}")
            params.append(f"--cf {camera_fixed}")
            
            full_prompt = f"{prompt} --{' '.join(params)}"
            print(f"完整提示词: {full_prompt}")
            #_log_error(f"完整提示词:: {full_prompt}")
            # 创建客户端
            client = Ark(api_key=api_key)
            
            # 准备请求内容
            content = [
                {"text": full_prompt, "type": "text"},
                {"image_url": {"url": image_data_uri}, "type": "image_url"}
            ]
            
            print("\n发送API请求...")
            resp = client.content_generation.tasks.create(
                model=model,
                content=content
            )
            
            print(f"API响应: {resp}")
            
            # 获取任务ID
            if not hasattr(resp, 'id'):
                print("错误: 响应中没有任务ID")
                raise Exception("No task ID in response")
            
            task_id = resp.id
            print(f"任务ID: {task_id}")
            
            # 查询任务状态并等待完成
            max_retries = 180  # 900秒 = 180次 * 5秒
            for i in range(max_retries):
                print(f"\n检查任务状态, 尝试 {i+1}/{max_retries}...")
                time.sleep(5)  # 每次检查间隔5秒
                
                status_resp = client.content_generation.tasks.get(task_id=task_id)
                
                if hasattr(status_resp, 'status'):
                    status = status_resp.status
                else:
                    status = "unknown"
                    
                print(f"状态: {status}")
                
                # 如果任务完成，退出循环
                if status in ["succeeded", "failed"]:
                    print("\n最终响应:")
                    print(status_resp)
                    
                    # 处理成功完成
                    if status == "succeeded" and hasattr(status_resp, 'content'):
                        if hasattr(status_resp.content, 'video_url'):
                            video_url = status_resp.content.video_url
                            print(f"\n视频生成成功!")
                            print(f"视频URL: {video_url}")
                            
                            try:
                                # 下载视频
                                response = requests.get(video_url)
                                with open(temp_video, "wb") as f:
                                    f.write(response.content)
                                print(f"视频已保存到: {temp_video}")
                                
                                # 创建视频对象和提取帧
                                video = VideoFromFile(temp_video)
                                frames = extract_frames_from_video(temp_video)
                                
                                if frames is not None:
                                    print(f"成功提取 {frames.shape[0]} 帧，形状: {frames.shape}")
                                    return (video, frames)
                                else:
                                    raise Exception("Failed to extract frames from video")
                            except Exception as e:
                                print(f"处理视频时出错: {e}")
                                raise e
                    break
            
            print("视频生成失败或无法获取结果")
            raise Exception("Video generation failed or no result available")
            
        except Exception as e:
            print(f"生成视频时出错: {e}")
            import traceback
            traceback.print_exc()
            raise e  # 让ComfyUI处理错误

# Node class mappings for ComfyUI
NODE_CLASS_MAPPINGS = {
    "DouBaoVideoGenerate": DouBaoVideoGenerate
}

# Display names for the UI
NODE_DISPLAY_NAME_MAPPINGS = {
    "DouBaoVideoGenerate": "DouBao Video Generate"
}
