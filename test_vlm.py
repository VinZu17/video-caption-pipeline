import sys
import cv2
import time
from transformers import AutoProcessor, AutoModelForImageTextToText
import torch

def test():
    model_id = "HuggingFaceTB/SmolVLM-Base"
    print("Loading processor...")
    processor = AutoProcessor.from_pretrained(model_id)
    print("Loading model...")
    model = AutoModelForImageTextToText.from_pretrained(model_id, device_map="cpu", torch_dtype=torch.float32)
    print("Model loaded")
    
    # Grab a frame from the video
    cap = cv2.VideoCapture("/mnt/usb0/Video by izeah01_.mp4")
    ret, frame = cap.read()
    cap.release()
    if not ret:
        print("Failed to read frame")
        return
    
    # Convert to PIL
    from PIL import Image
    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    
    prompt = "Describe this video frame in detail. Focus on: people/objects, actions, scene setting, visible text, and notable visual cues. Be concise but specific."
    
    inputs = processor(text=prompt, images=pil, return_tensors="pt")
    
    print("Generating...")
    start = time.time()
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=150)
    elapsed = time.time() - start
    text = processor.decode(output[0], skip_special_tokens=True)
    print(f"Generated in {elapsed:.2f}s")
    print("Answer:", text)

if __name__ == "__main__":
    test()
