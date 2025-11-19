from fastapi import FastAPI, File, UploadFile, Form, HTTPException
import uvicorn


app = FastAPI(title="ANPR", version="1.0")

@app.post("/process_anpr")
async def process_anpr(
    image: UploadFile = File(...)
):
    
    
    # return {
    #     "code": 200,
    #     "status": "success"
    #     # "image_name": image.filename
    # }
    
    # Validate
    if not image.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        raise HTTPException(status_code=400, detail="Invalid image format. Only PNG, JPG, and JPEG are allowed.")
    if image.content_type not in ["image/png", "image/jpeg"]:
        raise HTTPException(status_code=400, detail="Invalid content type. Only PNG and JPEG images are allowed.")
    
    
    # If you want to convert to numpy / PIL:
    from PIL import Image
    from io import BytesIO
    
    
    
    image_bytes = await image.read()
    # Read image bytes
    img = Image.open(BytesIO(image_bytes))

    # You can save image or process OCR/YOLO here
    # Example: save to disk
    with open(f"uploads/{image.filename}", "wb") as f:
        f.write(image_bytes)

    return {
        "code": 200,
        "status": "success",
        "image_name": image.filename
    }
    
    
    
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=3535,
        reload=True
    )    