from fastapi import FastAPI, File, UploadFile, Form, HTTPException
import uvicorn
from main import ANPRProcessor
import os

os.makedirs("uploads", exist_ok=True)
os.makedirs("outputs", exist_ok=True)


app = FastAPI(title="ANPR", version="1.0")

@app.post("/process_anpr")
async def process_anpr(image: UploadFile = File(...)):

    # Validate file type
    if image.content_type not in ["image/png", "image/jpeg"]:
        raise HTTPException(status_code=400, detail="Invalid content type.")

    # Read image bytes
    image_bytes = await image.read()

    # Save uploaded file to disk (REQUIRED for cv2.imread)
    upload_path = f"uploads/{image.filename}"
    with open(upload_path, "wb") as f:
        f.write(image_bytes)

    # Create processor
    processor = ANPRProcessor(model_path="model.pt", ocr_lang="en")

    # Prepare output path
    output_path = f"outputs/annotated_{image.filename}"

    # Run ANPR
    try:
        results, annotated_img = processor.process_image(
            image_path=upload_path,
            save_path=output_path,
            show=False
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "code": 200,
        "status": "success",
        "results": results
    }


    
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=3535, reload=True)
