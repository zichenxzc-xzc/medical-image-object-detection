# object_detection_app.py - Gradio web demo for chest X-ray abnormality detection
import gradio as gr
from ultralytics import YOLO

# load trained model (weights not included in this repo; train with src/train.py first)
model = YOLO('weights/best.pt')

def detect(image, conf_threshold=0.25):
    if image is None:
        return None, "Please upload an image."
    
    results = model(image, conf=conf_threshold)
    annotated_img = results[0].plot()[..., ::-1] #BGR -> RGB for display
    
    boxes = results[0].boxes
    if len(boxes) == 0:
        return annotated_img, "No abnormalities detected."
    
    report = f"Detected {len(boxes)} finding(s):\n\n"
    for i, box in enumerate(boxes, 1):
        name = model.names[int(box.cls[0])]
        conf = float(box.conf[0])
        report += f"{i}. {name} - confidence: {conf:.1%}\n"
    return annotated_img, report

demo = gr.Interface(
    fn=detect,
    inputs=[
        gr.Image(type="numpy", label="Upload chest X-ray"),
        gr.Slider(0.1, 0.9, value=0.25, label="Confidence threshold"),
    ],
    outputs=[
        gr.Image(type="numpy", label="Detections"),
        gr.Textbox(label="Report", lines=10),
    ],
    title="Chest X-Ray Abnormality Detection (YOLOv5su)",
    description="Upload a chest X-ray to detect and localize 14 types of thoracic abnormality.",
    theme="soft",
    allow_flagging="never",
)

if __name__ == "__main__":
    demo.launch(inbrowser=True)   # opens http://localhost:7860
