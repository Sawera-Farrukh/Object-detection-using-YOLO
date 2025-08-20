"""
Real-time object detection using Ultralytics YOLO (v8)

Features:
- Load pretrained YOLO model (default: yolov8n.pt)
- Run live detection from webcam or video file
- Draw bounding boxes, labels, and confidence
- Adjustable inference size and device

Usage:
    python main.py            # run webcam (default camera 0)
    python main.py --source 0 --model yolov8n.pt
    python main.py --source path/to/video.mp4

"""




import time
from pathlib import Path

import cv2
from ultralytics import YOLO


def draw_boxes(frame, boxes, scores, class_ids, class_names):
    """Draw bounding boxes and labels on the frame."""
    for (x1, y1, x2, y2), conf, cls in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        label = f"{class_names[int(cls)]}: {conf:.2f}"
        # Draw rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # Draw label background
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), (0, 255, 0), -1)
        cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)


def main():
    # Set your video file path here
    video_path = "Funniest Cat Video Compilation 2024.mp4"  # <-- Replace with your video filename

    # Load model
    model = YOLO('yolov8n.pt')  # You can use other YOLOv8 weights

    # Video capture from file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f'Failed to open video: {video_path}')

    # Prepare output writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    out_path = Path('output_detected 2.mp4')
    out_writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    print(f'Output will be saved to: {out_path.resolve()}')

    # Class names
    class_names = model.names if hasattr(model, 'names') else {i: str(i) for i in range(1000)}

    prev_time = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print('End of video.')
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = model.predict(source=rgb, device='cpu', imgsz=640, conf=0.25, iou=0.45, verbose=False)[0]

        boxes, scores, class_ids = [], [], []
        if results.boxes is not None and len(results.boxes) > 0:
            for box in results.boxes:
                xyxy = box.xyxy.cpu().numpy().tolist()[0]
                conf = float(box.conf.cpu().numpy().tolist()[0]) if hasattr(box, 'conf') else float(box.conf)
                cls = int(box.cls.cpu().numpy().tolist()[0]) if hasattr(box, 'cls') else int(box.cls)
                boxes.append(xyxy)
                scores.append(conf)
                class_ids.append(cls)

        draw_boxes(frame, boxes, scores, class_ids, class_names)

        # FPS calculation
        curr_time = time.time()
        fps_text = 1.0 / (curr_time - prev_time) if prev_time else 0.0
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {fps_text:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        cv2.imshow('YOLO Video Detection', frame)
        out_writer.write(frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out_writer.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()






