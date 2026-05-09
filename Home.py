import streamlit as st
from streamlit_webrtc import webrtc_streamer
from ultralytics import YOLO
import av
import cv2
from collections import Counter
from datetime import datetime
import os


@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()




st.title("🎥 Live Object Detection & Tracing")
st.write("Real-time AI object detection and tracking using YOLOv8.")


if not os.path.exists("saved_frames"):
    os.makedirs("saved_frames")


object_counter = Counter()


alert_objects = ["cell phone", "bottle"]



def video_frame_callback(frame):
    img = frame.to_ndarray(format="bgr24")

    
    results = model.track(
        img,
        persist=True,
        conf=0.5,
        verbose=False
    )

    annotated_frame = results[0].plot()

    
    if results[0].boxes is not None:

        names = results[0].names

        for cls in results[0].boxes.cls:
            label = names[int(cls)]

            
            object_counter[label] += 1

            
            if label in alert_objects:
                st.warning(f"Alert: {label} detected!")

        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"saved_frames/frame_{timestamp}.jpg"

        cv2.imwrite(filename, annotated_frame)

    return av.VideoFrame.from_ndarray(
        annotated_frame,
        format="bgr24"
    )




webrtc_streamer(
    key="object-detection",
    video_frame_callback=video_frame_callback,
    async_processing=True,
    rtc_configuration={
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    },
    media_stream_constraints={
        "video": True,
        "audio": False
    },
)




st.subheader("📊 Object Counts")

if object_counter:
    for obj, count in object_counter.items():
        st.write(f"{obj}: {count}")
else:
    st.write("No objects detected yet.")