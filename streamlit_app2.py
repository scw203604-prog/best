import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
import time
import random

# Page Configuration
st.set_page_config(
    page_title="AI Object Detector",
    page_icon="🔍",
    layout="centered"
)

# Custom CSS for aesthetics and animations
st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #ff4b4b;
        color: white;
    }
    .title-text {
        text-align: center;
        color: #1E1E1E;
        padding-bottom: 20px;
    }
    
    /* Flying Bear Animation */
    @keyframes moveRight {
        0% { transform: translateX(-200px); opacity: 0; }
        10% { opacity: 1; }
        90% { opacity: 1; }
        100% { transform: translateX(120vw); opacity: 0; }
    }
    
    .bear-swarm-container {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        overflow: hidden;
        pointer-events: none;
        z-index: 9999;
    }

    .flying-bear {
        position: absolute;
        font-size: 60px;
        animation: moveRight 5s linear infinite;
    }
    </style>
    """, unsafe_allow_html=True)

# Image Links (Professional fallbacks)
BEAR_IMAGE = "https://images.unsplash.com/photo-1582268611958-ebfd161ef9cf?auto=format&fit=crop&q=80&w=400"
CAMERA_IMAGE = "https://images.unsplash.com/photo-1516035069371-29a1b244cc32?auto=format&fit=crop&q=80&w=400"

def main():
    st.markdown("<h1 class='title-text'>🔍 YOLO Real-time Object Detection</h1>", unsafe_allow_html=True)
    
    # Placeholder for the flying bear swarm
    bear_animation_placeholder = st.empty()

    # Pre-generate 50 bears with random positions and delays for the swarm effect
    # We only inject this when detected
    bear_html = '<div class="bear-swarm-container">'
    for i in range(500):
        top_pos = random.randint(5, 85) # Random vertical position
        delay = random.uniform(0, 15)   # Random start delay
        size = random.randint(150, 500)   # Random size
        bear_html += f'<div class="flying-bear" style="top: {top_pos}%; left: -100px; animation-delay: {delay}s; font-size: {size}px;">🧸</div>'
    bear_html += '</div>'

    # Model Loading
    @st.cache_resource
    def get_model():
        try:
            return YOLO("best.pt")
        except Exception as e:
            st.error(f"Error loading model 'best.pt': {e}")
            return None

    model = get_model()
    
    if model:
        st.sidebar.title("Settings")
        conf_thres = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)
        
        # UI Layout
        col1, col2 = st.columns([3, 1])
        
        with col2:
            st.info("🎯 Detection Alerts")
            alert_placeholder = st.empty()
            image_placeholder = st.empty()
            run_detector = st.toggle("🚀 Start Detector", value=False)
            
        with col1:
            frame_placeholder = st.empty()
            if not run_detector:
                frame_placeholder.image("https://images.unsplash.com/photo-1518770660439-4636190af475?auto=format&fit=crop&q=80&w=800", caption="Detector Standby")

        if run_detector:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Could not open webcam. Please check permissions.")
                return

            try:
                while run_detector:
                    ret, frame = cap.read()
                    if not ret:
                        st.error("Failed to Capture Video")
                        break
                    
                    # Inference
                    results = model(frame, conf=conf_thres, stream=True, verbose=False)
                    
                    # Detection State
                    detected_names = []
                    annotated_frame = frame.copy()

                    # Process Results
                    for r in results:
                        annotated_frame = r.plot()
                        for box in r.boxes:
                            cls_id = int(box.cls[0])
                            detected_names.append(model.names[cls_id])
                    
                    # Render Main Frame
                    rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)
                    
                    # Update Visual Alerts & Animation
                    if "haribo-webcam" in detected_names:
                        alert_placeholder.success("🧸 Haribo Detected!")
                        image_placeholder.image(BEAR_IMAGE, caption="Nano Banana Bear", use_container_width=True)
                        # Inject flying bear swarm HTML
                        bear_animation_placeholder.markdown(bear_html, unsafe_allow_html=True)
                    elif "webcam" in detected_names:
                        alert_placeholder.warning("📷 Webcam Detected!")
                        image_placeholder.image(CAMERA_IMAGE, caption="Nano Banana Camera", use_container_width=True)
                        bear_animation_placeholder.empty()
                    else:
                        alert_placeholder.empty()
                        image_placeholder.empty()
                        bear_animation_placeholder.empty()
                    
                    time.sleep(0.01)
                    
            except Exception as e:
                st.error(f"Runtime error: {e}")
            finally:
                cap.release()
    else:
        st.error("Model file 'best.pt' not found in the current directory.")

if __name__ == "__main__":
    main()
