# app.py - MNIST Digit Recognition with Enhanced Letter Detection
import streamlit as st
import torch
from torch import nn
from torchvision import transforms
from PIL import Image
import numpy as np
from streamlit_drawable_canvas import st_canvas
import time
import pandas as pd
from datetime import datetime

# ============ Page Configuration ============
st.set_page_config(
    page_title="MNIST Digit Recognition System", 
    page_icon="✍️", 
    layout="wide"
)

# ============ CSS Styling ============
st.markdown("""
    <style>
    .main-header {
        font-size: 2.8rem;
        font-weight: 800;
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .sub-header {
        font-size: 1.1rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 1.5rem;
        text-align: center;
        color: white;
        box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4);
    }
    .digit-display {
        font-size: 6rem;
        font-weight: 900;
        margin: 0.3rem 0;
        text-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    .confidence-bar {
        background: rgba(255,255,255,0.25);
        border-radius: 1rem;
        height: 1.8rem;
        overflow: hidden;
        margin: 0.8rem 0;
        box-shadow: inset 0 2px 4px rgba(0,0,0,0.1);
    }
    .confidence-fill {
        background: linear-gradient(90deg, #4CAF50, #8BC34A, #FFD700);
        height: 100%;
        border-radius: 1rem;
        transition: width 0.8s ease;
        box-shadow: 0 2px 10px rgba(76, 175, 80, 0.4);
    }
    .invalid-message {
        background: #ff6b6b;
        color: white;
        padding: 1.5rem;
        border-radius: 1rem;
        text-align: center;
        font-size: 1.2rem;
        animation: shake 0.5s;
    }
    @keyframes shake {
        0%, 100% { transform: translateX(0); }
        25% { transform: translateX(-10px); }
        75% { transform: translateX(10px); }
    }
    .success-badge {
        background: #4CAF50;
        color: white;
        padding: 0.3rem 1.2rem;
        border-radius: 2rem;
        font-weight: 600;
        display: inline-block;
    }
    .warning-badge {
        background: #FFA726;
        color: white;
        padding: 0.3rem 1.2rem;
        border-radius: 2rem;
        font-weight: 600;
        display: inline-block;
    }
    .stButton > button {
        border-radius: 0.8rem !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4) !important;
    }
    </style>
""", unsafe_allow_html=True)

# ============ Model Definition ============
class MNISTModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(128*7*7, 10)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.classifier(x)
        return x

# ============ Load Model ============
@st.cache_resource
def load_model():
    model = MNISTModel()
    try:
        model.load_state_dict(torch.load("models/digit_recognition_0.pth", map_location=torch.device('cpu'), weights_only=False))
        model.eval()
        return model
    except FileNotFoundError:
        st.error("❌ Model file not found! Please upload 'digit_recognition_0.pth' to the models/ folder.")
        return None

model = load_model()

# ============ Helper Functions for Validation ============
def validate_digit_image(img_array):
    """
    Comprehensive validation to check if the drawing is a valid digit
    """
    if img_array is None:
        return False, "No drawing detected", 0
    
    white_pixels = np.sum(img_array > 50)
    total_pixels = img_array.size
    
    if white_pixels < total_pixels * 0.03:
        return False, "Please draw a digit first", 0
    
    coords = np.where(img_array > 50)
    if len(coords[0]) > 0:
        min_row, max_row = np.min(coords[0]), np.max(coords[0])
        min_col, max_col = np.min(coords[1]), np.max(coords[1])
        
        height = max_row - min_row
        width = max_col - min_col
        
        if height < 8 or width < 8:
            return False, "Drawing too small, please draw larger", 0
        
        # Messiness detection - count transitions
        horizontal_transitions = 0
        vertical_transitions = 0
        
        for row in range(28):
            for col in range(27):
                if (img_array[row, col] > 50) != (img_array[row, col+1] > 50):
                    horizontal_transitions += 1
        
        for row in range(27):
            for col in range(28):
                if (img_array[row, col] > 50) != (img_array[row+1, col] > 50):
                    vertical_transitions += 1
        
        total_transitions = horizontal_transitions + vertical_transitions
        
        if total_transitions > 800:
            return False, "Drawing too messy, please draw a clear digit", 0
        
        aspect_ratio = height / (width + 1)
        if aspect_ratio > 3 or aspect_ratio < 0.3:
            return False, "Drawing too elongated, please draw a normal digit", 0
    
    return True, "Valid", white_pixels

def detect_letter_shape(img_array):
    """
    Enhanced detection to identify letters vs digits
    Returns: (is_letter, reason)
    """
    coords = np.where(img_array > 50)
    if len(coords[0]) == 0:
        return False, ""
    
    min_row, max_row = np.min(coords[0]), np.max(coords[0])
    min_col, max_col = np.min(coords[1]), np.max(coords[1])
    
    height = max_row - min_row
    width = max_col - min_col
    aspect_ratio = height / (width + 1)
    
    # ============ 1. Aspect Ratio Check ============
    # Digits typically have aspect ratio between 0.5 and 2.0
    # Letters like 'I', 'L', 'T' are too tall
    if aspect_ratio > 2.2:
        return True, f"Letter-like shape (too tall: {aspect_ratio:.1f}:1)"
    
    # Letters like 'O', 'S', 'U' are too wide
    if aspect_ratio < 0.45:
        return True, f"Letter-like shape (too wide: {aspect_ratio:.1f}:1)"
    
    # ============ 2. Symmetry Check ============
    # Letters like 'A', 'M', 'W' have symmetry
    # Digits like 0, 8, 3 also have symmetry, so this is not definitive
    
    # ============ 3. Diagonal Stroke Detection ============
    # Letters with diagonals: A, K, M, N, V, W, X, Y, Z
    # Digits with diagonals: 4, 7 (some styles)
    # Count diagonal pixels
    diag_pixels = 0
    for i in range(10, 18):
        for j in range(10, 18):
            # Check main diagonals
            if i+5 < 28 and j+5 < 28:
                if img_array[i, j] > 50 and img_array[i+5, j+5] > 50:
                    diag_pixels += 1
            if i+5 < 28 and j-5 >= 0:
                if img_array[i, j] > 50 and img_array[i+5, j-5] > 50:
                    diag_pixels += 1
    
    # ============ 4. Top Point Detection (Letter A) ============
    # Letter 'A' has a distinct top point/small gap
    # Check the top region for convergence
    top_rows = img_array[:12, :]
    top_white = np.sum(top_rows > 50)
    
    # Check if drawing converges at top (typical for A)
    if top_white > 0:
        top_width_ratio = np.sum(top_rows > 50) / (height * width + 1)
        
        # Letter A often has a pointy top
        # Check if top is narrower than middle
        top_region = img_array[:8, :]
        mid_region = img_array[10:18, :]
        
        top_pixels = np.sum(top_region > 50)
        mid_pixels = np.sum(mid_region > 50)
        
        if top_pixels > 0 and mid_pixels > 0:
            top_width = np.max(np.where(top_region > 50)[1]) - np.min(np.where(top_region > 50)[1]) + 1 if np.any(top_region > 50) else 0
            mid_width = np.max(np.where(mid_region > 50)[1]) - np.min(np.where(mid_region > 50)[1]) + 1 if np.any(mid_region > 50) else 0
            
            if top_width > 0 and mid_width > 0:
                width_ratio = top_width / mid_width
                # If top is much narrower than middle, could be 'A'
                if width_ratio < 0.6:
                    return True, "Letter-like shape (pointy top, resembles 'A' or 'V')"
    
    # ============ 5. Horizontal Strokes Detection ============
    # Letters like A, E, F, H, T have horizontal lines
    # Digits also have horizontal lines, so this is a heuristic
    
    # Count horizontal runs in each row
    horizontal_runs = 0
    for row in range(28):
        row_data = img_array[row, :] > 50
        for col in range(1, 28):
            if row_data[col] and not row_data[col-1]:
                horizontal_runs += 1
    
    # ============ 6. Vertical Strokes Detection ============
    # Letters like H, I, K, L, M, N have strong vertical components
    vertical_runs = 0
    for col in range(28):
        col_data = img_array[:, col] > 50
        for row in range(1, 28):
            if col_data[row] and not col_data[row-1]:
                vertical_runs += 1
    
    # ============ 7. Specific Letter Features ============
    # Check for cross-like shape (letter X, +)
    # Check four quadrants for similar density (can indicate O, S, X)
    
    quadrant_1 = np.sum(img_array[:14, :14] > 50)  # Top-left
    quadrant_2 = np.sum(img_array[:14, 14:] > 50)  # Top-right
    quadrant_3 = np.sum(img_array[14:, :14] > 50)  # Bottom-left
    quadrant_4 = np.sum(img_array[14:, 14:] > 50)  # Bottom-right
    
    total_quadrants = quadrant_1 + quadrant_2 + quadrant_3 + quadrant_4 + 1
    
    # Letter O/S/X have balanced quadrants
    q1_ratio = quadrant_1 / total_quadrants
    q2_ratio = quadrant_2 / total_quadrants
    q3_ratio = quadrant_3 / total_quadrants
    q4_ratio = quadrant_4 / total_quadrants
    
    # If all quadrants have similar density (like O or X), but not a digit
    # This is a strong indicator of letters like O, S, X
    q_variance = np.var([q1_ratio, q2_ratio, q3_ratio, q4_ratio])
    
    if q_variance < 0.02 and aspect_ratio > 0.7 and aspect_ratio < 1.5:
        # Check if it has strong diagonal components (X)
        if diag_pixels > 30:
            return True, "Letter-like shape (balanced quadrants with diagonals, resembles 'X' or 'O')"
    
    # ============ 8. Letter 'A' Specific Check ============
    # Letter A has: pointy top, diagonal sides, horizontal bar in middle
    # Check for horizontal bar in middle
    middle_row = img_array[12:16, :]
    middle_white = np.sum(middle_row > 50)
    
    # Check if there's a horizontal bar (continuous white pixels in middle)
    horizontal_bar_detected = False
    for row in range(12, 16):
        row_data = img_array[row, :] > 50
        max_run = 0
        current_run = 0
        for val in row_data:
            if val:
                current_run += 1
                max_run = max(max_run, current_run)
            else:
                current_run = 0
        if max_run > 10:  # Significant horizontal run
            horizontal_bar_detected = True
    
    if horizontal_bar_detected and top_white > 0:
        # Check if sides are diagonal (converging at top)
        left_diag = 0
        right_diag = 0
        for i in range(5, 15):
            if i < 28:
                # Left diagonal (top to bottom)
                if img_array[i, 5 + i//2] > 50:
                    left_diag += 1
                # Right diagonal (top to bottom)
                if img_array[i, 22 - i//2] > 50:
                    right_diag += 1
        
        if left_diag > 5 and right_diag > 5:
            return True, "Letter 'A' detected (pointy top with diagonal sides and horizontal bar)"
    
    # ============ 9. Combined Heuristic ============
    # If many strokes and complex shape, likely a letter
    total_strokes = horizontal_runs + vertical_runs
    
    if total_strokes > 60 and aspect_ratio > 0.5 and aspect_ratio < 2.0:
        return True, f"Complex shape detected ({total_strokes} strokes) - likely a letter"
    
    return False, ""

# ============ Header ============
st.markdown('<div class="main-header">✍️ Intelligent Digit Recognition System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">CNN-based Real-time Handwritten Digit Classification with 99.43% Accuracy</div>', unsafe_allow_html=True)

# ============ Sidebar ============
with st.sidebar:
    st.markdown("### 🧠 System Architecture")
    st.markdown("""
    ┌─────────────────────┐
│ Input (28×28) │
└─────────┬───────────┘
▼
┌─────────────────────┐
│ Conv2D (32) + ReLU │
├─────────────────────┤
│ Conv2D (64) + ReLU │
├─────────────────────┤
│ MaxPool2D (2×2) │
└─────────┬───────────┘
▼
┌─────────────────────┐
│ Conv2D (64) + ReLU │
├─────────────────────┤
│ Conv2D (128) + ReLU│
├─────────────────────┤
│ MaxPool2D (2×2) │
└─────────┬───────────┘
▼
┌─────────────────────┐
│ Flatten │
├─────────────────────┤
│ Dropout (0.5) │
├─────────────────────┤
│ Linear (→ 10) │
└─────────────────────┘
""")

st.markdown("### 📊 Performance Metrics")
col_m1, col_m2 = st.columns(2)
with col_m1:
    st.metric("Test Accuracy", "99.43%", "✅")
with col_m2:
    st.metric("Training Time", "~2 min", "⚡")

col_m3, col_m4 = st.columns(2)
with col_m3:
    st.metric("Parameters", "192K", "🎯")
with col_m4:
    st.metric("Misclassifications", "57/10,000", "📊")

st.markdown("### 📁 Dataset")
st.markdown("""
- **MNIST** (Modified NIST)
- 70,000 grayscale images
- 28×28 pixels each
- 10 digit classes (0-9)
""")

st.markdown("---")
st.markdown("### ⚙️ Settings")
confidence_threshold = st.slider(
    "Confidence Threshold",
    min_value=50,
    max_value=95,
    value=70,
    step=5,
    help="Minimum confidence required to accept a prediction"
) / 100

# ============ Main Layout ============
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown("### 🎨 Drawing Canvas")
    st.markdown("*Draw a single digit (0-9) clearly in the canvas below*")

if "canvas_key" not in st.session_state:
    st.session_state.canvas_key = "canvas"

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

canvas_result = st_canvas(
    fill_color="black",
    stroke_width=20,
    stroke_color="white",
    background_color="black",
    width=280,
    height=280,
    drawing_mode="freedraw",
    key=st.session_state.canvas_key
)

col_btn1, col_btn2, col_btn3 = st.columns(3)

with col_btn1:
    predict_clicked = st.button("🔍 Predict", use_container_width=True, type="primary")

with col_btn2:
    reset_clicked = st.button("🔄 Clear", use_container_width=True)

with col_btn3:
    if st.button("📊 History", use_container_width=True):
        st.session_state.show_history = not st.session_state.get("show_history", False)

if reset_clicked:
    st.session_state.canvas_key = "canvas_" + str(np.random.randint(0, 10000))
    st.rerun()

with col2:
    st.markdown("### 🎯 Prediction Result")

if predict_clicked:
    if model is None:
        st.error("❌ Model not loaded. Please check the models folder.")
    
    elif canvas_result.image_data is not None:
        img_array = canvas_result.image_data[:, :, 0].astype(np.uint8)
        
        # ============ STEP 1: Input Validation ============
        is_valid, message, white_pixels = validate_digit_image(img_array)
        
        if not is_valid:
            st.markdown(f"""
            <div class="invalid-message">
                ⚠️ {message}<br>
                <span style="font-size:0.9rem; opacity:0.9;">
                    Please draw a clear, single digit (0-9)
                </span>
            </div>
            """, unsafe_allow_html=True)
            
            st.session_state.prediction_history.append({
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "digit": "Invalid",
                "confidence": 0,
                "status": "❌"
            })
        
        else:
            # ============ STEP 2: Letter Detection ============
            is_letter, letter_reason = detect_letter_shape(img_array)
            
            if is_letter:
                st.markdown(f"""
                <div class="invalid-message" style="background: #FF6B6B;">
                    ⚠️ {letter_reason}<br>
                    <span style="font-size:0.9rem; opacity:0.9;">
                        Please draw a digit (0-9) only, not a letter.
                    </span>
                </div>
                """, unsafe_allow_html=True)
                
                st.session_state.prediction_history.append({
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "digit": "Letter/Invalid",
                    "confidence": 0,
                    "status": "❌"
                })
            
            else:
                # ============ STEP 3: Model Prediction ============
                img = Image.fromarray(img_array)
                img = img.resize((28, 28)).convert('L')
                
                transform = transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,))
                ])
                
                img_tensor = transform(img).unsqueeze(0)
                
                start_time = time.time()
                with torch.no_grad():
                    outputs = model(img_tensor)
                    probabilities = torch.nn.functional.softmax(outputs, dim=1)
                    confidence, predicted = torch.max(probabilities, dim=1)
                    top_probs, top_indices = torch.topk(probabilities, 3)
                inference_time = (time.time() - start_time) * 1000
                
                # ============ STEP 4: Confidence Check ============
                if confidence.item() < confidence_threshold:
                    st.markdown(f"""
                    <div class="invalid-message" style="background: #FFA726;">
                        ⚠️ Low Confidence ({confidence.item()*100:.1f}%)<br>
                        <span style="font-size:0.9rem; opacity:0.9;">
                            Please draw more clearly. Threshold: {confidence_threshold*100:.0f}%
                        </span>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.session_state.prediction_history.append({
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "digit": f"{predicted.item()} (Low Confidence)",
                        "confidence": confidence.item()*100,
                        "status": "⚠️"
                    })
                
                else:
                    # ============ STEP 5: Display Prediction ============
                    st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
                    
                    col_pred1, col_pred2, col_pred3 = st.columns([1, 2, 1])
                    
                    with col_pred1:
                        st.image(img, caption="Input (28×28)", width=80)
                    
                    with col_pred2:
                        st.markdown(f'<div class="digit-display">{predicted.item()}</div>', unsafe_allow_html=True)
                    
                    with col_pred3:
                        st.metric("Confidence", f"{confidence.item()*100:.1f}%")
                    
                    confidence_color = "#4CAF50" if confidence.item() > 0.85 else "#FFA726" if confidence.item() > 0.70 else "#FF6B6B"
                    st.markdown(f"""
                    <div style="margin: 0.5rem 0;">
                        <div style="display: flex; justify-content: space-between; font-size: 0.9rem;">
                            <span>Confidence</span>
                            <span>{confidence.item()*100:.1f}%</span>
                        </div>
                        <div class="confidence-bar">
                            <div class="confidence-fill" style="width: {confidence.item()*100}%; background: {confidence_color};"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if confidence.item() > 0.90:
                        st.markdown('<span class="success-badge">✅ High Confidence Prediction</span>', unsafe_allow_html=True)
                    elif confidence.item() > 0.70:
                        st.markdown('<span class="warning-badge">⚠️ Moderate Confidence</span>', unsafe_allow_html=True)
                    
                    st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Top-3 predictions
                    st.markdown("#### 📊 Top 3 Predictions")
                    chart_data = {
                        "Digit": [str(d.item()) for d in top_indices[0]],
                        "Probability (%)": [p.item()*100 for p in top_probs[0]]
                    }
                    st.bar_chart(chart_data, x="Digit", y="Probability (%)")
                    
                    # Additional metrics
                    col_metrics1, col_metrics2, col_metrics3, col_metrics4 = st.columns(4)
                    with col_metrics1:
                        st.metric("Inference Time", f"{inference_time:.1f}ms", "⚡")
                    with col_metrics2:
                        st.metric("Prediction", f"Digit {predicted.item()}")
                    with col_metrics3:
                        status = "✅" if confidence.item() > 0.85 else "⚠️"
                        st.metric("Status", status)
                    with col_metrics4:
                        st.metric("Model", "CNN", "🧠")
                    
                    st.session_state.prediction_history.append({
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "digit": str(predicted.item()),
                        "confidence": confidence.item()*100,
                        "status": "✅"
                    })
    
    else:
        st.warning("⚠️ Please draw a digit first before predicting!")

else:
    st.markdown("""
    <div style="text-align: center; padding: 3rem 1rem; background: linear-gradient(135deg, #f8f9fa, #e9ecef); border-radius: 1rem;">
        <h3 style="color: #999;">Draw a digit and click</h3>
        <p style="color: #aaa; font-size: 3rem;">✍️</p>
        <h3 style="color: #999;">Predict</h3>
        <p style="color: #ccc; font-size: 0.9rem;">System will validate your input automatically</p>
    </div>
    """, unsafe_allow_html=True)

# ============ History Section ============
if st.session_state.get("show_history", False):
    st.markdown("---")
    st.markdown("### 📋 Prediction History")

if len(st.session_state.prediction_history) > 0:
    df = pd.DataFrame(st.session_state.prediction_history)
    
    col_stat1, col_stat2, col_stat3 = st.columns(3)
    with col_stat1:
        st.metric("Total Predictions", len(df))
    with col_stat2:
        valid_count = len(df[df['status'] == '✅'])
        st.metric("Successful", valid_count)
    with col_stat3:
        accuracy = 100 * valid_count / len(df) if len(df) > 0 else 0
        st.metric("Success Rate", f"{accuracy:.1f}%")
    
    st.dataframe(
        df,
        column_config={
            "timestamp": "Time",
            "digit": "Predicted",
            "confidence": st.column_config.NumberColumn("Confidence", format="%.1f%%"),
            "status": "Status"
        },
        hide_index=True,
        use_container_width=True
    )
    
    if st.button("🗑️ Clear History"):
        st.session_state.prediction_history = []
        st.rerun()
else:
    st.info("No predictions yet. Draw and predict to see history!")

# ============ Footer ============
st.markdown("---")
st.markdown("""
<div style="display: flex; justify-content: space-between; align-items: center; color: #888; font-size: 0.8rem;">
<span>MNIST Digit Recognition System v2.0</span>
<span>Built with PyTorch, Streamlit | 99.43% Accuracy</span>
<span>CPE3633 - Artificial Intelligence</span>
</div>
""", unsafe_allow_html=True)

# ============ Tips ============
with st.expander("💡 Tips for Best Results"):
    st.markdown("""
| Tip | Description |
| :--- | :--- |
| **Draw Clearly** | Use thick, clear strokes |
| **Single Digit** | Draw only ONE digit at a time |
| **Center It** | Keep the digit in the center of the canvas |
| **White on Black** | Use white strokes on black background |
| **Confidence** | >90% = Excellent, 70-90% = Good, <70% = Try again |
| **Invalid Drawings** | System will reject letters, shapes, and messy drawings |
| **No Overwriting** | Don't write over the same area multiple times |
""")