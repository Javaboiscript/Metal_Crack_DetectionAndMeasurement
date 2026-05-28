import streamlit as st
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
import io

from metal_resnet import generate_mask, get_test_transform, analyze_crack_mask


# ============================================================================
# STREAMLIT PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Metal Crack Analysis System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main { padding-top: 0rem; }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)


# ============================================================================
# CACHE MODEL LOADING
# ============================================================================

@st.cache_resource
def load_model(model_path, device):
    """Load the pre-trained UNet model."""
    try:
        import segmentation_models_pytorch as smp
        
        model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=1,
            classes=1
        ).to(device)
        
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


# ============================================================================
# PROCESSING FUNCTIONS
# ============================================================================

def process_image(image_file, model, device, test_transform, confidence_threshold, calibration_mm=75.0, min_component=10):
    """Process uploaded image: generate mask and analyze cracks."""
    try:
        # Save uploaded file temporarily
        with open("temp_image.jpg", "wb") as f:
            f.write(image_file.getbuffer())
        
        # Generate mask
        pred_binary, pred_confidence, original_image = generate_mask(
            "temp_image.jpg",
            model,
            device,
            test_transform,
            threshold=confidence_threshold
        )
        
        # Analyze crack
        results = analyze_crack_mask(
            pred_binary,
            known_image_length_mm=calibration_mm,
            min_component_size=min_component
        )
        
        # Clean up
        Path("temp_image.jpg").unlink()
        
        return {
            "original": original_image,
            "mask": pred_binary,
            "confidence": pred_confidence,
            "analysis": results
        }
    
    except Exception as e:
        st.error(f"Error processing image: {e}")
        return None


def create_visualization(original, mask, confidence, analysis):
    """Create visualization of results."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle("Crack Detection & Analysis Results", fontsize=16, fontweight='bold')
    
    # Original image
    axes[0, 0].imshow(original, cmap='gray')
    axes[0, 0].set_title("Original Image")
    axes[0, 0].axis('off')
    
    # Confidence map
    im1 = axes[0, 1].imshow(confidence, cmap='hot')
    axes[0, 1].set_title("Model Confidence Heatmap")
    axes[0, 1].axis('off')
    plt.colorbar(im1, ax=axes[0, 1], label='Confidence')
    
    # Binary mask
    axes[0, 2].imshow(mask, cmap='gray')
    axes[0, 2].set_title("Segmentation Mask")
    axes[0, 2].axis('off')
    
    # Skeleton
    axes[1, 0].imshow(analysis['skeleton'], cmap='gray')
    axes[1, 0].set_title("Crack Skeleton (Centerline)")
    axes[1, 0].axis('off')
    
    # Distance map
    im2 = axes[1, 1].imshow(analysis['dist_map'], cmap='viridis')
    axes[1, 1].set_title("Distance Map (Width Info)")
    axes[1, 1].axis('off')
    plt.colorbar(im2, ax=axes[1, 1], label='Distance (px)')
    
    # Overlay
    overlay = original.copy()
    overlay = cv2.cvtColor(overlay.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    overlay[mask > 0] = [0, 255, 0]  # Green for detected cracks
    axes[1, 2].imshow(overlay)
    axes[1, 2].set_title("Crack Overlay (Green)")
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    return fig


# ============================================================================
# MAIN APP
# ============================================================================

def main():
    # Header
    st.title("🔍 Metal Crack Analysis System")
    st.markdown("""
    **Automated Detection, Segmentation & Measurement of Metal Surface Cracks**
    
    This application uses deep learning to detect cracks and measure their length and width.
    """)
    
    # Sidebar - Configuration
    st.sidebar.header("⚙️ Configuration")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st.sidebar.info(f"📱 Using device: **{device}**")
    
    # Model path
    model_path = "model/best_modelv2(100ep).pth"
    if not Path(model_path).exists():
        st.sidebar.error(f"❌ Model not found at: {model_path}")
        st.stop()
    
    # Load model
    with st.spinner("Loading model..."):
        model = load_model(model_path, device)
    
    if model is None:
        st.stop()
    
    st.sidebar.success("✅ Model loaded successfully")
    
    # Hyperparameters
    confidence_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.05,
        help="Lower = more sensitive, Higher = more conservative"
    )
    
    calibration_mm = st.sidebar.number_input(
        "Image Width Calibration (mm)",
        min_value=10,
        max_value=500,
        value=75,
        help="Known width of the image in real-world units"
    )
    
    min_component = st.sidebar.number_input(
        "Min Component Size (pixels)",
        min_value=1,
        max_value=100,
        value=10,
        help="Minimum size to consider as valid crack"
    )
    
    # Main content - Two columns
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📤 Upload & Process")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Upload a metal surface image",
            type=["jpg", "jpeg", "png", "bmp"],
            help="Grayscale or color image of metal surface"
        )
        
        if uploaded_file is not None:
            # Process image
            st.info("🔄 Processing image...")
            
            test_transform = get_test_transform()
            results = process_image(
                uploaded_file,
                model,
                device,
                test_transform,
                confidence_threshold,
                calibration_mm=calibration_mm,
                min_component=min_component
            )
            
            if results is not None:
                st.success("✅ Analysis complete!")
                
                # Store in session state for display
                st.session_state.results = results
                st.session_state.calibration_mm = calibration_mm
                st.session_state.min_component = min_component
    
    with col2:
        st.header("📊 Quick Info")
        if st.session_state.results is not None:
            analysis = st.session_state.results["analysis"]
            
            st.metric(
                "Total Crack Length",
                f"{analysis['total_length_mm']:.2f} mm"
            )
            
            st.metric(
                "Max Width",
                f"{analysis['max_width_mm']:.3f} mm"
            )
            
            st.metric(
                "Mean Width",
                f"{analysis['mean_width_mm']:.3f} mm"
            )
            
            st.metric(
                "# of Components",
                f"{analysis['component_count']}"
            )
    
    # Results display
    if st.session_state.results is not None:
        st.divider()
        st.header("🎨 Visualization & Detailed Results")
        
        # Main visualization
        original = st.session_state.results["original"]
        mask = st.session_state.results["mask"]
        confidence = st.session_state.results["confidence"]
        analysis = st.session_state.results["analysis"]
        
        fig = create_visualization(original, mask, confidence, analysis)
        st.pyplot(fig)
        
        # Detailed metrics in tabs
        tab1, tab2, tab3 = st.tabs(["📈 Summary", "🔍 Per-Component", "📋 Data Export"])
        
        with tab1:
            st.subheader("Overall Analysis Summary")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Length (mm)", f"{analysis['total_length_mm']:.2f}")
            with col2:
                st.metric("Total Length (px)", f"{analysis['total_length_px']:.0f}")
            with col3:
                st.metric("Max Width (mm)", f"{analysis['max_width_mm']:.3f}")
            with col4:
                st.metric("Mean Width (mm)", f"{analysis['mean_width_mm']:.3f}")
            
            # Width statistics
            widths = np.array(analysis['widths_mm'])
            if len(widths) > 0:
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Min Width (mm)", f"{np.min(widths):.3f}")
                with col2:
                    st.metric("Std Width (mm)", f"{np.std(widths):.3f}")
                with col3:
                    st.metric("Median Width (mm)", f"{np.median(widths):.3f}")
                with col4:
                    st.metric("Total Pixels", f"{len(widths)}")
            
            # Width distribution plot
            if len(widths) > 0:
                st.subheader("Width Distribution")
                fig_hist, ax = plt.subplots(figsize=(10, 4))
                ax.hist(widths, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
                ax.set_xlabel("Width (mm)")
                ax.set_ylabel("Frequency")
                ax.set_title("Crack Width Distribution")
                ax.grid(True, alpha=0.3)
                st.pyplot(fig_hist)
        
        with tab2:
            st.subheader("Per-Component Analysis")
            
            components = analysis['component_summaries']
            if components:
                for comp in components:
                    # Prefer path-based length (centerline). Fall back to MST if not present.
                    comp_len_mm = comp.get('path_length_mm', comp.get('mst_length_mm', 0.0))
                    comp_len_px = comp.get('path_length_px', comp.get('mst_length_px', 0.0))
                    with st.expander(f"Component #{comp['component_id']} - {comp_len_mm:.2f}mm"):
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Length (mm)", f"{comp_len_mm:.2f}")
                            st.metric("Length (px)", f"{comp_len_px:.0f}")
                        
                        with col2:
                            st.metric("Max Width (mm)", f"{comp['max_width_mm']:.3f}")
                            st.metric("Mean Width (mm)", f"{comp['mean_width_mm']:.3f}")
                        
                        with col3:
                            st.metric("# Points", f"{comp['points']}")
                            st.metric("ID", f"{comp['component_id']}")
            else:
                st.warning("No crack components detected")
        
        with tab3:
            st.subheader("Data Export")
            
            # Summary data
            summary_data = {
                "Metric": [
                    "Total Crack Length (mm)",
                    "Total Crack Length (px)",
                    "Max Width (mm)",
                    "Mean Width (mm)",
                    "Number of Components",
                    "Calibration (mm/px)",
                    "Image Calibration (mm)"
                ],
                "Value": [
                    f"{analysis['total_length_mm']:.4f}",
                    f"{analysis['total_length_px']:.4f}",
                    f"{analysis['max_width_mm']:.6f}",
                    f"{analysis['mean_width_mm']:.6f}",
                    f"{analysis['component_count']}",
                    f"{analysis['alpha_c']:.6f}",
                    f"{st.session_state.calibration_mm}"
                ]
            }
            
            import pandas as pd
            df_summary = pd.DataFrame(summary_data)
            st.dataframe(df_summary, use_container_width=True)
            
            # Component details table
            if components:
                st.subheader("Component Details")
                df_components = pd.DataFrame(components)
                st.dataframe(df_components, use_container_width=True)
                
                # Download buttons
                csv = df_components.to_csv(index=False)
                st.download_button(
                    label="📥 Download Component Data (CSV)",
                    data=csv,
                    file_name="crack_analysis_components.csv",
                    mime="text/csv"
                )
            
            # Width data export
            if len(widths) > 0:
                width_data = {
                    "Width_mm": widths,
                    "Width_px": widths / analysis['alpha_c']
                }
                df_widths = pd.DataFrame(width_data)
                
                csv_widths = df_widths.to_csv(index=False)
                st.download_button(
                    label="📥 Download Width Data (CSV)",
                    data=csv_widths,
                    file_name="crack_widths.csv",
                    mime="text/csv"
                )
        
        # Download processed images
        st.divider()
        st.subheader("📥 Download Processed Images")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Save mask as image
            mask_uint8 = (mask * 255).astype(np.uint8)
            _, mask_buffer = cv2.imencode('.png', mask_uint8)
            st.download_button(
                label="Download Mask (PNG)",
                data=mask_buffer.tobytes(),
                file_name="crack_mask.png",
                mime="image/png"
            )
        
        with col2:
            # Save skeleton as image
            skeleton_uint8 = (analysis['skeleton'] * 255).astype(np.uint8)
            _, skeleton_buffer = cv2.imencode('.png', skeleton_uint8)
            st.download_button(
                label="Download Skeleton (PNG)",
                data=skeleton_buffer.tobytes(),
                file_name="crack_skeleton.png",
                mime="image/png"
            )
        
        with col3:
            # Save visualization
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=150, bbox_inches='tight')
            buf.seek(0)
            st.download_button(
                label="Download Visualization (PNG)",
                data=buf.getvalue(),
                file_name="crack_analysis_visualization.png",
                mime="image/png"
            )


# ============================================================================
# RUN APP
# ============================================================================

if __name__ == "__main__":
    # Initialize session state
    if "results" not in st.session_state:
        st.session_state.results = None
    
    main()
