import streamlit as st
from cctv_counter import CCTVCounter
from streamlit_drawable_canvas import st_canvas
import tempfile
import os
import subprocess
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from typing import Optional, List, Dict, Any

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CCTV Human Counter",
    page_icon="📷",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #0d1b2a 100%);
        border: 1px solid #2a5298;
        border-radius: 12px;
        padding: 20px 24px;
        text-align: center;
    }
    .metric-card h1 {
        font-size: 3rem;
        font-weight: 700;
        color: #60a5fa;
        margin: 0;
    }
    .metric-card p {
        font-size: 0.9rem;
        color: #94a3b8;
        margin: 4px 0 0 0;
    }
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: #e2e8f0;
        margin-bottom: 8px;
    }
    .rtsp-badge {
        display: inline-block;
        background: #dc2626;
        color: white;
        font-size: 0.7rem;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 99px;
        margin-left: 6px;
        vertical-align: middle;
        animation: pulse 1.5s infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def convert_to_h264(input_path: str) -> Optional[str]:
    """Re-encode video to H.264 so it plays in Streamlit's HTML5 player."""
    output_path = input_path.replace(".mp4", "_h264.mp4")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", input_path, "-vcodec", "libx264", output_path],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return output_path
    except subprocess.CalledProcessError:
        return None


def canvas_objects_to_polygon(
    objects: List[Dict[str, Any]], scale_x: float, scale_y: float
) -> Optional[np.ndarray]:
    """
    Convert drawable-canvas path objects into a scaled polygon array.
    Returns None when no valid polygon was drawn (< 3 points).
    """
    if not objects:
        return None

    points = []
    for obj in objects:
        if obj.get("type") == "path":
            for cmd in obj.get("path", []):
                if cmd[0] in ("M", "L"):
                    points.append([int(cmd[1] * scale_x), int(cmd[2] * scale_y)])

    return np.array(points) if len(points) >= 3 else None


def render_polygon_canvas(source: str, canvas_key: str) -> Optional[np.ndarray]:
    """
    Show the first frame of *source* (file path or RTSP URL) on a drawable
    canvas so the user can paint a polygon zone.
    Returns the polygon as a numpy array, or None (full-frame).
    """
    st.subheader("🖊️ Atur Area Deteksi (Opsional)")
    st.caption(
        "Gambar polygon pada frame di bawah untuk membatasi area deteksi. "
        "Lewati jika ingin full-frame."
    )

    first_frame = CCTVCounter.get_first_frame(source)
    if first_frame is None:
        st.warning("⚠️ Tidak dapat mengekstrak frame. Menggunakan full-frame.")
        return None

    CANVAS_WIDTH = 640
    orig_h, orig_w = first_frame.shape[:2]
    scale_ratio = CANVAS_WIDTH / orig_w
    canvas_h = int(orig_h * scale_ratio)

    canvas_result = st_canvas(
        fill_color="rgba(96, 165, 250, 0.15)",
        stroke_width=2,
        stroke_color="#60a5fa",
        background_image=Image.fromarray(first_frame),
        update_streamlit=True,
        width=CANVAS_WIDTH,
        height=canvas_h,
        drawing_mode="polygon",
        key=canvas_key,
    )

    polygon_points = None
    if canvas_result.json_data and canvas_result.json_data.get("objects"):
        polygon_points = canvas_objects_to_polygon(
            canvas_result.json_data["objects"],
            scale_x=orig_w / CANVAS_WIDTH,
            scale_y=orig_h / canvas_h,
        )
        if polygon_points is not None:
            st.success(f"✅ Polygon ditetapkan — **{len(polygon_points)} titik**.")
        else:
            st.warning("Polygon butuh ≥ 3 titik. Saat ini menggunakan full-frame.")
    else:
        st.caption("Belum ada polygon — seluruh frame akan digunakan.")

    return polygon_points


def render_results(result: dict, raw_output: str) -> None:
    """Render metric cards, line chart, video player, and download buttons."""
    st.divider()

    # Metric cards
    st.subheader("📊 Hasil Analisis")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <h1>{result['unique_count']}</h1>
                <p>👤 Total Individu Unik</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="metric-card">
                <h1>{result['average_count']}</h1>
                <p>📈 Rata-rata Orang per Frame</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Line chart
    st.subheader("📉 Kepadatan Orang per Frame")
    df = pd.DataFrame(result["frame_data"])
    df = df.rename(columns={"frame": "Frame", "count": "Jumlah Orang"})
    df = df.set_index("Frame")
    st.line_chart(df, height=300)

    # Convert to H.264 for browser playback
    with st.spinner("Mengonversi video ke H.264…"):
        converted_path = convert_to_h264(raw_output)

    if converted_path is None:
        st.error("❌ Konversi video gagal. File output tetap tersedia di disk.")
        return

    # Video player
    st.subheader("🎬 Output Video")
    with open(converted_path, "rb") as f:
        video_bytes = f.read()
    st.video(video_bytes, format="video/mp4")

    # Download buttons
    st.subheader("⬇️ Unduh Hasil")
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="📥 Download Video",
            data=video_bytes,
            file_name="output_annotated.mp4",
            mime="video/mp4",
            use_container_width=True,
        )
    with dl2:
        csv_data = df.reset_index().to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📋 Download CSV (per frame)",
            data=csv_data,
            file_name="frame_counts.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # Cleanup converted file
    try:
        os.remove(converted_path)
    except OSError:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Model options
# ─────────────────────────────────────────────────────────────────────────────
MODEL_OPTIONS = {
    "YOLOv8n  —  Paling cepat, akurasi lebih rendah": "yolov8n.pt",
    "YOLOv8m  —  Seimbang (default)": "yolov8m.pt",
    "YOLOv8l  —  Paling akurat, lebih lambat": "yolov8l.pt",
}


# ─────────────────────────────────────────────────────────────────────────────
# Main app
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Header ───────────────────────────────────────────────────────────────
    st.title("📷 CCTV Human Counter")
    st.write("Hitung jumlah orang dari footage CCTV atau stream RTSP langsung menggunakan YOLOv8.")
    st.divider()

    # ── Sidebar – Configuration ───────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Konfigurasi")

        st.markdown('<p class="section-header">Model YOLO</p>', unsafe_allow_html=True)
        model_label = st.selectbox(
            "Pilih model",
            list(MODEL_OPTIONS.keys()),
            index=1,
            label_visibility="collapsed",
        )
        yolo_model_path = MODEL_OPTIONS[model_label]

        st.divider()

        st.markdown('<p class="section-header">Confidence Threshold</p>', unsafe_allow_html=True)
        confidence_threshold = st.slider(
            "Min confidence",
            min_value=0.1,
            max_value=0.95,
            value=0.50,
            step=0.05,
            format="%.2f",
            label_visibility="collapsed",
            help="Deteksi dengan confidence lebih rendah akan diabaikan.",
        )
        st.caption(f"Threshold saat ini: **{confidence_threshold:.2f}**")

        st.divider()
        st.info("📌 Gambar polygon di canvas untuk mengatur area deteksi.")

    # ── Input mode tabs ───────────────────────────────────────────────────────
    tab_file, tab_rtsp = st.tabs(["📁  Upload Video", "📡  RTSP Stream"])

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1 — File upload
    # ══════════════════════════════════════════════════════════════════════════
    with tab_file:
        uploaded_file = st.file_uploader(
            "Upload video CCTV",
            type=["mp4", "avi", "mov"],
            help="Format yang didukung: MP4, AVI, MOV",
        )

        if uploaded_file is None:
            st.info("⬆️  Silakan upload video untuk memulai.")
        else:
            # Save upload to temp file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(uploaded_file.read())
                temp_input_path = tmp.name

            # Polygon zone
            polygon_points = render_polygon_canvas(temp_input_path, canvas_key="canvas_file")
            st.divider()

            # Process button
            col_btn, _ = st.columns([1, 4])
            with col_btn:
                run_file = st.button("🚀 Proses Video", type="primary",
                                     use_container_width=True, key="btn_file")

            if run_file:
                raw_output = "temp_output/output_video.mp4"
                os.makedirs("temp_output", exist_ok=True)
                if os.path.exists(raw_output):
                    os.remove(raw_output)

                st.subheader("⏳ Processing")
                progress_bar = st.progress(0, text="Memulai pemrosesan video…")
                status_text  = st.empty()

                def on_progress_file(current: int, total: int):
                    pct = current / total
                    progress_bar.progress(pct, text=f"Frame {current} / {total}  ({pct*100:.1f}%)")
                    status_text.caption(f"Mendeteksi frame ke-{current}…")

                try:
                    result = CCTVCounter.process_video(
                        input_source         = temp_input_path,
                        output_video_path    = raw_output,
                        yolo_model_path      = yolo_model_path,
                        confidence_threshold = confidence_threshold,
                        polygon_points       = polygon_points,
                        progress_callback    = on_progress_file,
                    )
                    progress_bar.progress(1.0, text="✅ Pemrosesan selesai!")
                    status_text.empty()
                    render_results(result, raw_output)
                except Exception as e:
                    st.error(f"❌ Error: {e}")
                finally:
                    try:
                        os.remove(temp_input_path)
                    except OSError:
                        pass

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2 — RTSP stream
    # ══════════════════════════════════════════════════════════════════════════
    with tab_rtsp:
        st.markdown(
            "Masukkan URL RTSP kamera IP. Format umum: "
            "`rtsp://username:password@ip_address:554/stream`"
        )

        rtsp_url = st.text_input(
            "RTSP URL",
            placeholder="rtsp://admin:password@192.168.1.100:554/stream1",
            help="Pastikan kamera dapat diakses dari jaringan yang sama.",
            key="rtsp_url_input",
        )

        # Duration & fps settings
        col_dur, col_fps = st.columns(2)
        with col_dur:
            duration_sec = st.number_input(
                "Durasi rekaman (detik)",
                min_value=5,
                max_value=3600,
                value=30,
                step=5,
                help="Berapa lama stream akan direkam & dianalisis.",
            )
        with col_fps:
            stream_fps = st.number_input(
                "FPS stream",
                min_value=1,
                max_value=60,
                value=25,
                step=1,
                help=(
                    "FPS kamera RTSP (digunakan untuk estimasi total frame). "
                    "Cek spesifikasi kamera atau biarkan default 25."
                ),
            )

        max_frames = int(duration_sec * stream_fps)
        st.caption(
            f"Estimasi total frame yang akan diproses: **{max_frames}** "
            f"({duration_sec}s × {stream_fps} fps)"
        )

        st.divider()

        # Test connection + polygon zone
        if rtsp_url:
            with st.spinner("Menghubungi kamera…"):
                test_frame = CCTVCounter.get_first_frame(rtsp_url)

            if test_frame is None:
                st.error(
                    "❌ Tidak dapat terhubung ke kamera. "
                    "Periksa URL, kredensial, dan koneksi jaringan."
                )
            else:
                st.success(
                    "✅ Kamera terhubung! "
                    f"Resolusi: **{test_frame.shape[1]} × {test_frame.shape[0]}**"
                )
                st.markdown(
                    '<span class="rtsp-badge">🔴 LIVE</span>',
                    unsafe_allow_html=True,
                )

                polygon_points_rtsp = render_polygon_canvas(rtsp_url, canvas_key="canvas_rtsp")
                st.divider()

                col_btn2, _ = st.columns([1, 4])
                with col_btn2:
                    run_rtsp = st.button(
                        "🚀 Mulai Rekam & Analisis",
                        type="primary",
                        use_container_width=True,
                        key="btn_rtsp",
                    )

                if run_rtsp:
                    raw_output = "temp_output/output_rtsp.mp4"
                    os.makedirs("temp_output", exist_ok=True)
                    if os.path.exists(raw_output):
                        os.remove(raw_output)

                    st.subheader("⏳ Merekam & Menganalisis Stream…")
                    st.caption(
                        f"Merekam selama **{duration_sec} detik** "
                        f"(maks. {max_frames} frame)."
                    )
                    progress_bar = st.progress(0, text="Menghubungi stream…")
                    status_text  = st.empty()

                    def on_progress_rtsp(current: int, total: int):
                        pct = current / total
                        elapsed_s = current / stream_fps
                        progress_bar.progress(
                            pct,
                            text=(
                                f"Frame {current}/{total}  |  "
                                f"{elapsed_s:.1f}s / {duration_sec}s  "
                                f"({pct*100:.1f}%)"
                            ),
                        )
                        status_text.caption(f"Menganalisis frame ke-{current}…")

                    try:
                        result = CCTVCounter.process_video(
                            input_source         = rtsp_url,
                            output_video_path    = raw_output,
                            yolo_model_path      = yolo_model_path,
                            confidence_threshold = confidence_threshold,
                            polygon_points       = polygon_points_rtsp,
                            max_frames           = max_frames,
                            progress_callback    = on_progress_rtsp,
                        )
                        progress_bar.progress(1.0, text="✅ Rekaman selesai!")
                        status_text.empty()
                        render_results(result, raw_output)
                    except Exception as e:
                        st.error(f"❌ Error saat memproses stream: {e}")
        else:
            st.info("📡 Masukkan URL RTSP kamera di atas untuk melanjutkan.")


if __name__ == "__main__":
    main()
